'''


main causalflow module 


# todo
- if we want to implement inverse CDF, the easiest solution will probably be to
  implement a tailored flow class, where all the functions inverse CDF and CDF
  transform the data. 

- implement validation functions in BaseCausalFlow 

'''
import numpy as np 
import warnings
from tqdm.auto import tqdm

import torch
from torch import nn

from sbi import utils as Ut
from sbi import inference as Inference
from sbi.neural_nets import posterior_nn

from . import support as Support
from . import study as Study

from torch.nn import functional as F
from nflows.utils import torchutils
from sbi.utils.nn_utils import MADEMoGWrapper


def _made_mog_sample(self, num_samples, context=None):
    ''' replaces `MADEMoGWrapper._sample` of sbi 0.25 (`sbi/utils/nn_utils.py`;
    still in sbi `main` on 2026-12-11). sbi's `made` density puts a dummy first
    feature, held at 0, in front of the modelled variable in `_log_prob`, but
    its `_sample` calls nflows' `MixtureOfGaussiansMADE.sample`, which draws the
    dummy from its own never-trained mixture and then the real features given
    that value: the samples do not follow the trained density (workspace
    notebook 36, 2026-12-11). Here the dummy stays 0, the real features are
    drawn as nflows does, and tensors are made on the context's device
    (nflows makes them on the CPU).
    '''
    made = self._made
    context = torchutils.repeat_rows(context, num_samples)
    n = context.shape[0]
    with torch.no_grad():
        # column 0 = the dummy, left at 0 as in `_log_prob`
        samples = torch.zeros(n, made.features, device=context.device)
        for feature in range(1, made.features):
            outputs = made.forward(samples, context).reshape(n, made.features, made.num_mixture_components, 3)
            logits = torch.log_softmax(outputs[:, feature, :, 0], dim=-1)
            means = outputs[:, feature, :, 1]
            stds = F.softplus(outputs[:, feature, :, 2]) + made.epsilon
            components = torch.distributions.Categorical(logits=logits).sample((1,)).reshape(-1, 1)
            samples[:, feature] = (means.gather(1, components).reshape(-1)
                                   + torch.randn(n, device=context.device) * stds.gather(1, components).reshape(-1))
    return samples[:, 1:].reshape(-1, num_samples, made.features - 1)


# sbi's own method, kept for comparisons (workspace notebook 36), stored on the class once so a module reload keeps it; pickled
# flows refer to the class, so the patch also applies to them
if not hasattr(MADEMoGWrapper, '_sbi_sample'):
    MADEMoGWrapper._sbi_sample = MADEMoGWrapper._sample
SBI_MADE_MOG_SAMPLE = MADEMoGWrapper._sbi_sample
MADEMoGWrapper._sample = _made_mog_sample


class BaseCausalFlow(object): 
    def __init__(self, device=None): 
        ''' Base CausalFlow class 
        '''
        if device is None:
            if torch.cuda.is_available(): self.device = 'cuda'
            else: self.device = 'cpu'
        else: 
            self.device = device

        self._nde = None 
        # loss per epoch of the last `_train_flow` call (see there)
        self.train_history = None

    def _train_flow(self, Y, X, outcome_range=[None, None], inverse_cdf=False,
                    training_batch_size=50, learning_rate=5e-4, seed=None,
                    verbose=False, **train_kwargs):
        ''' Train a normalizing flow by providing the outcome, Y, and
        covariates, X.

        args: 
            Y: N x D_y array specifying the outcomes. N is the number of data
                points and D_y is the dimensionality of the outcome.
            X: N x D_x array specifying the covariates N is the number of data
                points and D_x is the dimensionality of the outcome.
        
        kwargs: 
            outcome_range: tuple specifying the range of the outcomes. This
                should be some physically meaningful limit. For example, if
                outcome is dollar amount, then a lower bound of 0 is necessary.
                Otherwise set it to very large amounts. 

            inverse_cdf: If True, implement an inverse CDF transform on the
                dataset. 

            training_batch_size: int specifyin the training data batch size
                during training (Default: 50)

            learning_rate: float, specifying the learning rate used for
                training (Default: 5e-4)

            seed: int or None. If set, torch's global RNG is seeded with it
                before training (network initialization, sbi's internal
                validation split, batches). sbi takes no generator argument,
                so this resets the caller's global torch state. GPU runs may
                still differ slightly (non-deterministic kernels).

            verbose: bool, If True the function will print informative messages
                during the training.

            **train_kwargs: passed to sbi's `train`, e.g. `validation_fraction`
                (internal early-stopping split, default 0.1),
                `stop_after_epochs` (patience, default 20), `max_num_epochs`,
                `clip_max_norm` (default 5).

        returns:
            flow: trained sbi posterior q(Y | X)

            best_valid_loss: float, best loss (negative log-probability) on sbi's
                internal validation split. Lower is better.

        also sets:
            self.train_history: dict, one value per epoch: 'training_loss'
                (mean over the epoch's training batches) and 'validation_loss'
                (sbi's internal validation split); best_valid_loss is the
                minimum of the latter, the number of epochs their length.
        '''
        # check outcome range
        if outcome_range[0] is None or outcome_range[1] is None: 
            raise ValueError('set range for the outcomes.')   

        # check dimensionality of outcome and covariates 
        if len(Y.shape) == 1: Y = np.atleast_2d(Y).T
        if len(X.shape) == 1: X = np.atleast_2d(X).T
        
        if Y.shape[0] != X.shape[0]: 
            raise ValueError('there is a dimensionality mismatch between the outcome and the coviarates')
        # check that dimensionity of outcome_range is consistent with D_y 
        if Y.shape[1] != len(np.array(outcome_range[0])) or Y.shape[1] != len(np.array(outcome_range[1])):
            raise ValueError('there is a dimensionality mismatch between the outcome and the outcome range')

        if inverse_cdf: raise NotImplementedError('inverse CDF transform is not yet implemented')
        # add any other checks we want to implement here. 


        if seed is not None: torch.manual_seed(seed)

        # training the flow
        # set prior
        lower_bounds = torch.tensor(outcome_range[0]).to(self.device)
        upper_bounds = torch.tensor(outcome_range[1]).to(self.device)
        prior = Ut.BoxUniform(low=lower_bounds, high=upper_bounds, device=self.device)
    
        # specify the NDE architecture
        if self._nde is None: 
            # default NDE architecture: Masked Autoencoder for Distribution
            # Estimation (https://arxiv.org/abs/1502.03509) with arbitrary
            # number of hidden features and blocks. 
            nde = self.set_architecture(arch='made', 
                                        nhidden=64, 
                                        ntransform=2, 
                                        nblocks=2, 
                                        num_mixture_components=2,
                                        batch_norm=True)
        nde = self._nde

        # set up the SNPE object
        anpe = Inference.SNPE(
                    prior=prior,
                    density_estimator=nde,
                    device=self.device)
        
        # load training data 
        anpe.append_simulations(
                torch.as_tensor(Y.astype(np.float32)).to(self.device),
                torch.as_tensor(X.astype(np.float32)).to(self.device))
    
        # train!
        p_x_y_est = anpe.train(
                training_batch_size=training_batch_size,
                learning_rate=learning_rate,
                show_train_summary=verbose,
                **train_kwargs)

        flow = anpe.build_posterior(p_x_y_est)
        # sbi >= 0.23 only records the validation loss (lower is better)
        best_valid_loss = anpe._summary['best_validation_loss'][-1]
        # loss per epoch, from sbi's summary of this (fresh) SNPE object
        self.train_history = {key: [float(v) for v in anpe._summary[key]] for key in ('training_loss', 'validation_loss')}
        return flow, best_valid_loss

    def validation_loss(self, flow, Y, X, batch_size=10000, per_row=False):
        ''' mean negative log-probability of held-out data (Y, X) under a
        trained flow: the same quantity sbi minimizes (and reports as
        `best_validation_loss` on its internal split), so it can serve as a
        hyper-parameter objective on an external, e.g. group-disjoint,
        validation set. Lower is better. Like sbi's loss, it does not account
        for probability mass outside `outcome_range`.

        args:
            flow: trained sbi posterior (as returned by `_train_flow`)
            Y: N x D_y array, X: N x D_x array (1-D promoted as in training)

        kwargs:
            per_row: if True, return the N per-row losses instead of their mean
                (e.g. to score subsets of the rows from one pass)
        '''
        if len(Y.shape) == 1: Y = np.atleast_2d(Y).T
        if len(X.shape) == 1: X = np.atleast_2d(X).T
        net = flow.posterior_estimator
        net.eval()
        rows = []
        with torch.no_grad():
            for i in range(0, Y.shape[0], batch_size):
                y = torch.as_tensor(Y[i:i+batch_size].astype(np.float32)).to(self.device)
                x = torch.as_tensor(X[i:i+batch_size].astype(np.float32)).to(self.device)
                rows.append(net.loss(y, x).cpu().numpy())
        rows = np.concatenate(rows).astype(np.float64)
        return rows if per_row else float(rows.mean())

    def ensemble_log_prob(self, flows, Y, X, batch_size=10000):
        ''' log-density of an ensemble at held-out data, per row: log q(Y | X)
        with q = (1/K) sum_k q_k, the equal-weight mixture of the K flows
        (the distribution `_sample` draws from). Untruncated, like
        `validation_loss`: mass outside `outcome_range` is not accounted for.

        args:
            flows: flow object or list of flow objects (ensemble)

            Y: N x D_y array, X: N x D_x array (1-D promoted as in training)

        returns:
            N array of log-densities (higher is better); minus its mean is
            the ensemble's loss on (Y, X), and for one flow it equals
            -validation_loss(flow, Y, X, per_row=True)
        '''
        if not isinstance(flows, list): flows = [flows]
        logq = np.stack([-self.validation_loss(flow, Y, X, batch_size=batch_size, per_row=True) for flow in flows])
        return np.logaddexp.reduce(logq, axis=0) - np.log(len(flows))

    def ensemble_pit(self, flows, Y, X, outcome_range, n_grid=651, rows_per_call=100, return_cdf=False):
        ''' percentile of each observed outcome in its own predicted
        distribution (probability integral transform), 1-D outcomes only:
        u = F(Y | X), with F the CDF of the ensemble's density
        (`ensemble_log_prob`) truncated to `outcome_range`, i.e. the
        distribution `_sample` draws from. No samples: F is integrated by the
        trapezoid rule on `n_grid` points spread evenly over `outcome_range`
        and read at Y by linear interpolation.

        args:
            flows: flow object or list of flow objects (ensemble)

            Y: N array (or N x 1) of outcomes, X: N x D_x array

            outcome_range: [lower, upper] bounds, each of length 1 (as in
                training)

        kwargs:
            n_grid: grid points over `outcome_range` (651 on [0, 6.5] = step
                0.01)

            rows_per_call: rows whose grids go through `ensemble_log_prob` at
                once (memory: rows_per_call x n_grid evaluations)

            return_cdf: if True, also return the grid and each row's CDF on it
                (e.g. for predicted quantiles or means)

        returns:
            u: N array in [0, 1] (0 / 1 for Y below / above the range)

            mass: N array, the untruncated density integrated over the range:
                about 1 minus the mass outside it; far from 1 means the grid is
                too coarse for the density

            grid (n_grid array) and cdf (N x n_grid array, each row from 0 to
                1), only if return_cdf
        '''
        Y = np.asarray(Y, dtype=float)
        if Y.ndim == 2 and Y.shape[1] != 1: raise ValueError('ensemble_pit takes 1-D outcomes only')
        Y = Y.reshape(-1)
        if len(X.shape) == 1: X = np.atleast_2d(X).T
        if Y.shape[0] != X.shape[0]: raise ValueError('Y and X have different numbers of rows')
        low, high = float(np.ravel(outcome_range[0])[0]), float(np.ravel(outcome_range[1])[0])
        grid = np.linspace(low, high, n_grid)
        step = grid[1] - grid[0]

        u = np.empty(len(Y))
        mass = np.empty(len(Y))
        cdfs = []
        for i in range(0, len(Y), rows_per_call):
            x = X[i:i + rows_per_call]
            n = len(x)
            dens = np.exp(self.ensemble_log_prob(flows, np.tile(grid, n), np.repeat(x, n_grid, axis=0))).reshape(n, n_grid)
            cum = np.concatenate([np.zeros((n, 1)), np.cumsum((dens[:, 1:] + dens[:, :-1]) * step / 2, axis=1)], axis=1)
            mass[i:i + n] = cum[:, -1]
            cdf = cum / cum[:, -1:]
            # linear interpolation at Y between the two grid points around it
            pos = np.clip((Y[i:i + n] - low) / step, 0, n_grid - 1)
            k = np.minimum(pos.astype(int), n_grid - 2)
            frac = pos - k
            rows = np.arange(n)
            u[i:i + n] = cdf[rows, k] * (1 - frac) + cdf[rows, k + 1] * frac
            if return_cdf: cdfs.append(cdf)
        if return_cdf: return u, mass, grid, np.concatenate(cdfs)
        return u, mass

    def _torch_load_flow(self, path):
        ''' load a pickled sbi posterior onto self.device.

        `map_location` moves the tensors, but the posterior also keeps its
        device as a string (`_device`), used by `sample()` to place `x`; it is
        reset here so that e.g. a GPU-trained flow samples on a CPU machine.
        `weights_only=False` is needed for whole pickled objects (torch >= 2.6
        defaults to True).
        '''
        flow = torch.load(path, map_location=self.device, weights_only=False)
        flow._device = self.device
        return flow

    def _load_flow(self, flow_name):
        ''' load a single flow, given its path and filename.

        args:
            flow_name: (str) specify the filename of the flow
        '''
        return self._torch_load_flow(flow_name)

    def _load_flows_optuna(self, study_name, study_dir, n_ensemble=5, verbose=False):
        ''' load the ensemble of the n_ensemble best flows (lowest objective)
        of an optuna study; file layout in `causalflow.study`.

        args:
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located

        kwargs:
            n_ensemble: (int) specifying the number of flows in the ensemble.
        '''
        best = Study.best_trials(study_dir, study_name, n=n_ensemble, verbose=verbose)
        return [self._torch_load_flow(Study.trial_file(study_dir, study_name, i)) for i in best]

    def set_architecture(self, arch='made', nhidden=64, ntransform=2, nblocks=2,
                         num_mixture_components=2, batch_norm=True):
        ''' Set the architecture for the flow about to be trained.

        default NDE architecture: Masked Autoencoder for Distribution
        Estimation (https://arxiv.org/abs/1502.03509) with arbitrary number of
        hidden features and blocks.

        note: with sbi 0.25, `made` ignores `ntransform`, `nblocks` and
        `batch_norm` (only `nhidden` and `num_mixture_components` are used).
        '''
        self._nde = posterior_nn(arch,
                    hidden_features=nhidden, 
                    num_transforms=ntransform, 
                    num_blocks=nblocks, 
                    num_mixture_components=num_mixture_components,
                    use_batch_norm=batch_norm)
        return None 
    
    def _sample(self, flows, X, Nsample=10000, progress_bar=False):
        ''' sample given flow at given covariate X: Y' ~ flow( Y | X ). This is
        used for calculating the conditional average treatment effect but can
        also be used to examine the overall distribution of outcomes for the
        given flow. 

        args: 
            flows: flow object or list of flow objects. 
                List of flows that will be treated as an ensemble. 

            X: D_x 1D array specifying the covariate values to sample and
                evaluate
        
        kwargs: 
            Nsample: int, specifying the number of samples to draw. More samples
                will increase the fidelity of estimating the outcome
                distribution. 

            progress_bar: bool, If True it will show a nice progress bar so it
                looks like it's doing something
        '''
        if not isinstance(flows, list): flows = [flows]
        Nflow = len(flows)

        Yp = [] 
        for flow in flows: 
            # sample the flow 
            _Yp = flow.sample((int(Nsample / Nflow),), 
                             x=torch.as_tensor(X).to(self.device), # specify covariate
                             show_progress_bars=progress_bar)
            _Yp = _Yp.detach().cpu().numpy()
            Yp.append(_Yp) 

        return np.concatenate(np.array(Yp), axis=0)

    @staticmethod
    def _tarp_coverage(samples, Y, outcome_range, seed=None):
        ''' TARP coverage (Lemos et al. 2023, https://arxiv.org/abs/2302.03026)
        of posterior samples against true outcomes.

        tarp draws its reference points from the unit hypercube, so samples
        and Y are first rescaled to [0, 1] by the known bounds
        `outcome_range` and tarp is called with norm=False (tarp's own
        norm=True uses the empirical min/max of Y instead).

        args:
            samples: Nsample x N x D_y array of samples, one column per unit

            Y: N x D_y array of true outcomes

            outcome_range: [lower, upper] bounds, each of length D_y (same
                format as in `_train_flow`)

        kwargs:
            seed: int or None, passed to tarp, which calls
                `np.random.seed(seed)` before drawing its reference points
                (None = OS entropy). Either way numpy's global RNG is reset.

        returns:
            alpha: credibility level

            ecp: expected coverage probability
        '''
        from tarp import get_tarp_coverage

        low = np.array(outcome_range[0], dtype=float)
        high = np.array(outcome_range[1], dtype=float)
        samples_unit = (samples - low) / (high - low)
        Y_unit = (Y - low) / (high - low)

        ecp, alpha = get_tarp_coverage(samples_unit, Y_unit,
                                       references="random", metric="euclidean",
                                       norm=False, bootstrap=False,
                                       seed=seed)
        return alpha, ecp

    @staticmethod
    def tarp_bootstrap(samples, Y, outcome_range, groups=None, n_boot=2000,
                       seed=None, alpha=None):
        ''' TARP coverage of `_tarp_coverage` under resampling of the units
        with replacement: rows, or whole groups of rows (`groups`), kept
        together when rows of a group are not independent. For an interval
        on the TARP curve over the units (tarp's own `bootstrap=True` is not
        a bootstrap: see `docs/causalflow.md`).

        Each resample is drawn from the original arrays (never modified),
        and tarp gets a fresh seed for its reference points; resamples and
        tarp seeds both come from `np.random.default_rng(seed)`. tarp's
        alpha grid depends on the number of rows, so every curve is
        interpolated onto `alpha`.

        args:
            samples: Nsample x N x D_y array of samples, as `_tarp_coverage`

            Y: N x D_y array of true outcomes

            outcome_range: [lower, upper] bounds, as `_tarp_coverage`

        kwargs:
            groups: length-N array of group labels, or None (each row its own
                group). One resample draws as many groups as there are, with
                replacement, and takes all rows of each drawn group.

            n_boot: int, number of resamples

            seed: int or None, seed of the generator of resamples and tarp
                seeds (None = not reproducible)

            alpha: 1D array of credibility levels (default 101 levels on
                [0, 1])

        returns:
            alpha: the credibility levels

            ecp: n_boot x len(alpha) array, one interpolated TARP curve per
                resample (e.g. `np.percentile(ecp, [2.5, 97.5], axis=0)`)
        '''
        if alpha is None: alpha = np.linspace(0., 1., 101)
        if Y.ndim == 1: Y = Y[:, None]
        if samples.ndim == 2: samples = samples[:, :, None]
        N = Y.shape[0]
        if samples.shape[1] != N:
            raise ValueError('samples must be Nsample x N x D_y, with N = len(Y)')

        # row indices of each group
        if groups is None: groups = np.arange(N)
        groups = np.asarray(groups)
        if groups.shape != (N,):
            raise ValueError('groups must have one label per row of Y')
        _, inv = np.unique(groups, return_inverse=True)
        order = np.argsort(inv, kind='stable')
        members = np.split(order, np.cumsum(np.bincount(inv))[:-1])

        rng = np.random.default_rng(seed)
        ecp_boot = np.empty((n_boot, len(alpha)))
        for b in range(n_boot):
            drawn = rng.integers(0, len(members), size=len(members))
            idx = np.concatenate([members[g] for g in drawn])
            tarp_seed = int(rng.integers(0, 2**31 - 1))
            _alpha, _ecp = BaseCausalFlow._tarp_coverage(samples[:, idx], Y[idx],
                                                         outcome_range,
                                                         seed=tarp_seed)
            ecp_boot[b] = np.interp(alpha, _alpha, _ecp)
        return alpha, ecp_boot

    def _validate(self, flows, X_test, Y_test, outcome_range, Nsample=10000,
                  verbose=False, seed=None, return_samples=False):
        ''' validate given flow using TARP (Lemos et al. 2023
        https://arxiv.org/abs/2302.03026v1). See `_tarp_coverage`.

        args:
            flows: flow object or list of flow objects (ensemble)

            X_test: N x D_x 2D array. Covariate values of the test dataset

            Y_test: N x D_y 2D array. Output values of the test dataset

            outcome_range: [lower, upper] bounds of the outcome, as used for
                training (`_train_flow`). Used to rescale Y to [0, 1].

        kwargs:
            Nsample: int, number of samples to draw from the flow

            verbose: bool, if True print some useful things

            seed: int or None, tarp's seed for its reference points (see
                `_tarp_coverage`); the flow samples are not seeded here

            return_samples: bool, if True also return the samples
                (Nsample x N x D_y, as `_tarp_coverage` takes them), e.g. for
                `tarp_bootstrap`

        returns:
            alpha: credibility level

            ecp: expected coverage probability

            samples: only if `return_samples`
        '''
        # deal with ensembles as well single flows
        if not isinstance(flows, list): flows = [flows]
        Nflow = len(flows) # nubmer of flows in the ensemble 


        # check dimensionality of outcome and covariates 
        if len(Y_test.shape) == 1: Y_test = np.atleast_2d(Y_test).T
        if len(X_test.shape) == 1: X_test = np.atleast_2d(X_test).T
        Ntest = X_test.shape[0] # number of test samples 

        iterer = tqdm(np.arange(Ntest), disable=(verbose == False), desc="Test Sample")
        
        # sample y_flow ~ q( Y | X_test ) 
        y_flow = [] 
        for i in iterer:
            y_samp = []
            for flow in flows:
                _samp = flow.sample((int(Nsample/Nflow),),
                        x=torch.tensor(X_test[i], dtype=torch.float32).to(self.device),
                        show_progress_bars=False)
                y_samp.append(_samp.detach().cpu().numpy())

            y_flow.append(np.concatenate(np.array(y_samp), axis=0))
        y_flow = np.array(y_flow)

        samples = np.swapaxes(y_flow, 0, 1)
        alpha, ecp = self._tarp_coverage(samples, Y_test, outcome_range,
                                         seed=seed)
        if return_samples:
            return alpha, ecp, samples
        return alpha, ecp


class CausalFlowA(BaseCausalFlow): 
    def __init__(self, device=None): 
        ''' CausalFlow for Scenario A, where you're using flows to estimate
        both $p( Y | X, T=1 )$ and $p( Y | X, T=0 )$. See package README.md for
        details. 

        explain how to use it 


        Notes: 
        * Either train the treated/control flows or load them. 
        '''
        self.flow_treated = None # flow estimating p( Y | X, T=1 )
        self.flow_control = None # flow estimating p( Y | X, T=0 )

        self.support_treated = None # flow estimating p(X | T=1) 
        self.support_control = None # flow estimating p(X | T=0)
        
        super().__init__(device=device)
    
    def CATE(self, X, Nsample=10000, Nsupport=10000, support_threshold=0.95, 
             progress_bar=False, transf=None): 
        ''' evaluate the conditional average treatment effect for a given
        covariate value, X


        CATE = int Y p(Y|X,T=1) dY - int Y p(Y|X,T=0) dY

        args: 
            X: 1D array with D_x dimensions. The given covariate value to
                estimate the CATE. 
        
        kwargs: 
            Nsample: int, the number of samples used for the Monte Carlo
                integration estimates

            Nsupport: int, number of samples used to check support. 

            transf: function that specifies any transformation you want to
                perform on the flow outputs before calculating the CATE. This
                is if, e.g., you take train the flows on log Y. 
        '''
        # check support before evaluating CATE
        if self.support_treated is None or self.support_control is None:
            warnings.warn("No support flows specified! Cannot check support!")
        else:
            support_t = self.support_treated.check_support(X, Nsample=Nsupport,
                                               threshold=support_threshold)[0]
            support_c = self.support_control.check_support(X, Nsample=Nsupport,
                                               threshold=support_threshold)[0]
            if not support_t:
                warnings.warn("covariate is out of the treated sample support!")
            if not support_c:
                warnings.warn("covariate is out of the control sample support!")

        # sample p( Y | X, T=1 ) 
        Ys_treated = self._sample(self.flow_treated, X, Nsample=Nsample,
                                  progress_bar=progress_bar)
        # sample p( Y | X, T=0 ) 
        Ys_control = self._sample(self.flow_control, X, Nsample=Nsample,
                                  progress_bar=progress_bar)
        if transf is not None: 
            Ys_treated = transf(Ys_treated) 
            Ys_control = transf(Ys_control) 

        # estimate the cate 
        cate = np.mean(Ys_treated) - np.mean(Ys_control) 
        return cate
    
    def train_flow_treated(self, Y_treat, X_treat, **kwargs):
        ''' Train a flow for the treated sample to estimate p( Y | X, T=1 ).
        This is a wrapper for self._train_flow. See self._train_flow for
        documentation and detail on training. 
        '''
        if self.flow_treated is not None: 
            warnings.warn("Overwriting existing flow_treated. clt+c if you don't want to do this")

        self.flow_treated, _ = self._train_flow(Y_treat, X_treat, **kwargs) 
        return None  
    
    def train_flow_control(self, Y_cont, X_cont, **kwargs):
        ''' Train a flow for the control sample to estimate p( Y | X, T=0 ).
        This is a wrapper for self._train_flow. See self._train_flow for
        documentation and detail on training.
        '''
        if self.flow_control is not None:
            warnings.warn("Overwriting existing flow_control. clt+c if you don't want to do this")

        self.flow_control, _ = self._train_flow(Y_cont, X_cont, **kwargs) 
        return None  

    def load_flow_treated(self, flow_name): 
        ''' load a single flow that estimates p( Y | X, T=1 ), given the path 
        and filename of the flow.

        args: 
            flow_name: (str) specify the path and filename of the flow. 
        '''
        self.flow_treated = self._load_flow(flow_name)
        return None 

    def load_flow_control(self, flow_name): 
        ''' load a single flow that estimates p( Y | X, T=0 ), given the path 
        and filename of the flow.

        args: 
            flow_name: (str) specify the path and filename of the flow
        '''
        self.flow_control = self._load_flow(flow_name)
        return None 
    
    def load_flows_optuna_treated(self, study_name, study_dir, n_ensemble=5, verbose=False):
        ''' load an ensemble of flows that estimates p( Y | X, T=1 ) that were 
        trained using the optuna hyperparameter optimization framework. 
        
        args: 
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located

        kwargs: 
            n_ensemble: (int) specifying the number of flows in the ensemble. 
        '''
        self.flow_treated = self._load_flows_optuna(study_name, study_dir, 
                n_ensemble=n_ensemble, verbose=verbose)
        return None 

    def load_flows_optuna_control(self, study_name, study_dir, n_ensemble=5, verbose=False):
        ''' load an ensemble of flows that estimates p( Y | X, T=0 ) that were
        trained using the optuna hyperparameter optimization framework. 
        
        args: 
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located

        kwargs: 
            n_ensemble: (int) specifying the number of flows in the ensemble. 
        '''
        self.flow_control = self._load_flows_optuna(study_name, study_dir, 
                n_ensemble=n_ensemble, verbose=verbose)
        return None 

    def train_support_treated(self, X_treated, nhidden=128, nblock=5, batch_size=50,
                      learning_rate=5e-4, num_iter=300, clip_max_norm=5,
                      verbose=False): 
        ''' train Support.Support object for the treated sample 
        '''
        ndim = X_treated.shape[1]

        self.support_treated = Support.Support() 
        self.support_treated.set_architecture(ndim, nhidden=nhidden, nblock=nblock) 
        self.support_treated.train(X_treated, batch_size=batch_size,
                           learning_rate=learning_rate, num_iter=num_iter,
                           clip_max_norm=clip_max_norm, verbose=verbose)
        return None 
    
    def train_support_control(self, X_control, nhidden=128, nblock=5, batch_size=50,
                      learning_rate=5e-4, num_iter=300, clip_max_norm=5,
                      verbose=False): 
        ''' train Support.Support object for the control sample 
        '''
        ndim = X_control.shape[1]

        self.support_control= Support.Support() 
        self.support_control.set_architecture(ndim, nhidden=nhidden, nblock=nblock) 
        self.support_control.train(X_control, batch_size=batch_size,
                           learning_rate=learning_rate, num_iter=num_iter,
                           clip_max_norm=clip_max_norm, verbose=verbose)
        return None 

    def load_support_treated(self, _support): 
        ''' load support.Support object for testing support for the treated
        
        args: 
            _support: support.Support object 
        '''
        self.support_treated  = _support
        return None 
    
    def load_support_control(self, _support): 
        ''' load support.Support for testing support for the control 
        
        args: 
            _support: support.Support object 
        '''
        self.support_control  = _support
        return None 


class CausalFlowB(BaseCausalFlow): 
    def __init__(self, base, device=None): 
        ''' CausalFlow for Scenario B, where you're using flows to estimate
        only $p( Y | X, T=1 )$ or $p( Y | X, T=0 )$, but not both. This method
        is equivalent to ``synthetic matching''. 

        args: 
            base: str, specify which sample is the base distribution. Options
            are 'treated' or 'control'
        '''
        # specify which sample is the base distribution 
        if base not in ['control', 'treated']: 
            raise ValueError("specify base distribution. Options: 'control', 'treated'")
        self.base = base 

        # flow estimating p( Y | X ) of the base sample (could be either
        # treated or control 
        self.flow_base = None 

        # test support for base distribution p(X) 
        self.support_base = None 
        
        super().__init__(device=device)

    def CTE(self, X, Y, Nsample=10000, Nsupport=10000, support_threshold=0.95, 
             progress_bar=False, transf=None): 
        ''' evaluate the conditional treatment effect for a given covariate X
        and its outcome Y. Note that this is NOT the conditional AVERAGE
        treatmenet effect! See package README.md for details. 

        args: 
            X: 1D array with D_x dimensions. The given covariate value to
                estimate the CTE. 

            Y: 1D array with D_y dimensions. The given outcome to estimate the
            CTE. 
        
        kwargs: 
            Nsample: int, the number of samples used for the Monte Carlo
                integration estimates

            Nsupport: int, number of samples used to check support. 

            transf: function that specifies any transformation you want to
                perform on the flow outputs before calculating the CATE. This
                is if, e.g., you take train the flows on log Y. 
        '''
        # check support before evaluating CATE
        if self.support_base is None:
            warnings.warn("No support flows specified! Cannot check support!")
        else:
            support_base = self.support_base.check_support(X, Nsample=Nsupport,
                                                           threshold=support_threshold)[0]
            if not support_base:
                warnings.warn("covariate is out of the base sample support!")

        # sample p( Y | X, T=1 ) 
        Ys_base = self._sample(self.flow_base, X, Nsample=Nsample,
                               progress_bar=progress_bar)
        if transf is None: transf = lambda x: x 

        Ys_base = transf(Ys_base) 
        Y_other = transf(Y) 

        # estimate the cate 
        if self.base == 'control': 
            cte = Y_other - np.mean(Ys_base) 
        elif self.base == 'treated': 
            cte = np.mean(Ys_base) - Y_other
        return cte

    def CATE(self, Xs, Ys, Nsample=10000, Nsupport=10000, support_threshold=0.95, 
             progress_bar=False, transf=None): 
        ''' evaluate the conditional treatment effect for a given set of
        covariates Xs and their outcome Ys then average them to estimate the
        CATE. See package README.md for details. 

        args: 
            Xs: N x D_x array. The given covariates to estimate the CATE. 

            Ys: N x D_y array. The given outcomes to estimate the CATE. 
        
        kwargs: 
            Nsample: int, the number of samples used for the Monte Carlo
                integration estimates

            Nsupport: int, number of samples used to check support. 

            transf: function that specifies any transformation you want to
                perform on the flow outputs before calculating the CATE. This
                is if, e.g., you take train the flows on log Y. 
        '''

        # check support before evaluating CATE
        if self.support_base is None:
            warnings.warn("No support flows specified! Cannot check support! "
                          "All units are included.")
            support_base = np.ones(Xs.shape[0], dtype=bool)
        else:
            support_base = self.support_base.check_support(Xs, Nsample=Nsupport,
                    threshold=support_threshold)

        if np.any(~support_base):
            warnings.warn("%i of %i covariates are out of the base sample support! They will be excluded" % (np.sum(~support_base), Xs.shape[0]))

        # sample p( Y | X, base ) 
        Ys_base = []
        for X in Xs[support_base]: 
            _Y = self._sample(self.flow_base, X, Nsample=Nsample,
                                   progress_bar=progress_bar)
            Ys_base.append(_Y)
        Ys_base = np.array(Ys_base)
        if np.sum(~np.isfinite(Ys_base)) > 0: raise ValueError

        if transf is None: transf = lambda x: x 
        
        Ys_base = transf(Ys_base) 
        Ys_other = transf(Ys[support_base]) 

        # estimate the cate 
        if self.base == 'control': 
            cate = np.mean(Ys_other - np.mean(Ys_base, axis=1)) 
        elif self.base == 'treated': 
            cate = np.mean(np.mean(Ys_base, axis=1) - Ys_other) 
        return cate

    def train_flow(self, Y_base, X_base, **kwargs):
        ''' Train a flow for the base sample to estimate p( Y | X ).  This is a
        wrapper for self._train_flow. See self._train_flow for documentation
        and detail on training. 
        '''
        if self.flow_base is not None: 
            warnings.warn("Overwriting existing flow_base. clt+c if you don't want to do this")

        self.flow_base, _ = self._train_flow(Y_base, X_base, **kwargs) 
        return None  

    def load_flow(self, flow_name): 
        ''' load flow that estimates p( Y | X ) for the base sample, given
        the path and filename of the flow. 

        args: 
            flow_name: (str) specify the path and  filename of the flow.
        '''
        self.flow_base = self._load_flow(flow_name)
        return None 

    def load_flows_optuna(self,  study_name, study_dir, n_ensemble=5, verbose=False):
        ''' load an ensemble of flows that estimates p( Y | X ) for the base 
        sample that were trained using the optuna hyperparameter optimization 
        framework. 
        
        args: 
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located

        kwargs: 
            n_ensemble: (int) specifying the number of flows in the ensemble. 
        '''
        self.flow_base = self._load_flows_optuna(study_name, study_dir, 
                n_ensemble=n_ensemble, verbose=verbose)
        return None 

    def train_support(self, X_base, nhidden=128, nblock=5, batch_size=50,
                      learning_rate=5e-4, num_iter=300, clip_max_norm=5,
                      verbose=False): 
        ''' train Support.Support object. 
        '''
        ndim = X_base.shape[1]

        self.support_base = Support.Support() 
        self.support_base.set_architecture(ndim, nhidden=nhidden, nblock=nblock) 
        self.support_base.train(X_base, batch_size=batch_size,
                           learning_rate=learning_rate, num_iter=num_iter,
                           clip_max_norm=clip_max_norm, verbose=verbose)
        return None 

    def load_support(self, _support): 
        ''' load support.Support object for testing support for the base
        sample.
        
        args: 
            _support: support.Support object 
        '''
        self.support_base  = _support
        return None 
    

class CausalFlowC(BaseCausalFlow): 
    def __init__(self, device=None): 
        ''' CausalFlow for Scenario C, where you're using a flow to estimate
        $p( Y | X, T )$. This is for the scenario where treatment is not
        binary but continuous.  


        The treatment effect is estimated by comparing 
        $p( Y | X_fid, T_fid + dT )$ and $p( Y | X_fid, T_fid )$. 
        X_fid a fiducial value of the covariates. T_fid is the fiducial
        treatment level, while T' is T_fid + dT where dT is the ``treatment''.
        '''
        # flow estimating p( Y | X, T ) of the base sample (could be either
        # treated or control 
        self.flow = None 

        # test support for base distribution p(X) 
        self.support = None 
        
        super().__init__(device=device)

    def CATE(self, X_fid, T_fid, dT, Nsample=10000, Nsupport=10000, support_threshold=0.95, 
             progress_bar=False, transf=None): 
        ''' evaluate the conditional treatment effect for a given covariate X
        and its outcome Y. Note that this is NOT the conditional AVERAGE
        treatmenet effect! See package README.md for details. 

        args: 
            X_fid: 1D array with D_x dimensions. Fiducial covariate 

            T_fid: 1D array with D_t dimensions. Fiducial treatment 

            dT: 1D array with D_t dimensions. "treatment" 
        
        kwargs: 
            Nsample: int, the number of samples used for the Monte Carlo
                integration estimates

            Nsupport: int, number of samples used to check support. 

            transf: function that specifies any transformation you want to
                perform on the flow outputs before calculating the CATE. This
                is if, e.g., you take train the flows on log Y. 
        '''
        XT_fid = np.concatenate([X_fid, T_fid])
        XT_dfid = np.concatenate([X_fid, T_fid + dT])

        # check support before evaluating CATE
        if self.support is None:
            warnings.warn("No support flows specified! Cannot check support!")
        else:
            supported = self.support.check_support(XT_fid, Nsample=Nsupport,
                                                 threshold=support_threshold)[0]
            if not supported: warnings.warn("(Xfid, Tfid) is out of support!")

            supported = self.support.check_support(XT_dfid, Nsample=Nsupport,
                                                 threshold=support_threshold)[0]
            if not supported: warnings.warn("(Xfid, Tfid + dT) is out of support!")

        # sample p( Y | X_fid, T_fid ) 
        Ys_fid = self._sample(self.flow, XT_fid, Nsample=Nsample,
                              progress_bar=progress_bar)
        # sample p( Y | X_fid, T_fid + dT ) 
        Ys_dfid = self._sample(self.flow, XT_dfid, Nsample=Nsample,
                              progress_bar=progress_bar)

        if transf is None: transf = lambda x: x 
        Ys_fid = transf(Ys_fid) 
        Ys_dfid = transf(Ys_dfid) 

        # estimate the cate 
        cate = np.mean(Ys_dfid) - np.mean(Ys_fid) 
        return cate

    def train_flow(self, Y, X, T, **kwargs):
        ''' Train a flow for the base sample to estimate p( Y | X, T ). This is a
        wrapper for self._train_flow. See self._train_flow for documentation
        and detail on training. 
        '''
        if self.flow is not None: 
            warnings.warn("Overwriting existing flow. clt+c if you don't want to do this")

        XT = np.concatenate([X, T], axis=1) 
        self.flow, _ = self._train_flow(Y, XT, **kwargs) 
        return None  

    def load_flow(self, flow_name): 
        ''' load flow that estimates p( Y | X, T ), given the path and filename 
        of the flow. 

        args: 
            flow_name: (str) specify the path and filename of the flow
        '''
        self.flow = self._load_flow(flow_name)
        return None 
    
    def load_flows_optuna(self,  study_name, study_dir, n_ensemble=5, verbose=False):
        ''' load an ensemble of flows that estimates p( Y | X, T ) that were 
        trained using the optuna hyperparameter optimization framework. 
        
        args: 
            study_name: str, name of optuna study

            study_dir: str, directory path where the optuna study is located

        kwargs: 
            n_ensemble: (int) specifying the number of flows in the ensemble. 
        '''
        self.flow = self._load_flows_optuna(study_name, study_dir, 
                n_ensemble=n_ensemble, verbose=verbose)
        return None 

    def train_support(self, X, T, nhidden=128, nblock=5, batch_size=50,
                      learning_rate=5e-4, num_iter=300, clip_max_norm=5,
                      verbose=False): 
        ''' train Support.Support object. 
        '''
        XT = np.concatenate([X, T], axis=1) 
        ndim = XT.shape[1]

        self.support = Support.Support() 
        self.support.set_architecture(ndim, nhidden=nhidden, nblock=nblock) 
        self.support.train(XT, batch_size=batch_size,
                           learning_rate=learning_rate, num_iter=num_iter,
                           clip_max_norm=clip_max_norm, verbose=verbose)
        return None 

    def load_support(self, _support): 
        ''' load support.Support object for testing support for the base
        sample.
        
        args: 
            _support: support.Support object 
        '''
        self.support  = _support
        return None 
