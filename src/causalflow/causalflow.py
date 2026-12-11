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
    def _tarp_coverage(samples, Y, outcome_range):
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
                                       norm=False, bootstrap=False)
        return alpha, ecp

    def _validate(self, flows, X_test, Y_test, outcome_range, Nsample=10000,
                  verbose=False):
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

        returns:
            alpha: credibility level

            ecp: expected coverage probability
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

        return self._tarp_coverage(np.swapaxes(y_flow, 0, 1), Y_test,
                                   outcome_range)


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
