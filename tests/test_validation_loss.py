''' validation losses equal the losses the trainers minimize, on the trainers'
own validation rows (synthetic data, small models; ~seconds on CPU) '''
import numpy as np
import torch

from sbi import inference as Inference, utils as Ut

from causalflow import causalflow
from causalflow import support as Support


def _data(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    Y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * rng.normal(size=n))[:, None]
    return Y, X


def test_flow_validation_loss_matches_sbi():
    ''' sbi averages its validation loss over (batches x batch size) and restores
    the best weights only on convergence: use a validation size that is a
    multiple of the batch size and let training converge. '''
    Y, X = _data()
    cf = causalflow.CausalFlowA(device='cpu')
    cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
    torch.manual_seed(0)
    npe = Inference.SNPE(prior=Ut.BoxUniform(low=torch.tensor([-10.]), high=torch.tensor([10.])),
                         density_estimator=cf._nde, device='cpu')
    npe.append_simulations(torch.as_tensor(Y, dtype=torch.float32), torch.as_tensor(X, dtype=torch.float32))
    est = npe.train(training_batch_size=50, stop_after_epochs=3, max_num_epochs=500)
    assert npe._summary['epochs_trained'][-1] < 500, 'did not converge'
    post = npe.build_posterior(est)
    vi = np.asarray(npe.val_indices)
    assert len(vi) % 50 == 0
    ours = cf.validation_loss(post, Y[vi], X[vi])
    assert abs(ours - npe._summary['best_validation_loss'][-1]) < 1e-4 * abs(ours)


def test_support_validation_loss_matches_train():
    ''' Support._train: 90/10 split from default_rng(seed).permutation, mean of
    batch means; 100 validation rows = 2 full batches of 50 '''
    _, X = _data()
    sup = Support.Support()
    torch.manual_seed(0)
    sup.set_architecture(2, nhidden=16, nblock=2)
    flow, best = sup._train(X, batch_size=50, num_iter=30, seed=0)
    valid = np.random.default_rng(0).permutation(len(X))[int(0.9 * len(X)):]
    assert abs(sup.validation_loss(flow, X[valid]) - best) < 1e-4 * abs(best)


def test_train_flow_seed_reproducible():
    Y, X = _data(n=500)
    losses = []
    for _ in range(2):
        cf = causalflow.CausalFlowA(device='cpu')
        cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
        flow, _ = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=1,
                                 stop_after_epochs=2, max_num_epochs=50)
        losses.append(cf.validation_loss(flow, Y, X))
    assert losses[0] == losses[1]


def test_flow_validation_loss_per_row():
    ''' per-row losses average to the mean, across batch boundaries '''
    Y, X = _data(n=300)
    cf = causalflow.CausalFlowA(device='cpu')
    cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
    flow, _ = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=1,
                             stop_after_epochs=2, max_num_epochs=5)
    rows = cf.validation_loss(flow, Y, X, batch_size=70, per_row=True)
    assert rows.shape == (300,)
    assert np.isclose(rows.mean(), cf.validation_loss(flow, Y, X))


def test_train_history():
    ''' both trainers keep the loss per epoch: two curves of equal length, the
    best loss returned = the minimum of the validation curve. sbi: only when it
    converges (a capped run skips the check of its last epoch), hence the assert. '''
    Y, X = _data(n=500)
    cf = causalflow.CausalFlowA(device='cpu')
    cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
    _, best = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=1,
                             stop_after_epochs=2, max_num_epochs=50)
    h = cf.train_history
    assert 1 <= len(h['validation_loss']) < 50, 'did not converge'
    assert len(h['training_loss']) == len(h['validation_loss'])
    assert min(h['validation_loss']) == best

    sup = Support.Support()
    torch.manual_seed(0)
    sup.set_architecture(2, nhidden=16, nblock=2)
    _, best = sup._train(X, batch_size=50, num_iter=5, seed=0)
    h = sup.train_history
    assert len(h['training_loss']) == len(h['validation_loss']) == 5
    assert min(h['validation_loss']) == best


def test_ensemble_log_prob():
    ''' equal-weight mixture of two different flows, against the mixture formula
    written directly on sbi's log_prob; one flow = -validation_loss per row; the
    mixture is a density in Y (integrates to 1 at a fixed X) '''
    Y, X = _data(n=300)
    cf = causalflow.CausalFlowA(device='cpu')
    flows = []
    for seed in (1, 2):
        cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
        flow, _ = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=seed,
                                 stop_after_epochs=2, max_num_epochs=5)
        flows.append(flow)
    ours = cf.ensemble_log_prob(flows, Y[:, 0], X, batch_size=70)
    assert ours.shape == (300,)

    y = torch.as_tensor(Y, dtype=torch.float32)
    x = torch.as_tensor(X, dtype=torch.float32)
    with torch.no_grad():
        each = torch.stack([f.posterior_estimator.log_prob(y.unsqueeze(0), x)[0] for f in flows])
    ref = (torch.logsumexp(each, dim=0) - np.log(2)).numpy()
    assert np.allclose(ours, ref, atol=1e-5)
    # the two flows differ, so the check is not trivially one flow twice
    assert (each[0] - each[1]).abs().max() > 1e-2

    one = cf.ensemble_log_prob(flows[0], Y, X)
    assert np.allclose(one, -cf.validation_loss(flows[0], Y, X, per_row=True))

    grid = np.linspace(-15., 15., 6001)[:, None]
    dens = np.exp(cf.ensemble_log_prob(flows, grid, np.repeat(X[:1], len(grid), axis=0)))
    assert abs(np.trapezoid(dens, grid[:, 0]) - 1.) < 1e-3


class _GaussFlow:
    ''' stand-in for an sbi posterior: posterior_estimator.loss = -log N(y; x[:, 0] + shift, 1) '''
    class _Net:
        def __init__(self, shift):
            self.shift = shift

        def eval(self):
            return self

        def loss(self, y, x):
            return -torch.distributions.Normal(x[:, 0] + self.shift, 1.).log_prob(y[:, 0])

    def __init__(self, shift):
        self.posterior_estimator = self._Net(shift)


def test_ensemble_pit_gaussian():
    ''' two Gaussian stand-ins: u = mean of the two normal CDFs, truncated to the range (exact up to the grid) '''
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    Y = X[:, 0] + rng.normal(size=50) * 1.5
    cf = causalflow.CausalFlowA(device='cpu')
    flows = [_GaussFlow(-0.5), _GaussFlow(1.0)]
    u, mass, grid, cdf = cf.ensemble_pit(flows, Y, X, [[-10.], [10.]], n_grid=2001, rows_per_call=7, return_cdf=True)
    N = torch.distributions.Normal(0., 1.)
    mu = torch.as_tensor(X[:, 0])
    F = lambda y: 0.5 * (N.cdf(torch.as_tensor(y) - mu + 0.5) + N.cdf(torch.as_tensor(y) - mu - 1.0))
    ref = ((F(Y) - F(np.full(50, -10.))) / (F(np.full(50, 10.)) - F(np.full(50, -10.)))).numpy()
    assert np.abs(u - ref).max() < 1e-5
    assert np.abs(mass - 1).max() < 1e-5
    assert grid.shape == (2001,) and cdf.shape == (50, 2001)
    assert (np.diff(cdf, axis=1) >= 0).all() and np.allclose(cdf[:, 0], 0) and np.allclose(cdf[:, -1], 1)
    # outside the range: 0 below, 1 above
    u_out, _ = cf.ensemble_pit(flows, np.array([-11., 11.]), X[:2], [[-10.], [10.]], n_grid=2001)
    assert u_out[0] == 0 and u_out[1] == 1


def test_ensemble_pit_matches_draws():
    ''' trained flows: u = share of 40,000 draws (20,000 per flow, `sample_batched`: the box and causalflow's made sampler)
    at or below y, within 6 standard errors of a share (0.015) '''
    Y, X = _data(n=300)
    cf = causalflow.CausalFlowA(device='cpu')
    flows = []
    for seed in (1, 2):
        cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
        flow, _ = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=seed, stop_after_epochs=2, max_num_epochs=5)
        flows.append(flow)
    u, mass = cf.ensemble_pit(flows, Y[:10], X[:10], [[-10.], [10.]], n_grid=2001)
    assert np.abs(mass - 1).max() < 1e-3
    torch.manual_seed(0)
    x = torch.as_tensor(X[:10], dtype=torch.float32)
    draws = np.concatenate([f.sample_batched((20000,), x=x, show_progress_bars=False)[..., 0].numpy() for f in flows])
    share = (draws <= Y[:10, 0]).mean(axis=0)
    assert np.abs(u - share).max() < 0.015, np.c_[u, share]
    # the rows' percentiles are spread out, so the agreement is not a constant matched to a constant
    assert u.max() - u.min() > 0.3, u
