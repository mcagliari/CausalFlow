''' sbi 0.25's `made` sampler as patched in causalflow (`_made_mog_sample`): samples follow the density that `log_prob` gives
(synthetic data, small model; ~seconds on CPU) '''
import numpy as np
import torch

from sbi.utils.nn_utils import MADEMoGWrapper

from causalflow import causalflow


def _trained_flow():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 2))
    Y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * rng.normal(size=1000))[:, None]
    cf = causalflow.CausalFlowA(device='cpu')
    cf.set_architecture(arch='made', nhidden=16, num_mixture_components=2)
    flow, _ = cf._train_flow(Y, X, outcome_range=[[-10.], [10.]], seed=1, stop_after_epochs=2, max_num_epochs=50)
    return cf, flow, X


def z_of_means(cf, flow, X, n=100000):
    ''' per row of X: |mean of n samples - mean of the density on a grid over the outcome range| / the samples' SE '''
    grid = np.linspace(-10., 10., 4001)
    z = []
    torch.manual_seed(0)
    for x in X:
        logp = -cf.validation_loss(flow, grid, np.repeat(x[None], len(grid), axis=0), per_row=True)
        w = np.exp(logp - logp.max())
        mean = np.trapezoid(w * grid, grid) / np.trapezoid(w, grid)
        s = flow.sample((n,), x=torch.as_tensor(x[None], dtype=torch.float32), show_progress_bars=False).numpy().ravel()
        z.append(abs(s.mean() - mean) / (s.std(ddof=1) / np.sqrt(n)))
    return np.array(z)


def test_patch_installed():
    assert MADEMoGWrapper._sample is causalflow._made_mog_sample
    assert causalflow.SBI_MADE_MOG_SAMPLE is not causalflow._made_mog_sample


def test_samples_follow_density():
    ''' 5 rows, 100,000 samples each: no |z| above 4 (sbi's own sampler fails this, see the module doc of causalflow) '''
    cf, flow, X = _trained_flow()
    z = z_of_means(cf, flow, X[:5])
    assert z.max() < 4, z


def test_sample_shape_and_batched():
    ''' shapes as sbi's: (n, 1) for one x; (n, rows, 1) from sample_batched '''
    cf, flow, X = _trained_flow()
    one = flow.sample((7,), x=torch.as_tensor(X[:1], dtype=torch.float32), show_progress_bars=False)
    assert one.shape == (7, 1)
    many = flow.sample_batched((7,), x=torch.as_tensor(X[:3], dtype=torch.float32), show_progress_bars=False)
    assert many.shape == (7, 3, 1)
