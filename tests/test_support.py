''' Support z-scores X inside the flow, from its internal training rows
(synthetic data, small models; ~seconds on CPU) '''
import numpy as np
import torch

from causalflow import support as Support

SCALE = np.array([1000., 1.])
SHIFT = np.array([5., 0.])


def _X(n=1000):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 2))
    X[:, 1] = X[:, 0] + 0.5 * X[:, 1] ** 2
    return X


def _fit(X):
    sup = Support.Support()
    torch.manual_seed(0)
    sup.set_architecture(X.shape[1], nhidden=16, nblock=2)
    flow, best = sup._train(X, batch_size=50, num_iter=5, seed=0)
    sup.flow_support = flow
    return sup, flow, best


def test_first_layer_zscores_the_training_rows():
    ''' first transform = fixed z-score of the 90% training rows (same split as _train) '''
    X = _X()
    _, flow, _ = _fit(X)
    train = X[np.random.default_rng(0).permutation(len(X))[:int(0.9 * len(X))]]
    to_z = flow._transform._transforms[0]
    z, _ = to_z(torch.tensor(train, dtype=torch.float32))
    z = z.numpy()
    assert np.allclose(z.mean(axis=0), 0, atol=1e-5)
    assert np.allclose(z.std(axis=0, ddof=1), 1, atol=1e-5)
    assert len(list(to_z.parameters())) == 0, 'the z-score layer must not be trained'


def test_affine_rescaling_of_X_only_shifts_log_p():
    ''' one column x 1000 + 5: same training, log p lower by log 1000, same support shares
    (same base samples) '''
    X = _X()
    sup, _, best = _fit(X)
    sup_s, _, best_s = _fit(X * SCALE + SHIFT)
    assert abs((best_s - best) - np.log(1000.)) < 1e-3
    Xq = X[:200]
    torch.manual_seed(1)
    share = sup.check_support(Xq, Nsample=5000, return_support=True)
    torch.manual_seed(1)
    share_s = sup_s.check_support(Xq * SCALE + SHIFT, Nsample=5000, return_support=True)
    assert np.max(np.abs(share - share_s)) <= 2 / 5000
