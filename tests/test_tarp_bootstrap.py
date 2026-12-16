''' `BaseCausalFlow.tarp_bootstrap`: TARP curves under resampling of rows or of
whole groups of rows (synthetic samples, no flows; ~10 s on CPU) '''
import numpy as np
import pytest

from causalflow.causalflow import BaseCausalFlow

RANGE = [[-5.], [15.]]
N_GROUPS, GROUP_SIZE, NSAMPLE = 100, 10, 200


def _data(rng):
    ''' rows in groups of GROUP_SIZE sharing a noise width (0.25 or 2) that the
    samples ignore (they all have width 1): rows of a group are not independent
    for TARP. Rows shuffled, so a group's rows are not contiguous. '''
    n = N_GROUPS * GROUP_SIZE
    mu = rng.uniform(3, 7, n)
    groups = np.repeat(np.arange(N_GROUPS), GROUP_SIZE)
    width = rng.choice([0.25, 2.0], N_GROUPS)[groups]
    Y = mu + width * rng.normal(size=n)
    samples = mu[None, :] + rng.normal(size=(NSAMPLE, n))
    order = rng.permutation(n)
    return samples[:, order, None], Y[order, None], groups[order]


def test_reproducible_and_inputs_unchanged():
    samples, Y, groups = _data(np.random.default_rng(0))
    copies = samples.copy(), Y.copy(), groups.copy()
    alpha, ecp1 = BaseCausalFlow.tarp_bootstrap(samples, Y, RANGE, groups=groups, n_boot=20, seed=3)
    _, ecp2 = BaseCausalFlow.tarp_bootstrap(samples, Y, RANGE, groups=groups, n_boot=20, seed=3)
    assert ecp1.shape == (20, len(alpha)) and len(alpha) == 101
    np.testing.assert_array_equal(ecp1, ecp2)
    for a, b in zip((samples, Y, groups), copies):
        np.testing.assert_array_equal(a, b)


def test_bad_groups_raise():
    samples, Y, groups = _data(np.random.default_rng(0))
    with pytest.raises(ValueError):
        BaseCausalFlow.tarp_bootstrap(samples, Y, RANGE, groups=groups[:-1], n_boot=2)


def test_group_bootstrap_matches_spread_over_datasets():
    ''' the spread of the TARP curve at alpha = 0.25 over 300 independent data
    sets is the target. The group bootstrap of one data set must match it (within
    25%); the row bootstrap, which treats rows of a group as independent, is too
    narrow (probe 2026-12-15: ratio 0.66-0.72 on 3 data sets; group 0.98-1.10). '''
    rng = np.random.default_rng(0)
    level = 0.25
    truth = []
    for k in range(300):
        samples, Y, _ = _data(rng)
        alpha, ecp = BaseCausalFlow._tarp_coverage(samples, Y, RANGE, seed=k)
        truth.append(np.interp(level, alpha, ecp))
    sd_true = np.std(truth)

    samples, Y, groups = _data(rng)
    alpha, ecp_g = BaseCausalFlow.tarp_bootstrap(samples, Y, RANGE, groups=groups, n_boot=500, seed=1)
    _, ecp_r = BaseCausalFlow.tarp_bootstrap(samples, Y, RANGE, n_boot=500, seed=1)
    i = np.argmin(np.abs(alpha - level))
    sd_group = ecp_g[:, i].std(ddof=1)
    sd_row = ecp_r[:, i].std(ddof=1)
    assert abs(sd_group / sd_true - 1) < 0.25, (sd_group, sd_true)
    assert sd_row / sd_true < 0.8, (sd_row, sd_true)
