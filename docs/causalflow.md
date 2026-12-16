# `causalflow.causalflow`

Treatment-effect estimators built on conditional normalizing flows q(Y | X).
Reference: Cano & Hahn (2024), arXiv:2312.03843. Support checks: [`support.md`](support.md).
Status: upstream `e73a4f6` + step-3a port to sbi 0.25 (branch `work`, 2026-11-18; verified by
workspace `notebooks/01_causalflow_smoke.ipynb`) + step-3b validation split (2026-11-20, notebook 06). Open issues → workspace `Plan.md` §3.

## Public API

### `BaseCausalFlow(device=None)`
Shared machinery; `device` defaults to `'cuda'` if available, else `'cpu'`.

| method | does | returns |
|---|---|---|
| `set_architecture(arch='made', nhidden=64, ntransform=2, nblocks=2, num_mixture_components=2, batch_norm=True)` | stores an `sbi.neural_nets.posterior_nn` builder in `self._nde` (for `made`, only `nhidden` and `num_mixture_components` take effect, see notes) | `None` |
| `_train_flow(Y, X, outcome_range, inverse_cdf=False, training_batch_size=50, learning_rate=5e-4, seed=None, verbose=False, **train_kwargs)` | trains q(Y\|X) with sbi SNPE; Y, X as N×D arrays (1-D promoted). `seed` → `torch.manual_seed` (global) before training; `train_kwargs` → sbi `train` (`validation_fraction`, `stop_after_epochs`, `max_num_epochs`, `clip_max_norm`) | `(flow, best_valid_loss)`: sbi's `best_validation_loss` on its internal split, **lower is better** (was a log-prob before the port); also sets `self.train_history` (2026-12-11): `{'training_loss', 'validation_loss'}`, one value per epoch from sbi's `_summary` (length = epochs; `best_valid_loss` = minimum of `validation_loss` when sbi converged) |
| `validation_loss(flow, Y, X, batch_size=10000, per_row=False)` | mean −log q(Y\|X) over held-out data via `flow.posterior_estimator.loss` — the quantity sbi minimizes; the hyper-parameter objective on an external (e.g. group-disjoint) validation set. `per_row=True` (2026-12-10): the N per-row losses, to score subsets from one pass (floody's monitor loss) | float (or N array), lower is better |
| `ensemble_log_prob(flows, Y, X, batch_size=10000)` | per-row log-density of the equal-weight mixture of the flows (the ensemble `_sample` draws from), log((1/K) Σₖ qₖ(Y\|X)), from `validation_loss(per_row=True)` of each flow; untruncated like it. Minus its mean = the ensemble's loss (2026-12-11, for the marginal-domination check, workspace `docs/drafts/marginal_domination_check.md`). Test: `tests/test_validation_loss.py` (mixture formula on sbi's `log_prob`, one flow = −`validation_loss`, integrates to 1 in Y) | N array, higher is better |
| `ensemble_pit(flows, Y, X, outcome_range, n_grid=651, rows_per_call=100, return_cdf=False)` | 1-D outcomes: percentile u of each Y in its own predicted distribution (the ensemble's density truncated to `outcome_range`, as `_sample` draws), by trapezoid integration of `ensemble_log_prob` on `n_grid` points over the range and linear interpolation at Y; no samples. `mass` = untruncated density over the range (≈ 1; far from 1 → grid too coarse). 2026-12-11, for the tail check (workspace `docs/drafts/tail_check.md`). Tests: `tests/test_validation_loss.py` (exact on Gaussian stand-ins; = share of 40,000 draws ≤ Y on trained flows) | `(u, mass)` (+ `grid`, `cdf` N×n_grid if `return_cdf`) |
| `_sample(flows, X, Nsample=10000, progress_bar=False)` | draws Y ~ q(Y\|X) at one X; `flows` may be a list (ensemble) | `(Nsample, D_y)` array |
| `_tarp_coverage(samples, Y, outcome_range, seed=None)` (static) | rescales samples (Nsample×N×D_y) and Y (N×D_y) to [0,1] by `outcome_range`, then `tarp.get_tarp_coverage(norm=False, seed=seed)` (`seed` → tarp's reference points; 2026-12-15) | `(alpha, ecp)` |
| `tarp_bootstrap(samples, Y, outcome_range, groups=None, n_boot=2000, seed=None, alpha=None)` (static) | TARP curves of `_tarp_coverage` under resampling with replacement of rows, or of whole groups of rows (`groups`: one label per row; rows of a group not independent, e.g. same month), each resample drawn from the original arrays (unchanged) with a fresh tarp seed, all from `np.random.default_rng(seed)`; each curve interpolated onto `alpha` (default 101 levels). For an interval on the curve over units, e.g. `np.percentile(ecp, [2.5, 97.5], axis=0)` (2026-12-15). Test: `tests/test_tarp_bootstrap.py` (group bootstrap = spread over 300 independent synthetic data sets within 25% where rows of a group share a noise width; the row bootstrap there is too narrow) | `(alpha, ecp)`, ecp n_boot×len(alpha) |
| `_validate(flows, X_test, Y_test, outcome_range, Nsample=10000, verbose=False, seed=None, return_samples=False)` | samples q(Y\|X_test) (unseeded) and calls `_tarp_coverage(seed=seed)`; `outcome_range` **required** (as in training); `return_samples` (2026-12-15) also returns the samples, e.g. for `tarp_bootstrap` | `(alpha, ecp)` (+ samples Nsample×N×D_y) |
| `_torch_load_flow(path)` | `torch.load(map_location=device, weights_only=False)`, then `flow._device = device` | flow |
| `_load_flow(flow_name)` | one pickled flow via `_torch_load_flow` | flow |
| `_load_flows_optuna(study_name, study_dir, n_ensemble=5, verbose=False)` | loads the `n_ensemble` lowest-objective completed trials; layout and journal storage in [`study.md`](study.md) (SQLite until 2026-11-20) | list of flows |

### `CausalFlowA(device=None)` — binary treatment, both arms well sampled
Holds `flow_treated`, `flow_control`, `support_treated`, `support_control`.
- `CATE(X, Nsample, Nsupport, support_threshold=0.95, progress_bar, transf=None)` →
  `mean(transf(Y_T)) − mean(transf(Y_C))` at one covariate vector X; warns if X is out of
  either support.
- Train/load: `train_flow_treated/control(Y, X, **_train_flow kwargs)`,
  `load_flow_treated/control(path)`, `load_flows_optuna_treated/control(study, dir, n_ensemble)`,
  `train_support_treated/control(X, nhidden, nblock, batch_size, learning_rate, num_iter, clip_max_norm, verbose)`,
  `load_support_treated/control(Support)`.

### `CausalFlowB(base, device=None)` — one well-sampled "base" arm (`'control'` or `'treated'`)
Holds `flow_base`, `support_base`.
- `CTE(X, Y, ...)` → per-unit effect: observed Y of the other arm minus the predicted base mean
  (sign flips when `base='treated'`).
- `CATE(Xs, Ys, ...)` → mean of CTEs over the units **inside** the base support; the others are
  dropped with a warning. Only scenario B drops; A and C just warn.
- `train_flow`, `load_flow`, `load_flows_optuna`, `train_support`, `load_support`.

### `CausalFlowC(device=None)` — continuous treatment
One flow q(Y | X, T) on the concatenation `[X, T]`, support on p(X, T).
- `CATE(X_fid, T_fid, dT, ...)` → `mean(Y | X_fid, T_fid+dT) − mean(Y | X_fid, T_fid)`.
- `train_flow(Y, X, T)`, `train_support(X, T, ...)`, plus the usual load methods.

Without a support flow, every estimator warns and skips the support check (B's `CATE` then
averages over all given units). All estimators return a **point estimate** (no uncertainty). `transf` is applied to samples
before averaging (e.g. `10**x` for flows trained on log10 Y → mean of 10**Y).

## Design notes

- **sbi as a conditional density estimator.** In sbi's terms Y is "θ" and X is "x", so the
  "posterior" is q(Y|X). The `BoxUniform(outcome_range)` prior is not a Bayesian prior: at
  sampling, sbi rejects draws outside its range, so `outcome_range` acts as a hard
  truncation of Y. **Read in sbi 0.25.0 (2026-12-09, code reading, no test):** training ignores
  the box — `append_simulations` checks only type / batch size / dtype (no support check on Y),
  the round-0 loss is the flow's −log q(Y|X) on every row (`npe_base._loss`), z-scoring of Y
  uses the training data, not the box — so rows outside it are trained on. Sampling:
  `DirectPosterior.sample` = rejection with `within_support(prior)` (bounds included,
  `low <= y <= high`); sbi only logs a warning below 1% acceptance. `validation_loss` (and
  so the Optuna objective) scores the untruncated flow, while `_sample` / CATE use the
  truncated one. `_tarp_coverage` maps Y outside the box outside [0, 1].
- **Decision (2026-11-17): keep sbi, port to sbi 0.25** (option (a)), instead of replacing
  it with a hand-written loop (option (b), reconsidered in restructuring if needed).
  Consequences:
  - summary key: only `best_validation_loss` (minimize) exists from sbi 0.23 on; the
    current `best_validation_log_prob(s)` lookup crashes.
  - sbi's internal `validation_fraction` split is a random row split that cannot be replaced.
    Hyper-parameter selection must use an **external validation set**, held out before
    `append_simulations`, scored with `density_estimator.loss(y_val, x_val).mean()`.
    The internal split then only governs early stopping.
- **Choosing the validation grouping.** The split should copy the generalization the result
  claims: by zipcode (new places), by community (CRS is assigned per community), by
  year/event (new storms), or by row (known places, new covariates). Rows repeated per
  zipcode (zipcode × month in FEMA) leak through a random split. Selection over many Optuna
  trials also overfits the validation set, so final checks need a separate, untouched test
  set. **Implemented 2026-11-20:** grouping is selectable — [`split.md`](split.md) takes an
  optional `groups` array (group-disjoint split; `None` → random rows, the default);
  applications map their own keys to it (floody: `random` / zipcode / year-month) and
  score trials with `validation_loss` on the external validation set. sbi's internal
  early-stopping split stays random (no `get_dataloaders` override). Tested in
  `tests/test_validation_loss.py`: `validation_loss` on sbi's own `val_indices` = its
  `best_validation_loss`; `Support.validation_loss` = `_train`'s best loss; same `seed` →
  same flow. Arguments per option: workspace `Plan.md` §3b.
- **sbi 0.25 training quirks** (read in `sbi/inference/trainers`):
  - the internal validation loss is divided by (number of batches × batch size), not by
    the number of validation rows → slightly low when the last batch is partial;
    `validation_loss` is an exact mean.
  - the best-epoch weights are restored only when training *converges*
    (`stop_after_epochs`); if `max_num_epochs` stops it, the flow keeps the last epoch's
    weights while `best_validation_loss` refers to an earlier epoch. Cap epochs in tests
    only.
- **1-D outcome.** For D_y = 1, sbi's `maf` reduces to a Gaussian; `made` with
  `num_mixture_components > 1` (mixture of Gaussians) is the flexible option.
- **`made` in sbi 0.25 ignores most architecture kwargs.** `build_made`
  (`sbi/neural_nets/net_builders/flow.py`) hard-codes `num_blocks=5`, `use_batch_norm=False`
  and has no transforms: `ntransform`, `nblocks`, `batch_norm` are silent no-ops; only
  `nhidden` and `num_mixture_components` matter. `maf`/`nsf` do honour them. Whether old
  sbi did for `made` is unknown. Optuna search spaces must match the arch (Plan §3b).
  Checked 2026-12-09 by parameter count: `ntransform`, `nblocks`, `batch_norm` change nothing for `made`. **Naming trap:**
  sbi's documented `num_components` ("ignored if not mdn") does not reach `made`; `build_made` takes `num_mixture_components`
  (default 10), which is the name `set_architecture` passes, so renaming it would silently give 10 components.
- **`made` sampler patched (2026-12-11).** sbi 0.25's `MADEMoGWrapper` puts a dummy first feature, held at 0, in front of
  Y in `_log_prob`, but its `_sample` calls nflows' `MixtureOfGaussiansMADE.sample`, which draws the dummy from its own
  never-trained mixture and then Y given that value: samples did not follow the trained density (mean of 10^Y up to +24%,
  P(Y > 5) up to ×3 on a trained floody flow; the size differs by flow). Importing `causalflow.causalflow` replaces
  `MADEMoGWrapper._sample` with `_made_mog_sample` (dummy held at 0; tensors on the context's device, which nflows puts on
  the CPU); pickled flows refer to the class, so loaded flows use it too. sbi's own method: `SBI_MADE_MOG_SAMPLE`. Test
  `tests/test_made_sample.py` (sample means vs the grid-integrated density; sbi's own method gives |z| 14–73 there, the
  patch < 2.2; a new density estimator or sbi version: extend this test before a result rests on samples). Still in sbi `main` 2026-12-11 (workspace `docs/references.md` [26]–[28]); record: workspace notebook 36.
  `_log_prob` is not patched (its CPU `zeros` only matter for GPU training).
- **Ensembles** are plain lists, equal-weight mixtures: each member contributes
  `int(Nsample / Nflow)` draws.
- **Saved models** are whole pickled sbi posteriors: they load only under matching
  library versions. Kept deliberately (decided 2026-11-20, as in simbig2; state_dict +
  config rejected for now: it would still break when sbi changes a builder); version
  matching is tracked by per-machine lock files in the workspace. `_torch_load_flow` handles GPU-trained → CPU (`map_location` moves the
  tensors but not the pickled `_device` string, which it resets) and passes
  `weights_only=False` (torch ≥ 2.6 defaults to True, which refuses whole objects).
- **TARP (`_validate`)** — checked against installed tarp 0.1.1 (`tarp/drp.py`):
  - `get_drp_coverage` is a deprecated wrapper (removal planned in 0.2.0) that returns
    `get_tarp_coverage(..., norm=True)`, i.e. **`(ecp, alpha)`**. The pre-port `_validate`
    unpacked it as `alpha, ecp` → outputs **swapped** under tarp 0.1.1. Fixed in 3a:
    `_tarp_coverage` calls `get_tarp_coverage` directly.
  - `references="random"` are **always** drawn from U[0,1]^D (hard-coded), whatever `norm`.
    `norm=True` maps samples and Y into that cube by the empirical min/max of the *test-set*
    Y; flow samples outside that range land outside [0,1] (tarp issue #14, an asymmetry that
    grows with dimension). `norm=False` on raw units leaves the references off the data.
  - **Implemented (choice from simbig2, measured there):** rescale samples and Y by the
    known bounds — here `outcome_range`, which sbi enforces on samples — then call with
    `norm=False`. simbig2 found this offset-invariant, while raw `norm=False` inflated a
    known bias ~3.3× and distorted its shape; it is not a no-op in 1-D (curves moved by up
    to 0.30). Not yet re-measured on CausalFlow outcomes (inference that it transfers).
  - Do not use `bootstrap=True`: each iteration overwrites one simulation with another,
    cumulatively and **in place** (mutates the caller's arrays). simbig2 measured its σ
    ~15% too small and replaced it with a proper resampling bootstrap. `tarp_bootstrap`
    is that bootstrap (as simbig2's `boot_proper`: sample once, resample the original
    arrays, fresh reference seed per resample), with group resampling added: simbig2
    found a row bootstrap 2.7× too narrow when rows came in clusters (20 per cosmology).
    In 1-D, grouping matters little near α = 0.5 (the reference's side, drawn per row,
    decorrelates the rows) and more at the ends of the curve (synthetic probe 2026-12-15; the
    mechanism is inference).
  - tarp reseeds numpy's global RNG inside every call (`np.random.seed(seed)`, default
    `None` = OS entropy): results are not reproducible unless `seed=` is passed, and the
    caller's numpy state is reset.
  - Measured (workspace notebook 01, 1-D, 1000 units): a constant 0.5σ bias is at the
    noise level (max|ecp−α| ≈ 0.03–0.05); width errors give ≈ 0.25–0.30 (overconfidence
    crosses the diagonal, underconfidence lies above it). TARP cannot separate bias from
    width and can miss bias entirely; pair it with point-estimate checks.
- **Duplication.** Subclasses differ only in which models they hold and the estimator
  formula; `train_support_*` (×4) and `load_*` (×8) are copy-pasted, which is where the
  (fixed) `load_flow_control` bug came from.
- **Multi-dimensional Y.** `np.mean` in the estimators averages over all axes: correct
  only for D_y = 1.
- **Reproducibility.** `_train_flow(seed=...)` seeds torch's global RNG (sbi takes no
  generator): initialization, sbi's split (`torch.randperm`) and batches. GPU runs may
  still differ slightly. Default `None` = unseeded, as before.

## Cross-references
- Workspace `Plan.md` §2 (versions), §3 (bugs, validation split, TARP).
- `support.md` — support flows used by every estimator.
