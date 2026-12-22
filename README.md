# Assimilation Benchmark

Compare data assimilation updates under a common forecast model. Each run shares the initial ensemble and observations across methods, then lets each analysis drive its own next forecast.

The first case is **two-dimensional homogeneous Rayleigh–Bénard convection (RBC)**. It uses a doubly periodic Dedalus solver and four baselines.

| Method | Update |
| --- | --- |
| `no_da` | Keep the forecast ensemble unchanged |
| `enkf` | DAPPER ensemble Kalman filter with perturbed observations |
| `etkf` | DAPPER deterministic symmetric square-root transform |
| `letkf` | DAPPER local ensemble transform Kalman filter with a case-specific projection |

The default run is an integration test. It uses 16 snapshots of one independent coarse trajectory and three observation batches. Only LETKF uses localization. All filters run without inflation. A single trajectory cannot establish a method ranking.

## Quick start

Use Python 3.12 for the benchmark. Run these commands from the repository root on Linux.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
```

The tests run without the RBC archives or Dedalus. They check a scalar Gaussian posterior, reproducible EnKF updates, separation of cycling and free forecasts, a point-estimate adapter, the Hydra configuration, RBC station conventions, periodic distances and agreement between LETKF and global ETKF at infinite localization radius. They also cover independent runs, offline scoring, replay, missing observations, temperature-only masks and failure reporting.

## Run RBC

Preparing the RBC case needs three external HDF5 files and a Python interpreter with [Dedalus](https://dedalus-project.readthedocs.io/en/latest/pages/installation.html) and mpi4py. The archives are not distributed in this repository. The solver runs in a separate process, so its Python version can differ from that of the benchmark. The tested solver used Dedalus 3.0.5 on Python 3.10.

```bash
export DEDALUS_PYTHON=/path/to/dedalus-env/bin/python
export RBC_TRUTH=/path/to/truth.h5
export RBC_REFERENCE=/path/to/reference.h5
export RBC_NATIVE=/path/to/native.h5

# All four methods, using the same initial ensemble and observations
python run.py

# Run LETKF with a 12-cell support distance
python run.py method=letkf method.letkf.cutoff=12

# Reproduce the original three-method comparison
python run.py 'method=[no_da,enkf,etkf]'

# A single method, with fewer concurrent solver workers
python run.py method=etkf case.workers=2

# Compare two methods and choose a new output directory
python run.py 'method=[enkf,etkf]' 'frames=[0,30,60,90]' output=runs/comparison
```

The runner uses Hydra's composition API. Defaults live in [conf/config.yaml](conf/config.yaml) and [conf/case/rbc.yaml](conf/case/rbc.yaml). A run creates a new directory under `runs/`. An explicit output directory must not already exist.

## Prepare once and compare independent runs

Use the same prepared directory for every method in a comparison. Each preparation gets a distinct input ID, even when the seeds match. Set the four environment variables above for the initial preparation. The optional `dataset` label identifies your source trajectory or data release.

```bash
python run.py action=prepare dataset=rbc_v1 output=inputs/rbc01

# These runs can happen on different days. Only the solver environment is needed for forecasting.
python run.py inputs=inputs/rbc01 method=no_da output=runs/base
python run.py inputs=inputs/rbc01 method=letkf output=runs/local

# Write the per-frame table and a separate summary. No solver runs here.
python report.py runs/base runs/local --output results.csv > summary.csv

# Or select several methods in one process.
python run.py inputs=inputs/rbc01 'method=[no_da,enkf,etkf,letkf]' output=runs/group
```

Preparation reads the HDF5 archives once and integrates the initial ensemble to the first observation. The following files are sufficient to start an independent run.

| Prepared file | Contents |
| --- | --- |
| `experiment.yaml` | Input ID, case settings, state layout, time unit, observation seed, frame indices and member count |
| `initial.npy` | Original ensemble in restart variables |
| `clock.npy` | Output times through the final frame, including intermediate targets used by the solver |
| `obs_1.npz`, `obs_2.npz`, … | One batch per update in frame order, with time, values, sigma, positions and channel names |
| `background_30.npy` | Shared first forecast, named for the first observation frame |

Keep the sibling **`inputs/rbc01.reference.npz`** with the evaluator. The default local workflow reads it to score results. For a participant without the reference, distribute only the prepared directory and use `score=false`. Transfer the resulting run directory back for evaluation. The evaluator can supply relocated inputs and the matching reference.

```bash
python run.py inputs=inputs/rbc01 method=etkf score=false output=runs/submission
python report.py runs/submission --rescore --inputs inputs/rbc01 \
  --reference inputs/rbc01.reference.npz > submission.csv
```

`--rescore` recomputes and replaces the metric tables from saved states without calling the solver. The input ID must match the reference and run. The report accepts **run directories** containing `config.yaml`. Merge only identical input versions, replay sources, tasks and forecast schedules. The summary preserves separate runs, variables, regions, stages and forecast leads. It reports mean per-frame RMSE and the percentage decrease relative to a single matching nonzero `no_da` baseline. With no unique baseline that field stays empty.

Treat prepared files as immutable. To change the observation set, time grid, model settings or data, prepare a new directory. With `inputs=`, the RBC runtime still accepts `case.workers`, `case.timeout` and `case.solver_python`. For a quick experiment without `inputs=`, the runner prepares the input files inside its run directory and saves the reference next to it. Use explicit preparation when sharing inputs.

### Fixed-background replay (T1)

```bash
# First frame, directly from prepared inputs
python run.py task=replay inputs=inputs/rbc01 method=etkf output=runs/first

# Later frame, using the NoDA background saved above
python run.py task=replay inputs=inputs/rbc01 frame=60 \
  background_run=runs/base/no_da 'method=[etkf,letkf]' output=runs/replay60
```

Replay reads a single shared background and applies one fresh update per method. It needs neither the original archives nor Dedalus. A later frame requires the **method directory** of a cycling run on the same input. Methods are initialized with `analysis_seed`. Prior method history, including earlier random draws, is not restored.

### Temperature-only observations

```bash
python run.py action=prepare 'case.channels=[T]' output=inputs/temperature
python run.py inputs=inputs/temperature output=runs/temperature
```

Choose any subset of `[T,u,w]`. The station generator draws all three errors in the original order before selecting channels. With identical sites, frames and seed, the retained readings are identical. `case.channels=[]` exercises the empty-batch path. The runner skips the update and copies the forecast unchanged.

## RBC data and model

The default paths are under `data/rbc/`. Arrays use **x, z** spatial order. Times are in free-fall units. The first two files share the same clock. The native background archive has its own clock.

| File | Required datasets | Attributes |
| --- | --- | --- |
| `truth.h5` | `time_Tff`, `x`, `z`, and `theta`, `u`, `w` each shaped [time, 256, 256] | `layout="time,x,z"`, `temperature="T=1-z+theta"`, `Ra=6.2e7`, `Pr=1` |
| `reference.h5` | `time_Tff`, `state` [time, 2, 64, 64], `fields` [time, C, 64, 64] with θ, u, w first | `completed=true` |
| `native.h5` | `time_Tff`, `state` [time, 2, 64, 64] at the configured background times | `completed=true` |

The restart state contains streamfunction ψ and temperature perturbation θ. The solver enforces zero spatial mean for both. The physical variables are T = 1 − z + θ, u = −∂ψ/∂z and w = ∂ψ/∂x. The 64² reference is a Fourier projection of the 256² truth, excluding Nyquist modes. It is used for scoring only. The native archive must be generated independently of the truth.

The default 4 × 4 station array supplies T, u and w at each location in that order. Measurement noise is independent Gaussian with standard deviations 0.03, 0.05 and 0.05 in model units. The observation generator reads the fine grid. The filter evaluates the same physical coordinates on its own grid.

### LETKF on the RBC grid

The runner calls the [DAPPER 1.9.0 LETKF analysis](https://github.com/nansencenter/DAPPER/blob/b238f0881e5001705bb08c15f44baad3f7f021b8/dapper/da_methods/ensemble.py#L556-L663) (`local_analyses`) at each observation time. The benchmark controls forecast integration and scoring. Each grid point groups T, u and w in one local analysis. Distances use the shortest path on the periodic grid.

`method.letkf.cutoff` is the distance in grid cells where the Gaspari–Cohn weight reaches zero. The [default](conf/method/letkf.yaml) is 8 cells, half the station spacing. DAPPER uses `loc_rad = cutoff / 3.64` for this kernel and drops weights at or below 0.001. This setting was explored on the short RBC example. Choose it on separate validation data for a formal evaluation.

The RBC adapter projects the velocity increments onto divergence-free Fourier modes, recovers the streamfunction increment and removes mean and Nyquist modes from both restart increments. This projection can affect cells beyond the direct observation support.

### Cycling (T2) and free forecasts (T3)

- **Shared first forecast.** Every ensemble method receives an identical copy of the frame-30 background. Single-state methods start from its mean.
- **Cycling.** The solver propagates each method's own analysis to the next observation. The default updates are at frames 30, 60 and 90.
- **Free forecast.** `forecast_origin=1` selects the analysis at `frames[1]`. The first free lead reuses the next background before its update. The branch continues to frame 90 without assimilating later observations. Set `forecast_origin=null` to disable this branch.

### Outputs and scoring

| Path within a run | Contents |
| --- | --- |
| `config.yaml` | Input ID, resolved paths, task, methods, parameters and seeds |
| `<method>/{background,analysis,free}_<frame>.npy` | Restart states [member, channel, x, z] for the requested task |
| `<method>/metrics.csv`, `<method>/timing.json` | Per-method scores and execution costs |
| `metrics.csv`, `timing.json` | Combined records for this invocation |
| `<method>/failure.json` | Stage, frame when available, and error if a method failed |

Each method saves its own results before the next method starts. A failure stops the command with a nonzero exit status. The report excludes failed and incomplete methods and lists them on stderr. Use `--rescore` for results that were produced with `score=false`.

RMSE measures ensemble-mean error against the projected reference. Spread is the spatial RMS of sample standard deviations. CRPS scores the empirical distribution. Single-state methods leave spread and CRPS empty. Empty groups have a count of zero and blank scores.

| Region | Support for each channel |
| --- | --- |
| `all` | Entire grid |
| `stations`, `off_station` | Cells with any reading and their complement. Older tables called the complement `unobserved`. |
| `direct`, `not_direct` | Cells with a reading of the specific channel and their complement |

For 16 temperature-only stations on a 64² grid, T has 16 direct cells and 4,080 remaining cells. Each velocity has zero direct cells and 4,096 remaining cells. These overlapping regions are scored separately. Free-forecast regions describe the target-time observation layout for evaluation only. Free forecasts use zero new readings.

## Add a method

Implement the two methods in [contracts.py](contracts.py). The runner passes a native array with a leading member axis. `observe(background)` returns one predicted value per member and observation. The adapter returns a complete restart state of the same shape. For example, add `my_method.py`:

```python
class MyUpdate:
    def initialize(self, spec, seed):
        self.spec = spec

    def update(self, background, obs, observe):
        innovation = obs.values[None, :] - observe(background)
        # Replace this identity baseline with your correction.
        return background
```

Add `conf/method/mine.yaml`:

```yaml
mine:
  _target_: my_method.MyUpdate
```

Run `python run.py 'method=[no_da,mine]'`. For a learned method, pass the checkpoint path through the method config and load it once in `initialize`. Set the class attribute `point = True` for a deterministic model that consumes the mean of the first forecast and then propagates one state. A network predicting physical fields must map them back into valid solver variables. Training and checkpoint selection are external to the runner.

## Add a physical system

Create a package in `cases/<name>/`, implement the case interface in [contracts.py](contracts.py), then point `conf/case/<name>.yaml` at the exported class with `_target_`. Select it with `python run.py case=<name>`.

For example, [cases/rbc/case.py](cases/rbc/case.py) owns data loading, the observation operator, state validation and scoring. It runs [solver.py](cases/rbc/solver.py) in the Dedalus environment. The [case tests](cases/rbc/test_rbc.py) live alongside the implementation. [test_benchmark.py](test_benchmark.py) uses a scalar example to exercise the shared runner independently of RBC.

The input writer omits the values of case attributes named in `source_keys` and `runtime_keys` from the public case settings. The case must accept `None` for omitted source paths when using prepared inputs. Runtime keys take their local values from the case configuration. Each observation frame must have a matching reference field of consistent shape. Only load trusted Hydra configurations and run directories.

To support LETKF, supply a `LocalGrid` in the case's `Spec`. It maps native states to co-located fields, converts field increments back to native increments and computes distances from flattened grid points to observation positions. Other methods can omit it. For a case without a local grid, select methods explicitly, e.g. `'method=[no_da,enkf,etkf]'`.

This version supports sequential, same-shape updates with diagonal observation errors. The plugin API passes the current batch and a forward observation function. It assumes trusted local code and does not sandbox third-party submissions. Windowed smoothers, training pipelines and parameter estimation require additional interfaces.

## Dependencies and license

The ensemble updates and empirical CRPS use [DAPPER 1.9.0](https://github.com/nansencenter/DAPPER). [Dedalus](https://dedalus-project.org/) integrates the RBC equations, and [Hydra](https://hydra.cc/) composes configurations.

The project code is released under the [MIT License](LICENSE).
