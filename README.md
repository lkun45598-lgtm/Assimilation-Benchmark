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

The tests run without the RBC archives or Dedalus. They check a scalar Gaussian posterior, reproducible EnKF updates, separation of cycling and free forecasts, a point-estimate adapter, the Hydra configuration, RBC station conventions, periodic distances and agreement between LETKF and global ETKF at infinite localization radius.

## Run RBC

The RBC case needs three external HDF5 files and a Python interpreter with [Dedalus](https://dedalus-project.readthedocs.io/en/latest/pages/installation.html) and mpi4py. The archives are not distributed in this repository. The solver runs in a separate process, so its Python version can differ from that of the benchmark. The tested solver used Dedalus 3.0.5 on Python 3.10.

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

### Inputs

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

### What the run measures

- **Shared first update.** All four methods start from an identical frame-30 background. Comparing their first analyses isolates one update.
- **Cycling.** The solver propagates each method's own analysis to the next observation. The default updates are at frames 30, 60 and 90.
- **Free forecast.** `forecast_origin=1` selects the analysis at `frames[1]`. The first lead is the next background before its update. The branch continues to frame 90 without assimilating the frame-60 observations.

### Outputs

| Path within a run | Contents |
| --- | --- |
| `config.yaml` | Resolved settings, paths and seeds |
| `initial.npy`, `obs_*.npz` | Shared initial ensemble and noisy observation batches |
| `<method>/{background,analysis,free}_<frame>.npy` | Restart states [member, channel, x, z] |
| `metrics.csv` | One row per method, stage, frame, region and physical variable |
| `timing.json` | Forecast and update times, including worker startup for forecasts |

RMSE measures the error of the ensemble mean against the projected reference. Spread is the spatial RMS of the sample standard deviation. CRPS scores the empirical ensemble distribution. The regions are the full grid, station cells and all remaining cells. Station scores compare with the projected reference, not the noisy measurements. Spread and CRPS are empty for single-state methods.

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

To support LETKF, supply a `LocalGrid` in the case's `Spec`. It maps native states to co-located fields, converts field increments back to native increments and computes distances from flattened grid points to observation positions. Other methods can omit it. For a case without a local grid, select methods explicitly, e.g. `'method=[no_da,enkf,etkf]'`.

This version supports sequential, same-shape updates with diagonal observation errors. The plugin API passes the current batch and a forward observation function. It assumes trusted local code and does not sandbox third-party submissions. Windowed smoothers, training pipelines and parameter estimation require additional interfaces.

## Dependencies and license

The ensemble updates and empirical CRPS use [DAPPER 1.9.0](https://github.com/nansencenter/DAPPER). [Dedalus](https://dedalus-project.org/) integrates the RBC equations, and [Hydra](https://hydra.cc/) composes configurations.

The project code is released under the [MIT License](LICENSE).
