# Assimilation Benchmark

Compare data assimilation updates under a common forecast model. Each run shares the initial ensemble and observations across methods, then lets each analysis drive its own next forecast.

The example case is **two-dimensional homogeneous Rayleigh–Bénard convection (RBC)**. It uses a doubly periodic Dedalus solver and four default baselines. A [CPU example](#try-the-ai-interface-on-cpu) exercises learned updates without the external data or solver.

| Method | Update |
| --- | --- |
| `no_da` | Keep the forecast ensemble unchanged |
| `enkf` | DAPPER ensemble Kalman filter with perturbed observations |
| `etkf` | DAPPER deterministic symmetric square-root transform |
| `letkf` | DAPPER local ensemble transform Kalman filter with a case-specific projection |

The default run is an integration test. It uses 16 snapshots of one independent coarse trajectory and three observation batches. Only LETKF uses localization. All filters run without inflation. A single trajectory cannot establish a method ranking.

## Quick start

Use Python 3.12 on Linux. Start in the cloned repository.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
assimilation-benchmark --help
assimilation-benchmark check method=etkf
```

The installed command works from any directory. Relative input and output paths resolve from the working directory. Use `python -m assimilation_benchmark` in place of `assimilation-benchmark` to select a specific interpreter. For development, install with `python -m pip install -e .` and run `python -m unittest -v` from the checkout.

| Command | Input | Output |
| --- | --- | --- |
| `demo` | New directory | Two analytic samples, references and an index |
| `check` | Method and optional case or sample | Interface checks and exit status |
| `run` | Hydra overrides for one case, sample or suite | Prepared inputs or independent method results |
| `report` | One or more sample runs | CSV on stdout, with optional offline scoring |
| `suite-report` | Suite runs and a new output directory | Coverage, paired comparisons and summaries |

### Repository layout

```text
assimilation_benchmark/
  cli.py, config.py            Command dispatch and Hydra configuration
  conf/                        Case and method defaults
  contracts.py                 Case, observation and method interfaces
  cases/rbc/                   RBC adapter and separate Dedalus worker
  methods.py, examples/        Baselines, example AI adapter, weights and demo
  dataset.py, inputs.py        Sample selection and shared inputs
  check.py, run.py             Plugin checks and experiment loop
  checkpoint.py                Local restart state
  metrics.py, report.py        Field metrics and single-sample reports
  suite_report.py              Coverage and comparisons across samples
tests/                         CPU tests
pyproject.toml                 Package definition and command entry point
requirements.txt               Runtime dependencies read by the build
```

The checkout still accepts `python run.py`, `python check.py`, `python report.py`, `python suite_report.py` and `python -m examples.make_demo`. New plugins should use qualified imports such as `from assimilation_benchmark.contracts import Observation`. The loader translates the previous built-in Hydra targets in saved inputs and run configurations in memory. External plugin classes must remain importable under their recorded names.

The tests run without the RBC archives or Dedalus. They check a scalar Gaussian posterior, reproducible EnKF updates, separation of cycling and free forecasts, a point-estimate adapter, the Hydra configuration, RBC station conventions, periodic distances and agreement between LETKF and global ETKF at infinite localization radius. They also cover independent runs, offline scoring, replay, missing observations, temperature-only masks and failure reporting.

### Check a plugin

Run [check.py](assimilation_benchmark/check.py) before starting a long experiment. It uses the same Hydra method configuration, initialization and update checks as [run.py](assimilation_benchmark/run.py). Choose one input mode.

```bash
# Public analytic sample. No archives or Dedalus required.
assimilation-benchmark check method=etkf
assimilation-benchmark check 'method=[ai_point,ai_ensemble,ai_samples]'

# One prepared sample. Its experiment.yaml selects the case.
assimilation-benchmark check inputs=inputs/rbc01 method=letkf

# Check only the update when the reference and solver are unavailable.
assimilation-benchmark check inputs=inputs/rbc01 method=ai_samples task=replay score=false

# Exercise a source case, including load and integration. Requires the RBC setup below.
assimilation-benchmark check case=rbc 'frames=[0,1,2]' method=no_da
```

For a new method, add its [configuration](assimilation_benchmark/conf/method/) and replace `etkf` with its name. For a new physical system, start with `case=<name> method=no_da` or give a prepared sample directory. Without `inputs=`, specifying a case, case settings or frames requests real input preparation in a temporary directory. Otherwise the checker creates the analytic sample.

| Check | What it exercises |
| --- | --- |
| Case | Native state shape and constraints, finite predictions for each member and reading, and background RMSE when scoring is enabled |
| Method | Read-only background, output shape and member count, finite analysis, and repeatability with the same seed |
| Observation count | A second update on the same background using every other reading in the first batch, preserving positions, channels and noise levels |
| Restart | When a plugin implements the two restart hooks, compare the next update or forecast after restoration with the uninterrupted result |
| Forecast | With two or more update times and `task=cycle`, advance the first background to the next update time without assimilation |

Choose a sample with a nonempty first batch. The checker prints the tested shapes, observation counts and any skipped forecast. It exits nonzero on failure. Seed and restart comparisons require exact equality in the current environment. A pass establishes compatibility on that sample. Use a full cycle to assess numerical stability and skill.

### Automated tests and continuous integration

Run `python -m unittest -v` locally to test the framework, including failure cases such as a method overwriting its background or losing state on restart. On each push and pull request, [GitHub Actions](.github/workflows/ci.yml) installs the package, runs the tests and checks all eight bundled method configurations from outside the checkout on the public analytic sample using Python 3.12 on a CPU runner. Inspect the **CPU checks** job in the Actions tab for failures.

The public workflow needs no private datasets, server credentials or Dedalus installation. Run the [RBC comparison](#run-rbc) separately where the archives and solver are available.

### Try the AI interface on CPU

Generate two analytic samples and score a single update (T1). This uses only the repository and the packages installed above. The generator writes a new directory, so choose a fresh path on subsequent runs.

```bash
assimilation-benchmark demo data/demo
assimilation-benchmark run suite=data/demo split=example \
  'method=[no_da,no_da_point,ai_point,ai_ensemble,ai_samples]' output=runs/demo
assimilation-benchmark report runs/demo/full > runs/demo/full.csv
```

Check the `analysis` rows for channel `T`, region `all` and task `T1`. The table gives expected RMSE with the default seeds, rounded to nine decimal places. Use an absolute tolerance of 1e-8.

| Sample | `no_da_point` | `ai_point` | `ai_ensemble` | `ai_samples` |
| --- | ---: | ---: | ---: | ---: |
| `full` | 0.000847050 | 0.001246042 | 0.001325018 | 0.001285395 |

The other sample, `temperature`, measures only T and still scores T, u and w. The [generator](assimilation_benchmark/examples/make_demo.py) constructs periodic fields analytically and uses a prescribed background. These examples test the data path without integrating the equations. They are unsuitable for ranking methods.

[StationUpdate](assimilation_benchmark/examples/learned.py) is one small NumPy model with three configurations. It fits a linear readout on three fixed tanh features of the normalized innovation, using synthetic Laplace background errors and Gaussian sensor noise. Run `python -m assimilation_benchmark.examples.learned` to reproduce the [weights](assimilation_benchmark/examples/weights.json). The sampler adds Gaussian residuals using the fitted residual scale. Its draws exercise the sample interface and have no claim to posterior calibration. The adapter requires grid-aligned observations and averages repeated corrections at a cell in physical units.

## Run RBC

Preparing the RBC case needs three external HDF5 files and a Python interpreter with [Dedalus](https://dedalus-project.readthedocs.io/en/latest/pages/installation.html) and mpi4py. The archives are not distributed in this repository. The solver runs in a separate process, so its Python version can differ from that of the benchmark. The tested solver used Dedalus 3.0.5 on Python 3.10.

The RBC worker sets FFTW transform planning to `estimate` inside the solver process. This avoids choosing different FFT plans from timing measurements on each restart. Historical runs made with `measure` can differ slightly in floating-point arithmetic. Reuse the same solver, dependencies and hardware when checking exact continuation.

```bash
export DEDALUS_PYTHON=/path/to/dedalus-env/bin/python
export RBC_TRUTH=/path/to/truth.h5
export RBC_REFERENCE=/path/to/reference.h5
export RBC_NATIVE=/path/to/native.h5

# All four methods, using the same initial ensemble and observations
assimilation-benchmark run

# Run LETKF with a 12-cell support distance
assimilation-benchmark run method=letkf method.letkf.cutoff=12

# Reproduce the original three-method comparison
assimilation-benchmark run 'method=[no_da,enkf,etkf]'

# A single method, with fewer concurrent solver workers
assimilation-benchmark run method=etkf case.workers=2

# Compare two methods and choose a new output directory
assimilation-benchmark run 'method=[enkf,etkf]' 'frames=[0,30,60,90]' output=runs/comparison
```

The runner uses Hydra's composition API. Defaults live in [conf/config.yaml](assimilation_benchmark/conf/config.yaml) and [conf/case/rbc.yaml](assimilation_benchmark/conf/case/rbc.yaml). A run creates a new directory under `runs/`. An explicit output directory must not already exist.

## Prepare once and compare independent runs

Use the same prepared directory for every method in a comparison. Each preparation gets a distinct input ID, even when the seeds match. Set the four environment variables above for the initial preparation. The optional `dataset` label identifies your source trajectory or data release.

```bash
assimilation-benchmark run action=prepare dataset=rbc_v1 output=inputs/rbc01

# These runs can happen on different days. Only the solver environment is needed for forecasting.
assimilation-benchmark run inputs=inputs/rbc01 method=no_da output=runs/base
assimilation-benchmark run inputs=inputs/rbc01 method=letkf output=runs/local

# Write the per-frame table and a separate summary. No solver runs here.
assimilation-benchmark report runs/base runs/local --output results.csv > summary.csv

# Or select several methods in one process.
assimilation-benchmark run inputs=inputs/rbc01 'method=[no_da,enkf,etkf,letkf]' output=runs/group
```

Preparation reads the HDF5 archives once and integrates the initial ensemble to the first observation. The following files are sufficient to start an independent run.

| Prepared file | Contents |
| --- | --- |
| `experiment.yaml` | Input ID, case settings, state layout, coordinates, observed channels, scoring targets, time unit, observation seed, frames and member count |
| `initial.npy` | Original ensemble in restart variables |
| `clock.npy` | Output times through the final frame, including intermediate targets used by the solver |
| `obs_1.npz`, `obs_2.npz`, … | One batch per update in frame order, with time, values, sigma, positions and channel names |
| `background_30.npy` | Shared first forecast, named for the first observation frame |
| `solver_state.npz` (optional) | Solver history at that first forecast, for cases that implement the restart hooks |

Keep the sibling **`inputs/rbc01.reference.npz`** with the evaluator. The default local workflow reads it to score results. For a participant without the reference, distribute only the prepared directory and use `score=false`. Transfer the resulting run directory back for evaluation. The evaluator can supply relocated inputs and the matching reference.

```bash
assimilation-benchmark run inputs=inputs/rbc01 method=etkf score=false output=runs/submission
assimilation-benchmark report runs/submission --rescore --inputs inputs/rbc01 \
  --reference inputs/rbc01.reference.npz > submission.csv
```

`--rescore` recomputes and replaces the metric tables from saved states without calling the solver. The input ID must match the reference and run. The report accepts **run directories** containing `config.yaml`. Merge only identical input versions, replay sources, tasks and forecast schedules. The summary preserves separate runs, variables, regions, stages and forecast leads. It reports mean per-frame RMSE and the percentage decrease relative to one matching nonzero NoDA control. The summary identifies that run and method. Point methods normally match `no_da_point`, ensemble methods match `no_da`. A match requires the same background access and, for cycling, the same propagation policy and forecast count. Missing, repeated or incompatible controls leave improvement blank. Older runs without policy metadata retain absolute scores.

Treat prepared files as immutable. To change the observation set, time grid, model settings or data, prepare a new directory. With `inputs=`, the RBC runtime still accepts `case.workers`, `case.timeout` and `case.solver_python`. For a quick experiment without `inputs=`, the runner prepares the input files inside its run directory and saves the reference next to it. Use explicit preparation when sharing inputs.

### Resume an interrupted cycle

Enable checkpoints at launch. To continue after the process has stopped, give only the existing run directory. The saved configuration fixes the input ID, method parameters, seeds and schedule.

```bash
assimilation-benchmark run inputs=inputs/rbc01 method=enkf checkpoint=true output=runs/long
# After an interruption
assimilation-benchmark run resume=runs/long
```

Each method keeps one local `checkpoint.pkl` plus an append-only timing log. Each committed update has a saved analysis and matching restart state. Resume skips completed methods and committed updates, and starts the next forecast from the saved analysis. If interruption occurs during a free forecast or scoring, that phase can run again. For an indexed release, resume the interrupted sample directory. Keep the original inputs and model files in place. Use a single writer and load only your own trusted checkpoints. Checkpoints use Python pickle and are private run artifacts.

Checkpointing is off by default. An older run without restart state can still be inspected with `--through`. A T1 replay initializes a fresh algorithm and does not restore its history.

### Compare the same frames

RMSE is the default. Use `--metric crps` to summarize ensemble scores. Each score needs a matching NoDA control on exactly the same frame IDs for a percentage improvement. Missing scores are skipped, duplicate scores for one frame are rejected, and unmatched comparisons retain their absolute scores.

```bash
assimilation-benchmark report runs/base runs/local --metric crps
assimilation-benchmark report runs/base runs/local --through 60 --output through60.csv
```

Use `--through` for an interrupted cycle or an early comparison. It recomputes T2 scores from the first update through the specified **frame ID**, inclusive. For frames `[0, 30, 60, 90]`, this example scores 30 and 60. Every requested background and analysis must exist for every selected method. The evaluator needs the reference. The command leaves run tables and completion status unchanged. Keep the output file separate and label the window when sharing the result. Without this option, incomplete methods are excluded.

### Evaluate a dataset release

An indexed release groups prepared inputs. A single prepared directory still works with `inputs=`. Keep paths in the index relative to the release root.

- `dataset.yaml` gives `name` and `version`. Include the source, license, case version, split rules and scoring protocol with any release.
- `samples.csv` maps each sample to one prepared input and one task. Use the exact `input_id` in that input's `experiment.yaml`. Keep it unchanged when moving the package.
- Each input's `frames` and `clock.npy` define the scheduled observations and scoring times. For `cycle`, `forecast_origin` is an index into `frames` or blank to disable T3. Leave it blank for `replay`. Replay defaults to the first prepared background. Optional [replay columns](#fixed-background-replay-t1) select later frames.

```csv
sample_id,split,trajectory_id,scenario,task,forecast_origin,input_id,inputs,reference
full,example,analytic,full,replay,,station-demo-v1-full,full,full.reference.npz
temperature,example,analytic,temperature,replay,,station-demo-v1-temperature,temperature,temperature.reference.npz
```

The generated demo includes this index. For a new release, use a unique directory-safe sample ID for each row. Assign all variants of one trajectory, including windows with shared history or forecast targets, to one of `example`, `train`, `validation` or `test`. The [index reader](assimilation_benchmark/dataset.py) rejects a trajectory ID or input ID spanning splits, even when selecting one sample. Authors must identify shared sources correctly. The reader cannot infer duplicated physics from renamed files.

```bash
# Evaluate one sample in separate runs, then compare it locally.
assimilation-benchmark run suite=data/demo split=example sample=full method=no_da_point output=runs/control
assimilation-benchmark run suite=data/demo split=example sample=full method=ai_samples output=runs/model
assimilation-benchmark report runs/control/full runs/model/full
```

`split` defaults to `test`. Omit `sample` to run every row in that split. Each sample gets a fresh method instance, the configured seed and its own output directory. The suite records failures in `status.csv`, continues with the remaining samples and exits nonzero if any failed. Use `assimilation-benchmark report` for one sample and [suite_report.py](assimilation_benchmark/suite_report.py) for paired comparisons across samples. Withheld references work with `score=false` and the same per-sample `--rescore` workflow as above.

### Define a release

Keep one physical configuration per release. Use `scenario` for observation variants. The minimal manifest still accepts `name` and `version`. The following example illustrates additional fields for an RBC release. The calibration values illustrate the format only.

```yaml
name: station-study
version: "1"
system: P1-RBC
metrics_version: "1"
grids: {truth: [256, 256], forecast: [64, 64], evaluation: [64, 64]}
scenarios:
  full: "16 fixed stations measuring T, u and w"
  temperature: "The same stations measuring T"
split_policy: "Split by parent simulation before generating windows"
calibration:  # optional, omit if no independent estimates exist
  split: train
  source: "training trajectories, spatial and temporal std of T"
  scales: {T: 0.25}
  tau: 1.5
```

Document the grid geometry, units, forcing, boundary conditions, time integration, observation support and errors, and truth-to-evaluation projection. Give the calibration procedure and time units if used. The runner checks declared scenario IDs and accepts positive finite scales and correlation time from a named `train` or `independent` source. The release author is responsible for their provenance. No statistics are fitted on evaluation data.

- An optional `parent_id` column in `samples.csv` groups trajectories from one simulation. It defaults to `trajectory_id`. A parent, trajectory or frozen input must stay within one split. Use a new `input_id` for changed readings, priors or schedules. A replay and a cycle can share one frozen input.
- Each prepared `experiment.yaml` describes the native state, observation channels, targets and clock. New packages record whether the first background was advanced or supplied, its frame and the diagonal error convention. A case may add public provenance through `input_metadata`.
- For a paired sensor experiment, reuse the exact first background, retained readings, clock and reference. The analytic demo uses separate random draws and serves as a software check.

### Compare complete suites

Run each method independently on the same sample plan. From the quick-start demo, run

```bash
assimilation-benchmark run suite=data/demo split=example method=no_da_point output=runs/demo-control
assimilation-benchmark run suite=data/demo split=example method=ai_samples output=runs/demo-model
assimilation-benchmark suite-report runs/demo-control runs/demo-model --output runs/comparison
assimilation-benchmark suite-report runs/demo --metric crps --output runs/probabilistic
```

Each suite snapshots `dataset.yaml` and writes `plan.csv` before execution. Use a new report directory. Older suites without a plan can still use `assimilation-benchmark report` per sample. Both commands accept `--metric rmse` (default), `nrmse`, `relative_error`, `crps` or `spread`.

| Report file | What to check |
| --- | --- |
| `jobs.csv` | One row per planned method and sample, with run, seed, failure context, update and forecast seconds and total members advanced across solver calls. Shared preparation and scoring are excluded. |
| `coverage.csv` | Planned and fully scored parents per method, scenario and schedule. A parent needs every planned window and repeat. Unscored, incomplete and failed jobs remain visible. |
| `trajectories.csv` | Each paired parent, its score, matched control and signed difference (method minus control) |
| `summary.csv` | Equal-parent means, paired count, wins and relative improvements for each task, stage, variable, region, policy and lead. `difference_se` is the standard error of paired differences when at least two parents contribute. |

The report matches frame IDs, times and origins within a sample. It averages frames first, then repeated runs and windows within a parent. Use distinct method names for different configurations. Methods with scores under the same conditions share a common set of complete parents. Inspect coverage even when a method has no usable scores. The report writes the two accounting tables and exits nonzero if no scores can be compared.

`improvement_pct` is 100 × (1 − mean error / mean matched NoDA error). `update_pct` uses each method's own background RMSE instead and measures the analysis step only. The summary uses ratios of means. Lower spread alone does not imply a better ensemble, so spread has no skill score. A zero denominator or missing control leaves the ratio blank. T3 leads are separate. There is no cross-system total.

### Fixed-background replay (T1)

```bash
# First frame, directly from prepared inputs
assimilation-benchmark run task=replay inputs=inputs/rbc01 method=etkf output=runs/first

# Later frame, using the NoDA background saved above
assimilation-benchmark run task=replay inputs=inputs/rbc01 frame=60 \
  background_run=runs/base/no_da 'method=[etkf,letkf]' output=runs/replay60
```

Replay reads a single shared background and applies one fresh update per method. It needs neither the original archives nor Dedalus. A later frame requires the **method directory** of a cycling run on the same input. Methods are initialized with `analysis_seed`. Prior method history, including earlier random draws, is not restored.

For a suite, add optional `frame` and `background_run` columns to `samples.csv`. Use a scheduled **frame ID** such as 60. The path is relative to the dataset root and points to the method directory containing `background_60.npy`. Keep the parent run's `config.yaml` alongside it. Leave both columns blank for cycle rows and default first-frame replays.

```csv
sample_id,split,trajectory_id,scenario,task,forecast_origin,input_id,inputs,reference,frame,background_run
full_replay,test,rbc01,full,replay,,rbc01-v1,full,full.reference.npz,,
full60,test,rbc01,full,replay,,rbc01-v1,full,full.reference.npz,60,cycles/full/no_da
temp90,test,rbc01,temp,replay,,rbc01-temp-v1,temp,temp.reference.npz,90,cycles/temp/no_da
```

Replace the example IDs with the prepared input IDs. Run the split with `assimilation-benchmark run suite=data/my_release split=test method=etkf`. Suite reports check that each replay sample uses the same frame and cycling background across runs.

For a single replay row with both columns unset, you can supply the schedule on the command line instead. Here the path is relative to the working directory.

```bash
assimilation-benchmark run suite=data/my_release sample=full_replay frame=60 \
  background_run=runs/base/no_da method=etkf output=runs/selected60
```

### Temperature-only observations

```bash
assimilation-benchmark run action=prepare 'case.channels=[T]' output=inputs/temperature
assimilation-benchmark run inputs=inputs/temperature output=runs/temperature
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

`method.letkf.cutoff` is the distance in grid cells where the Gaspari–Cohn weight reaches zero. The [default](assimilation_benchmark/conf/method/letkf.yaml) is 8 cells, half the station spacing. DAPPER uses `loc_rad = cutoff / 3.64` for this kernel and drops weights at or below 0.001. This setting was explored on the short RBC example. Choose it on separate validation data for a formal evaluation.

The RBC adapter projects the velocity increments onto divergence-free Fourier modes, recovers the streamfunction increment and removes mean and Nyquist modes from both restart increments. This projection can affect cells beyond the direct observation support.

### Cycling (T2) and free forecasts (T3)

- **Shared first forecast.** Each ensemble method receives an identical copy of the frame-30 background. Single-state methods start from its mean.
- **Cycling.** The solver propagates each method's own analysis to the next observation. The default updates are at frames 30, 60 and 90.
- **Free forecast.** `forecast_origin=1` selects the analysis at `frames[1]`. The first free lead reuses the next background before its update. The branch continues to frame 90 without assimilating later observations. Set `forecast_origin=null` to disable this branch.

### Outputs and scoring

| Path within a run | Contents |
| --- | --- |
| `config.yaml` | Run and input IDs, sample metadata, resolved paths, method policies, parameters and seeds |
| `<method>/{background,analysis,free}_<frame>.npy` | Restart states [member, channel, x, z] for the requested task |
| `<method>/metrics.csv`, `<method>/timing.json` | Per-method scores and update / solver timings with member counts |
| `metrics.csv`, `timing.json` | Combined records for this invocation |
| `<method>/failure.json` | Stage, frame when available, and error if a method failed |

If a method raises an exception, the runner records `failure.json` and continues with the remaining methods on the same sample. The command exits nonzero after all scheduled work if any method failed. Shared input errors still stop the affected sample. Ctrl+C interrupts immediately. Reports exclude failed and incomplete methods. Use `--rescore` for results produced with `score=false`.

RMSE measures ensemble-mean error against the projected reference. Spread is the spatial RMS of sample standard deviations. RBC scores the empirical distribution with DAPPER CRPS. The `crps_estimator` column distinguishes `empirical` from the finite-ensemble corrected `fair` estimator. Relative CRPS gains require the same estimator and number of scored members. Stages with a single member leave spread and CRPS empty, including forecasts of a sample mean. Empty groups have a count of zero and blank scores.

| Region | Support for each channel |
| --- | --- |
| `all` | Entire grid |
| `stations`, `off_station` | Cells with any reading and their complement. Older tables called the complement `unobserved`. |
| `direct`, `not_direct` | Cells with a reading of the specific channel and their complement |

For 16 temperature-only stations on a 64² grid, T has 16 direct cells and 4,080 remaining cells. Each velocity has zero direct cells and 4,096 remaining cells. These overlapping regions are scored separately. Free-forecast regions describe the target-time observation layout for evaluation only. Free forecasts use zero new readings.

### Reuse the field metrics

The case converts each member to physical fields on the evaluation grid and defines region masks. [field_scores](assimilation_benchmark/metrics.py) handles any spatial rank. Supply cell areas or volumes on nonuniform grids. Weights must be finite, nonnegative and broadcastable to a single reference field. Zero weight excludes a cell, including from the valid count. Uniform weights are the default.

```python
from metrics import field_scores

# Inside case.score, for one target variable with members shaped [N, *space]
regions = {"all": True, "direct": measured, "not_direct": ~measured}
yield from field_scores("height", members, reference, regions, weights=cell_area)
```

| Per-frame field | Meaning |
| --- | --- |
| `rmse` | Square root of weighted mean squared error of the ensemble mean |
| `relative_error` | RMSE divided by the weighted RMS of the reference on the same cells. Blank at or below `norm_floor` (default zero). Select the background stage for relative background error. |
| `nrmse` | RMSE divided by the release's fixed channel scale. Blank without calibration. |
| `update_pct` | Percent decrease in analysis RMSE from that frame's background. Blank outside analysis. |
| `n_sites`, `n_obs` | Unique positions and number of scalar readings made available at this step. Both are zero on the free branch. |
| `dt`, `since_last_obs` | Scheduled interval and elapsed time since the previous nonempty batch in this run. T3 uses the last observation at or before its origin. |
| `dt_over_tau`, `lead_over_tau` | Interval and lead in correlation-time units when `calibration.tau` is supplied |

## Add a method

Implement the two hooks in [contracts.py](assimilation_benchmark/contracts.py). A plugin receives the current background, observations and forward observation operator. The case owns the solver. The evaluator owns the reference.

| Value | Meaning |
| --- | --- |
| `initialize(spec, seed)` | Load weights and reset private random state and memory once per sample. Optional `self.provenance` is a YAML-compatible record for training source, preprocessing, checkpoint ID and device. |
| `spec` | Native `state`, axis order, shape, diagnostic `channels`, scoring `targets`, time unit and optional coordinates, boundaries, units, physical parameters and `local_grid` conversions |
| `background` | Read-only floating array `[N, C, *space]` in native units. N counts members of one trajectory. |
| `obs.time`, `obs.dt` | Physical time and elapsed time since the previous scheduled opportunity, including gaps |
| `obs.values`, `obs.sigma`, `obs.positions`, `obs.channels` | M aligned readings, independent error standard deviations, coordinates `[M, D]` and channel names. M can change. Preserve repeated readings and distinguish missing data from measured zeros. |
| `observe(X)` | Predicted noiseless observations `[len(X), M]` for candidate states in the current batch order |
| `update(...)` result | Complete finite floating restart array `[K, C, *space]`. Undo normalization and convert increments to native units before returning. The case validates physical constraints. |

The runner reads three optional attributes after initialization. `point=True` supplies the forecast mean with its member axis intact. Otherwise the method sees the ensemble. `samples` sets K, defaulting to the visible count. `propagation` defaults to `mean` for point inputs and `members` for ensemble inputs.

| Config | Visible background | Analysis | Next forecast |
| --- | --- | --- | --- |
| [ai_point](assimilation_benchmark/conf/method/ai_point.yaml) | Mean | One state | One state |
| [ai_ensemble](assimilation_benchmark/conf/method/ai_ensemble.yaml) | N members | N updated members | All N |
| [ai_samples](assimilation_benchmark/conf/method/ai_samples.yaml) | Mean | K draws | Their mean by default |

```bash
# Compare the three forms against matched controls on a prepared RBC trajectory.
assimilation-benchmark run inputs=inputs/rbc01 'method=[no_da,no_da_point,ai_point,ai_ensemble,ai_samples]'

# Generate eight draws per update, propagate all eight and expose their mean next time.
assimilation-benchmark run inputs=inputs/rbc01 method=ai_samples \
  method.ai_samples.samples=8 method.ai_samples.propagation=members

# Condition on the entire ensemble, then generate and propagate four members.
assimilation-benchmark run inputs=inputs/rbc01 method=ai_samples \
  method.ai_samples.point=false method.ai_samples.propagation=members
```

The solver advances the chosen states before the next reduction. T3 keeps all propagated members. A cycle requiring an ensemble cannot reconstruct it from a single propagated mean. Empty batches skip the plugin and preserve the propagated states. No samples are fabricated to meet K. Prediction-only gaps therefore have no update callback.

For a custom plugin, create `my_method.py` and use the following minimal identity update to test wiring.

```python
class MyUpdate:
    point = True

    def initialize(self, spec, seed):
        self.spec = spec

    def update(self, background, obs, observe):
        innovation = obs.values[None, :] - observe(background)
        # Replace this identity update with the model's native-state correction.
        return background
```

In the same working directory, create `conf/method/mine.yaml`. The next commands use this external configuration alongside the installed defaults.

```yaml
mine:
  _target_: my_method.MyUpdate
```

From the directory containing `my_method.py` and the generated `data/demo`, run

```bash
python -m assimilation_benchmark check "hydra.searchpath=[file://$PWD/conf]" method=mine
python -m assimilation_benchmark run "hydra.searchpath=[file://$PWD/conf]" \
  suite=data/demo split=example 'method=[no_da_point,mine]' output=runs/mine
```

For a bundled method, put its YAML under `assimilation_benchmark/conf/method/` and use its full Python import path. Keep checkpoint paths, devices, precision and sampling parameters in the method configuration. Tensor conversion, feature construction and model training belong in the adapter or external training code. For RBC, `spec.local_grid.to_native_increment` converts increments in T, u and w to corrections in ψ and θ.

### Stateful plugins

Each method gets a fresh case. A free forecast gets its own solver, initialized from the first shared forecast lead. Keep history inside the plugin instance. Cases and methods that carry history beyond the native state implement the two optional [restart hooks](assimilation_benchmark/contracts.py). Save only the evolving state, such as solver clocks, recurrent memory and private random generators. Load model weights in the constructor or `initialize`.

```python
def state_dict(self):
    return {"rng": self.rng.bit_generator.state}

def load_state_dict(self, state):
    self.rng.bit_generator.state = state["rng"]
```

After the shared first forecast, each method's case receives an independent copy of the solver state. Prepared inputs store this snapshot in `solver_state.npz` without pickle. Use string keys with JSON values or top-level NumPy arrays without object dtype. Include only public solver history, never reference fields or future observations. Regenerate older prepared inputs if the solver needs history that was never saved. Stateless cases require no changes.

On resume, the most recent committed checkpoint takes precedence over the initial snapshot. Checkpoints also record the Python and NumPy global RNG states. Plugins manage their own library and device generators. Exact continuation requires a deterministic execution environment and all relevant state. Use independent random generators for stochastic solvers so analysis draws cannot change free forecasts.

## Add a physical system

For a bundled case, create a package in `assimilation_benchmark/cases/<name>/`, implement the case interface in [contracts.py](assimilation_benchmark/contracts.py), then point `assimilation_benchmark/conf/case/<name>.yaml` at the exported class with `_target_`. Select it with `assimilation-benchmark run case=<name>`.

| Hook | Contract |
| --- | --- |
| `forecast(states, times)` | Advance from the first clock entry to the last, including any intermediate integration targets. Return finite native states with the same shape and member order. |
| `validate(states)` | Enforce the physical constraints that the common shape and finiteness checks cannot express. |
| `observe(states, obs)` | Return noiseless values in the exact channel and position order of the current batch. |
| `score(states, reference, obs)` | Yield one row per channel and region. Identify the region, count, and ensemble-mean RMSE. Include spread or CRPS when applicable. Declare `crps_estimator` on the case if reporting CRPS. |
| `load(frames, seed)` | Only for a source case that generates inputs. Return the initial ensemble, clock, observation batches and matching reference fields. |

When the source already supplies the first background, call [save_sequence](assimilation_benchmark/inputs.py) directly. Create the input directory and place any public solver files there first. No case YAML is required for these prepared inputs.

```python
from assimilation_benchmark.inputs import save_sequence

save_sequence(
    folder, {"_target_": "my_system.Model"}, first_background, batches, references,
    dt=3.0, dataset="example-v1", obs_seed=42,
    files={"solver": "solver.nc"},  # omit for a self-contained solver
)
```

The first update uses the supplied background without an extra integration. For a stateful external solver, also pass `solver_state=solver.state_dict()` from the instant that background was produced. The writer builds a clock from observation times, using `dt` only for the first interval. Later intervals may vary. Packaged file paths are relative to the inputs and resolved again after relocation. The reference archive remains outside the public folder.

For example, [cases/rbc/case.py](assimilation_benchmark/cases/rbc/case.py) owns data loading, the observation operator, state validation and scoring. It runs [solver.py](assimilation_benchmark/cases/rbc/solver.py) in the Dedalus environment. The [case tests](tests/test_rbc.py) live in `tests/`. [test_benchmark.py](tests/test_benchmark.py) uses a scalar example to exercise the shared runner independently of RBC.

The input writer omits the values of case attributes named in `source_keys` and `runtime_keys` from the public case settings. The case must accept `None` for omitted source paths when using prepared inputs. Runtime keys take their local values from the case configuration. Each observation frame must have a matching reference field of consistent shape. Only load trusted Hydra configurations and run directories.

To support LETKF, supply a `LocalGrid` in the case's `Spec`. It maps native states to co-located fields, converts field increments back to native increments and computes distances from flattened grid points to observation positions. Other methods can omit it. For a case without a local grid, select methods explicitly, e.g. `'method=[no_da,enkf,etkf]'`.

This version supports sequential updates in native state space with diagonal observation errors. The plugin API passes the current batch and a forward observation function. It assumes trusted local code and does not sandbox third-party submissions. Windowed smoothers, training pipelines and parameter estimation require additional interfaces.

## Dependencies and license

The ensemble updates and empirical CRPS use [DAPPER 1.9.0](https://github.com/nansencenter/DAPPER). [Dedalus](https://dedalus-project.org/) integrates the RBC equations, and [Hydra](https://hydra.cc/) composes configurations.

The project code is released under the [MIT License](LICENSE).
