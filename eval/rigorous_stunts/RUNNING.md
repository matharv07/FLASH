# Running RegrousBenchmark

Run commands from the repository root. This evaluates an existing model; it does not train or change its weights.

## 1. Prepare the environment and model

Use the Python environment already used for the repository's MuJoCo evaluations.
The repository requires Python 3.11+; the pipeline was exercised locally with Python 3.12.
Set `XT_PYTHON` to your environment's Python executable if necessary:

```bash
PY="${XT_PYTHON:-python}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
"$PY" -c "import torch, mujoco, numpy, PIL, imageio, imageio_ffmpeg, yaml; print('Evaluation dependencies available')"
```

If dependencies are missing, follow the main repository's environment instructions.
Do not upgrade a working CUDA/PyTorch environment merely to run these CPU evaluations.
Headless Linux uses EGL by default; configure working MuJoCo rendering on the server.
Windows uses GLFW. FFmpeg is supplied through imageio-ffmpeg.

Supply a deployment folder containing `final.pt` and `deploy.yaml`, or a checkpoint
supported by the existing benchmark loader with its deployment descriptor available.
Model checkpoints are **not included** in this code commit. Copy your model to the
chosen submission path before running.

## 2. Run the full evaluation

For the existing V9 model (if present locally):

```bash
"$PY" -u RegrousBenchmark/run_benchmark.py \
  --submission saved_checkpoints/v9_flip_guard/final.pt \
  --name V9_full \
  --out reports/RegrousBenchmark/V9_evaluation \
  --workers 2
```

For another model, replace `--submission`, `--name`, and `--out`.
Use a new output directory for each changed model or source revision.
Two workers are recommended initially; rendering and many dynamic stones can be expensive.
CUDA is hidden only from evaluation subprocesses. Other running processes are not stopped.
The complete registry currently expands to **48 jobs / 160 native cases**.
Removed worlds and superseded trench versions are excluded.

PowerShell equivalent:

```powershell
$PY = if ($env:XT_PYTHON) { $env:XT_PYTHON } else { 'python' }
$env:PYTHONPATH = (Get-Location).Path
& $PY -u RegrousBenchmark/run_benchmark.py `
  --submission saved_checkpoints/v9_flip_guard/final.pt `
  --name V9_full `
  --out reports/RegrousBenchmark/V9_evaluation `
  --workers 2
```

## 3. Review results

Open `reports/RegrousBenchmark/V9_evaluation/report.html` directly in a browser.
The light report contains readable test names, parameter labels, test descriptions,
videos, concise findings, and result boxes. Expand **Evidence and run details** for
native measurements, failure locations, trajectories, commands and logs.
The report ignores VS Code Live Server reload messages to avoid restarting videos
when evaluation artifacts change. Refresh manually to see newly completed jobs.
Only cases selected by the run manifest appear.

The output folder contains:

| Path | Contents |
|---|---|
| `report.html`, `report.md` | Human-readable review |
| `summary.json`, `runs.csv` | Machine-readable outcomes |
| `manifest.json` | Suite selection and policy/source hashes |
| `submission/` | Exact policy and deployment descriptor |
| `sources/`, `assets/` | Source snapshot and material inputs |
| `runs/<job>/` | Native case outputs, commands, logs and videos |
| Case `evidence.json` | Observed failure time, pose and contacts |
| Case `failure_analysis.json` | Recorded status and evidence limitations |
| Case `world.mjb` | Compiled simulation world |

Native success labels retain their original meaning. **Survival does not necessarily
mean successful braking or turning.** Core, constrained and showcase results are
separate. A failure location can be the first sampled native detection or, when
unavailable, an explicitly labelled end-of-run position. Observed contacts do not
prove the initiating mechanical cause. This is simulation evidence, not hardware certification.

## 4. Resume, rebuild or select tests

Resume with exactly the same model, sources, suite and output directory:

```bash
"$PY" RegrousBenchmark/run_benchmark.py \
  --submission saved_checkpoints/v9_flip_guard/final.pt \
  --name V9_full --out reports/RegrousBenchmark/V9_evaluation \
  --workers 2 --resume
```

Completed jobs are reused; unfinished or errored jobs run again. Hash mismatches
are rejected rather than combining stale and new results. For changed code or models,
start a new output directory. To regenerate reports without simulation, add
`--report-only --resume` to the same command.

List available job IDs:

```bash
"$PY" RegrousBenchmark/run_benchmark.py --list
```

Run only the latest railway cases:

```bash
"$PY" RegrousBenchmark/run_benchmark.py \
  --submission saved_checkpoints/v9_flip_guard/final.pt \
  --name V9_railway --out reports/RegrousBenchmark/V9_railway \
  --only railway_smooth_dip_3p25 railway_smooth_dip_6p5 \
  --workers 2
```

`--job-timeout` is the maximum wall time per job, in seconds (default 21600).
Native per-case time limits also remain in force. An execution error causes a
nonzero pipeline exit code; ordinary scenario failures remain valid evaluation results.

## 5. Verify the code

```bash
"$PY" -m unittest discover -s tests -p 'test_regrous_*.py' -v
```

The suite and report generator live in `suite.py`, `run_benchmark.py`,
`evidence.py`, `reporting.py`, and `presentation.py`. Generated reports, videos,
logs, model checkpoints and procedural scene outputs should remain uncommitted.
Required source texture inputs are included under `assets/natural_materials/`.
