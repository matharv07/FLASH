"""Execute RunSpecs with the repo's MuJoCo sim2sim driver, in parallel, resumably.

Each run gets ``<out>/runs/<rid>/`` with:
  spec.json    the RunSpec + the exact command line (copy-paste to reproduce it)
  log.txt      sim2sim stdout/stderr
  trace.csv    per-policy-step ground-truth kinematics
  metrics.json sim2sim analytics (torques, jitter, CoT, falls, self-collision, ...)
  record.json  the flat metric record extracted by metrics.py (written last = "done")
  video.mp4    when the spec asks for one
A run whose record.json exists with the same spec key is skipped on re-run (resume).

Execution engine (two modes, selected by $BENCH_EXEC, default "fork"):

  fork        A single-threaded supervisor imports torch / mujoco / the sim2sim driver ONCE
              and keeps up to ``workers`` child processes alive. A non-video rollout runs
              *in-process* in its fork child (the ~4 s interpreter + torch import is inherited
              through copy-on-write, not repaid per run); a video rollout execs a fresh
              interpreter in its child so MuJoCo's GL context is never created across a fork.
              Each rollout still gets its own process, so timeouts, crashes and resource
              cleanup are isolated exactly as with subprocesses.

  subprocess  The original engine: one ``python sim2sim_...py`` subprocess per rollout, run
              through a thread pool. Pays the full interpreter + import startup every rollout.
              Kept as a fallback (``BENCH_EXEC=subprocess``) and used automatically where
              ``os.fork`` is unavailable.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import metrics
import scenes
from spec import REPO, SCRIPTS


def command(spec, sub, run_dir: Path, python: str) -> list[str]:
    cmd = [python, "-u", str(SCRIPTS / "sim2sim_mujoco_dhav1w.py"),
           "--model", str(scenes.ensure(spec.scene)),
           "--policy", str(sub.policy), "--deploy-cfg", str(sub.deploy),
           "--cmd-vel", *[f"{c:g}" for c in spec.cmd],
           "--duration", f"{spec.duration:g}",
           "--trace-out", str(run_dir / "trace.csv"),
           "--analyze", "--analyze-dir", str(run_dir), "--analyze-settle", f"{spec.settle:g}",
           "--no-analyze-rewards", "--no-csv", "--plot-format", "none"]
    if spec.autopilot:
        cmd += ["--autopilot"]
    if spec.pose is not None:
        cmd += ["--cmd-pose", *[f"{p:g}" for p in spec.pose]]
    if spec.seed is not None:
        cmd += ["--seed", str(spec.seed)]
    cmd += list(spec.extra)
    if spec.video:
        cmd += ["--video-out", str(run_dir / "video.mp4"), "--video-width", "960", "--video-height", "540"]
    return cmd


def _apply_env() -> None:
    """Pin single-threaded BLAS / headless rendering in THIS process so every fork child (and
    every exec'd subprocess) inherits it. Set before numpy / torch / mujoco do any work, so the
    thread-count hints are honoured and ``workers`` rollouts do not oversubscribe the cores."""
    os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
                      PYTHONUNBUFFERED="1", MPLBACKEND="Agg", MUJOCO_EGL_DEVICE_ID=os.environ.get("BENCH_EGL_DEVICE", "1"))
    os.environ.pop("PYTORCH_JIT", None)   # PYTORCH_JIT=0 makes torch.jit.load fail on TorchScript policies


def _env() -> dict:
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONUNBUFFERED="1", MUJOCO_EGL_DEVICE_ID=os.environ.get("BENCH_EGL_DEVICE", "1"))
    env.pop("PYTORCH_JIT", None)
    return env


def _timeout_s(spec) -> float:
    return 30.0 * spec.duration + 600.0


def _prepare(spec, sub, out: Path, python: str, force: bool) -> tuple[Path, str, dict | None, list[str]]:
    """Resolve one run: return (run_dir, spec_key, cached_record_or_None, command). On a cache miss
    the dir is cleaned and spec.json written, ready to execute."""
    d = out / "runs" / spec.rid
    key = spec.key()
    cmd = command(spec, sub, d, python)
    rec_p = d / "record.json"
    if rec_p.exists() and not force:
        try:
            rec = json.loads(rec_p.read_text())
        except (OSError, ValueError):
            rec = {}
        if rec.get("spec_key") == key and (not spec.video or (d / "video.mp4").exists()):
            rec["_cached"] = True
            return d, key, rec, cmd
    d.mkdir(parents=True, exist_ok=True)
    for f in ("trace.csv", "metrics.json", "record.json", "video.mp4", "summary.md"):
        (d / f).unlink(missing_ok=True)
    (d / "spec.json").write_text(json.dumps(
        {"spec": asdict(spec), "spec_key": key, "submission": str(sub.dir),
         "command": " ".join(shlex.quote(c) for c in cmd)}, indent=2))
    return d, key, None, cmd


def _finish(spec, d: Path, key: str, rc: int, wall_s: float) -> dict:
    rec = metrics.extract(spec, d, rc=rc, wall_s=wall_s)
    rec["spec_key"] = key
    (d / "record.json").write_text(json.dumps(rec, indent=2))
    return rec


# --------------------------------------------------------------------------- subprocess engine


def run_one(spec, sub, out: Path, python: str = sys.executable, force: bool = False) -> dict:
    d, key, cached, cmd = _prepare(spec, sub, out, python, force)
    if cached is not None:
        return cached
    t0 = time.time()
    try:
        with open(d / "log.txt", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=_env(),
                                timeout=_timeout_s(spec)).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    return _finish(spec, d, key, rc, time.time() - t0)


def _run_subprocess(pending, out: Path, python: str, workers: int, on_done) -> None:
    order = sorted(pending, key=lambda it: -it[0].duration * (1.6 if it[0].video else 1.0))
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {}
        for spec, d, key, cmd in order:
            futs[ex.submit(_subprocess_task, spec, d, key, cmd, python)] = spec
        for f in as_completed(futs):
            spec = futs[f]
            try:
                on_done(spec, f.result())
            except Exception as e:  # noqa: BLE001
                on_done(spec, {"rid": spec.rid, "stage": spec.stage, "status": "error", "error": repr(e)})


def _subprocess_task(spec, d: Path, key: str, cmd, python: str) -> dict:
    t0 = time.time()
    try:
        with open(d / "log.txt", "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=_env(),
                                timeout=_timeout_s(spec)).returncode
    except subprocess.TimeoutExpired:
        rc = -9
    return _finish(spec, d, key, rc, time.time() - t0)


# --------------------------------------------------------------------------- fork engine


def _child(spec, d: Path, cmd) -> None:
    """In a fork child: run one rollout, then exit. Never returns."""
    try:
        try:
            os.nice(10)                                 # yield to interactive use on a shared machine
        except OSError:
            pass
        log_fd = os.open(str(d / "log.txt"), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        os.close(log_fd)
        os.chdir(REPO)
        if spec.video:
            # a fresh interpreter: MuJoCo's GL context must not be created across a fork
            os.execv(cmd[0], cmd)                       # replaces the process image; no return
        import sim2sim_mujoco_dhav1w as driver          # already imported in the parent -> instant
        args = driver._build_parser().parse_args(cmd[3:])
        driver._rollout(**vars(driver.build_context(args)))
        os._exit(0)
    except SystemExit as e:
        os._exit(e.code if isinstance(e.code, int) else 1)
    except BaseException:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        os._exit(1)


def _run_fork(pending, out: Path, workers: int, on_done) -> None:
    _apply_env()
    sys.path.insert(0, str(SCRIPTS))
    import importlib

    import torch  # noqa: F401
    torch.set_num_threads(1)
    importlib.import_module("sim2sim_mujoco_dhav1w")     # pay the import ONCE, in the parent

    order = sorted(pending, key=lambda it: -it[0].duration * (1.6 if it[0].video else 1.0))
    inflight: dict[int, tuple] = {}     # pid -> (spec, d, key, start_t, timeout)
    i = 0

    def reap(pid: int, status: int) -> None:
        spec, d, key, start, _ = inflight.pop(pid)
        if os.WIFSIGNALED(status):
            rc = -os.WTERMSIG(status)
        else:
            rc = os.WEXITSTATUS(status)
        try:
            on_done(spec, _finish(spec, d, key, rc, time.time() - start))
        except Exception as e:  # noqa: BLE001
            on_done(spec, {"rid": spec.rid, "stage": spec.stage, "status": "error", "error": repr(e)})

    while i < len(order) or inflight:
        while len(inflight) < max(1, workers) and i < len(order):
            spec, d, key, cmd = order[i]
            i += 1
            pid = os.fork()
            if pid == 0:
                _child(spec, d, cmd)                      # never returns
            inflight[pid] = (spec, d, key, time.time(), _timeout_s(spec))
        # reap only OUR children (a concurrent readme-check subprocess is also a child of this
        # process and must be left for its own waiter), without blocking
        reaped = False
        for pid in list(inflight):
            try:
                done_pid, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                inflight.pop(pid, None)
                continue
            if done_pid == pid:
                reap(pid, status)
                reaped = True
        # enforce per-run timeouts
        now = time.time()
        for pid, (_, _, _, start, tmo) in list(inflight.items()):
            if now - start > tmo:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        if not reaped and inflight:
            time.sleep(0.05)


# --------------------------------------------------------------------------- entry point


def _ensure_scenes(keys: list[str], workers: int) -> None:
    """Build every scene up front. Scene generation is CPU-bound pure-Python work (heightfields,
    world surfaces: ~0.7 s each), so it is built across processes — threads do not help (GIL) and
    a serial pass idles every core for ~0.7 s per world. Each key is unique, so no two tasks write
    the same file, and the writes are atomic (tmp + replace)."""
    if len(keys) <= 2 or os.environ.get("BENCH_EXEC") == "subprocess":
        for k in keys:
            scenes.ensure(k)
        return
    nw = max(1, min(len(keys), workers, 12))
    try:
        with ProcessPoolExecutor(max_workers=nw) as ex:
            list(ex.map(scenes.ensure, keys))
    except Exception:  # noqa: BLE001 — any pool failure: fall back to a serial build
        for k in keys:
            scenes.ensure(k)
    scenes.mark_ensured(keys)   # files now on disk: make command()'s per-spec ensure() instant


def run_all(specs, sub, out: Path, workers: int, python: str = sys.executable, force: bool = False,
            label: str = "") -> list[dict]:
    _ensure_scenes(sorted({s.scene for s in specs}), workers)
    n, t0 = len(specs), time.time()
    recs: list[dict] = []
    done = 0

    def on_done(spec, r: dict) -> None:
        nonlocal done
        done += 1
        recs.append(r)
        st = r.get("status")
        msg = ("cached" if r.get("_cached") else
               f"{st}" + (" FELL@%.1fs" % r["fell_at_s"] if r.get("fell") and r.get("fell_at_s") else
                          " FELL" if r.get("fell") else "")
               + (" stalled" if r.get("stalled") else ""))
        print(f"[{label}{done:4d}/{n}] {spec.stage:<11s} {spec.rid:<40s} {msg:<22s} "
              f"({time.time() - t0:6.0f} s elapsed)", flush=True)

    # resolve cache; only the misses need to run
    prepared = [(s, *_prepare(s, sub, out, python, force)) for s in specs]
    pending = []
    for s, d, key, cached, cmd in prepared:
        if cached is not None:
            on_done(s, cached)
        else:
            pending.append((s, d, key, cmd))

    if pending:
        use_fork = os.environ.get("BENCH_EXEC", "fork") != "subprocess" and hasattr(os, "fork")
        if use_fork:
            _run_fork(pending, out, workers, on_done)
        else:
            _run_subprocess(pending, out, python, workers, on_done)
    return recs
