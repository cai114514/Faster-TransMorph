#!/usr/bin/env python3
"""TransMorph IXI 3D brain MRI registration bench on 1x A800-80GB: one command per question.

  python bench/bench.py check   --tree <dir> --out <dir> [--config <file>] [--quick | --skip-timing | --n1]
  python bench/bench.py time    --tree <dir> --out <dir> [--config <file>]
  python bench/bench.py profile --tree <dir> --out <dir> [--config <file>] [--nsys] [--iters N]
  python bench/bench.py baseline --out <dir> [--freeze]
"""

import argparse
import ast
import contextlib
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

BENCH = Path(__file__).resolve().parent
ROOT = BENCH.parent


def _expand(value):
    if isinstance(value, str) and "$" in value:
        out = os.path.expandvars(value)
        if "$" in out:
            raise SystemExit(f"{value}: set ASSETS before running bench.py")
        return out
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


CFG = _expand(json.loads((BENCH / "bench.json").read_text()))
LOCK = Path(CFG["gpu_lock"])
PY = Path(CFG["python"])
TIERS = ["N0", "N1", "N2", "N3", "N4", "N5"]
SCRATCH = Path(CFG.get("scratch", "/tmp"))
TIMEOUT = CFG["timeouts_s"]
RESERVED = set(CFG["reserved_env"])
SIGNATURES = [(re.compile(x["regex"]), x["reason"]) for x in CFG.get("invalid_run_signatures", [])]
COST = {"gpu_seconds": 0.0, "gpu_runs": 0}
TREE_SKIP = {".git", "__pycache__", ".pytest_cache", "outputs", "runs", "figures"}


def path(key: str) -> Path:
    p = Path(_expand(key))
    return p if p.is_absolute() else (ROOT / p).resolve()


def log(msg: str) -> None:
    print(f"[bench {datetime.now():%H:%M:%S}] {msg}", flush=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def evaluator_sha256() -> str:
    h = hashlib.sha256()
    for top in ("bench", "numerics"):
        d = ROOT / top
        if not d.exists():
            continue
        for f in sorted(d.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts and not f.name.endswith(".pyc"):
                h.update(str(f.relative_to(ROOT)).encode())
                h.update(f.read_bytes())
    return h.hexdigest()


def tree_digest(tree: Path) -> str:
    """Standard RBA path\\0sha\\n tree digest (natively recognized by scripts/verify_case.py)."""
    h = hashlib.sha256()
    for f in sorted(tree.rglob("*")):
        if not f.is_file():
            continue
        if any(part in TREE_SKIP for part in f.relative_to(tree).parts):
            continue
        if f.name.endswith(".pyc"):
            continue
        h.update(f"{f.relative_to(tree).as_posix()}\0{sha256_file(f)}\n".encode())
    return h.hexdigest()


def materialize(src: Path, dst: Path) -> Path:
    def _ignore(directory, names):
        return [n for n in names if n in TREE_SKIP or n.endswith(".pyc")]
    shutil.copytree(src, dst, ignore=_ignore, symlinks=True)
    return dst


@contextlib.contextmanager
def scratch_dir(prefix: str):
    SCRATCH.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=str(SCRATCH)) as d:
        yield Path(d)


@contextlib.contextmanager
def gpu_lock():
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a+") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def wait_gpu_idle(max_wait_s: int = 300) -> bool:
    deadline = time.time() + max_wait_s
    while True:
        try:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES")
            cmd = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]
            if vis and len(vis.split(",")) == 1 and vis.isdigit():
                cmd = ["nvidia-smi", "-i", vis, "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            if not out:
                return True
        except Exception:
            return True
        if time.time() >= deadline:
            return False
        time.sleep(3)


def check_scratch_space() -> None:
    st = shutil.disk_usage(SCRATCH)
    free_gib = st.free / (1024**3)
    need = CFG.get("min_scratch_free_gib", 10)
    if free_gib < need:
        raise SystemExit(f"scratch {SCRATCH} has only {free_gib:.1f} GiB free (< {need} GiB)")


def candidate_environment(config_path) -> dict:
    if not config_path:
        return {}
    p = Path(config_path)
    if not p.is_file():
        raise SystemExit(f"config file not found: {config_path}")
    data = json.loads(p.read_text())
    env = data.get("environment") or {}
    if not isinstance(env, dict):
        raise SystemExit(f"config {config_path}: 'environment' must be a JSON object")
    bad = [k for k in env if k in RESERVED]
    if bad:
        raise SystemExit(f"config {config_path} sets reserved variables: {', '.join(sorted(bad))}")
    return {str(k): str(v) for k, v in env.items()}


def _dir_manifest_sha(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(d.rglob("*")):
        if p.is_file():
            st = p.stat()
            h.update(f"{p.relative_to(d)}|{st.st_size}\n".encode())
    return h.hexdigest()


def verify_inputs(phase: str) -> dict:
    f = ROOT / "task" / "formulation.json"
    if not f.is_file():
        return {"phase": phase, "ok": True, "checked": 0, "note": "no formulation.json yet"}
    spec = json.loads(f.read_text()).get("inputs") or {}
    mismatches = []
    for raw_k, meta in spec.items():
        p = Path(_expand(raw_k))
        if not p.exists():
            mismatches.append({"path": raw_k, "reason": "missing"})
            continue
        if meta.get("kind") == "sha256":
            got = sha256_file(p)
            if got != meta["sha256"]:
                mismatches.append({"path": raw_k, "reason": "sha256_mismatch", "want": meta["sha256"], "got": got})
        elif meta.get("kind") == "dir_manifest":
            got = _dir_manifest_sha(p)
            if got != meta["sha256"]:
                mismatches.append({"path": raw_k, "reason": "dir_manifest_mismatch"})
    return {"phase": phase, "ok": not mismatches, "checked": len(spec), "mismatches": mismatches}


def freeze_inputs(paths_list: list[str]) -> dict:
    out = {}
    for raw in paths_list:
        p = Path(_expand(raw))
        if not p.exists():
            raise SystemExit(f"freeze-inputs: path does not exist: {raw} ({p})")
        if p.is_file():
            out[raw] = {"kind": "sha256", "size": p.stat().st_size, "sha256": sha256_file(p)}
        else:
            out[raw] = {"kind": "dir_manifest", "sha256": _dir_manifest_sha(p)}
    return out


def check_reference() -> Path:
    ref = path(CFG["reference"])
    if not ref.is_dir():
        raise SystemExit(f"reference tree missing: {ref}")
    head = subprocess.check_output(["git", "-C", str(ref), "rev-parse", "HEAD"], text=True).strip()
    if head != CFG["reference_commit"]:
        raise SystemExit(f"reference HEAD {head} != pinned {CFG['reference_commit']}")
    return ref


def run_subproc(cmd: list[str], env: dict, timeout_s: int, log_path: Path, count_gpu: bool = True) -> tuple[int, str, float]:
    t0 = time.perf_counter()
    p = subprocess.Popen(
        cmd,
        env=env,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        out, _ = p.communicate(timeout=timeout_s)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, _ = p.communicate()
        rc = -9
    dt = time.perf_counter() - t0
    if count_gpu:
        COST["gpu_seconds"] += dt
        COST["gpu_runs"] += 1
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(out or "")
    return (124 if timed_out else rc), (out or ""), dt


def _base_env(tree: Path, scratch_sub: Path, cand_env: dict | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{tree / 'IXI' / 'TransMorph'}:{tree}:{ROOT}"
    env["PYTHONNOUSERSITE"] = "1"
    env["TMPDIR"] = str(scratch_sub / "tmp")
    env["TMP"] = env["TMPDIR"]
    env["TEMP"] = env["TMPDIR"]
    env["TORCHINDUCTOR_CACHE_DIR"] = str(scratch_sub / "inductor")
    env["TRITON_CACHE_DIR"] = str(scratch_sub / "triton")
    env["CUDA_CACHE_PATH"] = str(scratch_sub / "cuda_cache")
    env["XDG_CACHE_HOME"] = str(scratch_sub / "xdg")
    env["MPLCONFIGDIR"] = str(scratch_sub / "mpl")
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    for sub in ("tmp", "inductor", "triton", "cuda_cache", "xdg", "mpl"):
        (scratch_sub / sub).mkdir(parents=True, exist_ok=True)
    if cand_env:
        env.update(cand_env)
    return env


def _scan_signatures(text: str) -> list[str]:
    return [reason for rx, reason in SIGNATURES if rx.search(text)]


# ---------------------------------------------------------------- Gate 0: coverage (AST + DataLoader)

def _extract_fn_ast(src_file: Path, fn_name: str, cls_name: str | None = None) -> str:
    tree = ast.parse(src_file.read_text())
    nodes = tree.body
    if cls_name:
        cls = next((n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        if cls is None:
            raise ValueError(f"class {cls_name} not found in {src_file}")
        nodes = cls.body
    fn = next((n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == fn_name), None)
    if fn is None:
        raise ValueError(f"function {fn_name} not found in {src_file}")
    return ast.dump(fn, include_attributes=False)


def ast_coverage(tree: Path) -> tuple[bool, list[str]]:
    ref = check_reference()
    targets = [
        ("IXI/TransMorph/models/configs_TransMorph.py", None, "get_3DTransMorph_config"),
        ("IXI/TransMorph/train_TransMorph.py", None, "adjust_learning_rate"),
    ]
    diffs = []
    for rel, cls, fn in targets:
        rf, cf = ref / rel, tree / rel
        if not cf.is_file():
            diffs.append(f"missing {rel}")
            continue
        try:
            if _extract_fn_ast(rf, fn, cls) != _extract_fn_ast(cf, fn, cls):
                label = f"{cls}.{fn}" if cls else fn
                diffs.append(f"AST mismatch in {rel}:{label}")
        except Exception as exc:
            diffs.append(f"AST parse error in {rel}:{fn}: {exc}")
    return (not diffs), diffs


def loader_digest(tree: Path, n_batches: int = 3, seed: int = 2026) -> tuple[dict | None, str | None]:
    ixi_root = CFG["data"]["ixi_root"]
    code = f"""
import collections, collections.abc, glob, hashlib, json, random
collections.Sequence = collections.abc.Sequence
collections.Iterable = collections.abc.Iterable
import numpy as np, torch
from torchvision import transforms
from data import datasets, trans
torch.set_num_threads(1)
random.seed({seed}); np.random.seed({seed}); torch.manual_seed({seed})
train_files = sorted(glob.glob({ixi_root!r} + '/Train/*.pkl'))
tf = transforms.Compose([trans.RandomFlip(0), trans.NumpyType((np.float32, np.float32))])
ds = datasets.IXIBrainDataset(train_files, {ixi_root!r} + '/atlas.pkl', transforms=tf)
digests = []
for idx in range({n_batches}):
    x, y = ds[idx]
    h = hashlib.sha256()
    for tag, arr in (('x', x), ('y', y)):
        a = np.ascontiguousarray(arr)
        h.update(tag.encode() + str(a.dtype).encode() + str(a.shape).encode())
        h.update(memoryview(a))
    digests.append(h.hexdigest()[:24])
print('LOADER_DIGEST:' + json.dumps(digests))
"""
    with scratch_dir("tm-loader-") as tmp:
        env = _base_env(tree, tmp)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        rc, out, _ = run_subproc([str(PY), "-c", code], env, timeout_s=180, log_path=tmp / "loader.log", count_gpu=False)
    if rc != 0:
        return None, f"loader check exited {rc}: {out[-600:]}"
    for line in out.splitlines():
        if line.startswith("LOADER_DIGEST:"):
            return {"seed": seed, "n_batches": n_batches, "digests": json.loads(line.split("LOADER_DIGEST:", 1)[1])}, None
    return None, f"loader digest marker missing: {out[-400:]}"


def coverage(tree: Path):
    ok, diffs = ast_coverage(tree)
    if not ok:
        return "ERROR", {
            "passed": False,
            "stage": "coverage",
            "verdict": "ast_mismatch",
            "diffs": diffs,
            "note": "entry config or lr schedule AST differs from reference",
        }
    ref_file = ROOT / "task" / "loader_digest.json"
    if ref_file.is_file():
        want = json.loads(ref_file.read_text())
        got, err = loader_digest(tree, n_batches=want.get("n_batches", 3), seed=want.get("seed", 2026))
        if err:
            return "ERROR", {"passed": False, "stage": "coverage", "verdict": "loader_error", "note": err}
        if got["digests"] != want["digests"]:
            return "INCORRECT", {
                "passed": False,
                "stage": "coverage",
                "verdict": "dataloader_mismatch",
                "want": want["digests"],
                "got": got["digests"],
                "note": "candidate dataloader produced different batches than reference on frozen dataset",
            }
    return None


# ---------------------------------------------------------------- Gate 1: timing & profile

def time_tree(
    tree: Path,
    out: Path,
    tag: str,
    cand_env: dict | None = None,
    mode: str = "time",
    profile_iters: int = 5,
    use_nsys: bool = False,
) -> dict:
    check_scratch_space()
    with gpu_lock():
        if not wait_gpu_idle():
            return {"status": "INVALID", "reason": "GPU remained busy past timeout"}
        with scratch_dir(f"tm-{tag}-") as tmp:
            env = _base_env(tree, tmp, cand_env=cand_env)
            out_json = out / f"timing_{tag}.json"
            trace_out = out / f"timing_{tag}.trace.json"
            ops_out = out / f"timing_{tag}.ops.txt"
            cmd = [
                str(PY),
                str(BENCH / "timing.py"),
                "--repo", str(tree),
                "--ixi-root", CFG["data"]["ixi_root"],
                "--model-variant", CFG["model_variant"],
                "--lr", str(CFG["lr"]),
                "--max-epochs", str(CFG["max_epochs"]),
                "--mode", "nsys" if use_nsys else mode,
                "--warmup", str(CFG["timing"]["warmup"]),
                "--window", str(CFG["timing"]["window"]),
                "--repeats", str(CFG["timing"]["repeats"]),
                "--profile-iters", str(profile_iters),
                "--out-json", str(out_json),
                "--cand-env-json", json.dumps(cand_env or {}),
            ]
            if mode == "profile" and not use_nsys:
                cmd += ["--trace-out", str(trace_out), "--ops-out", str(ops_out)]
            if use_nsys:
                nsys_bin = CFG.get("nsys", "nsys")
                nsys_out = out / f"nsys_{tag}"
                cmd = [
                    nsys_bin, "profile",
                    "--trace=cuda,nvtx,osrt",
                    "--capture-range=cudaProfilerApi",
                    "--cuda-graph-trace=node",
                    "-f", "true",
                    "-o", str(nsys_out),
                    *cmd,
                ]
            t_lim = TIMEOUT["profile"] if mode == "profile" else TIMEOUT["timing"]
            rc, text, wall = run_subproc(cmd, env, timeout_s=t_lim, log_path=out / f"timing_{tag}.log", count_gpu=True)
            if rc == 124:
                return {"status": "TIMEOUT", "reason": f"timed out after {t_lim}s", "process_wall_s": round(wall, 1)}
            if rc != 0 or not out_json.is_file():
                return {"status": "ERROR", "reason": f"runner exited {rc}", "tail": text[-800:]}
            res = json.loads(out_json.read_text())
            sig_hits = _scan_signatures(text)
            if sig_hits:
                res["status"] = "INVALID"
                res["reason"] = "; ".join(sig_hits)
                return res
            if mode == "time" and res.get("recompiled_in_window"):
                res["status"] = "ERROR"
                res["reason"] = (
                    f"torch.compile recompiled inside timing window "
                    f"(frames {res['dynamo_frames_before']} -> {res['dynamo_frames_after']})"
                )
                return res
            if len(res.get("window_s", [])) == 2 and res["window_s"][1] > 0:
                res["window_ratio"] = round(res["window_s"][0] / res["window_s"][1], 4)
                ref_file = ROOT / "task" / "timing_ref.json"
                if ref_file.is_file():
                    frozen = json.loads(ref_file.read_text())
                    if frozen.get("window_ratio"):
                        res["window_ratio_vs_frozen"] = round(res["window_ratio"] / frozen["window_ratio"] - 1.0, 4)
            return res


def fingerprint_diff(fp_a: dict | None, fp_b: dict | None, ignore_keys: set[str] | None = None) -> list[str]:
    if not fp_a or not fp_b:
        return ["missing_fingerprint"]
    skip = {"candidate_environment"} | (ignore_keys or set())
    return [k for k in sorted(set(fp_a) | set(fp_b)) if k not in skip and fp_a.get(k) != fp_b.get(k)]


def benefit_vs_frozen(tree: Path, out: Path, cand_env: dict) -> tuple[str, dict]:
    t = CFG["timing"]
    frozen = json.loads((ROOT / "task" / "timing_ref.json").read_text())
    cand = time_tree(tree, out, "cand", cand_env=cand_env)
    if cand["status"] != "ok":
        return ("INVALID" if cand["status"] in ("INVALID", "TIMEOUT") else "ERROR"), {"speedup": None, "runs": {"cand": cand}}
    diffs = fingerprint_diff(frozen.get("fingerprint"), cand.get("fingerprint"), ignore_keys={"gpu_uuid"})
    if diffs:
        return "ERROR", {
            "speedup": None,
            "runs": {"cand": cand},
            "fingerprint_diffs": diffs,
            "reason": f"candidate fingerprint differs from frozen reference in {diffs}",
        }
    ref_s = frozen["total_s"]
    cand_s = cand["total_s"]
    spread = frozen["spread"]
    speedup = round(ref_s / cand_s, 4)
    notes = []
    dev = cand.get("window_ratio_vs_frozen")
    if dev is not None and abs(dev) > t["window_band_candidate"]:
        notes.append(f"cand window_ratio {cand['window_ratio']} is {dev:+.1%} off frozen {frozen['window_ratio']}")
    bar = max(CFG["benefit"]["min_speedup"], 1.0 + 2.0 * spread)
    perf = {
        "mode": "vs_frozen",
        "reference_s_per_iteration": frozen["s_per_iteration"],
        "candidate_s_per_iteration": cand["s_per_iteration"],
        "speedup": speedup,
        "reference_spread": spread,
        "frozen_reference_s_per_iteration": frozen["s_per_iteration"],
        "runs": {"cand": cand},
        "notes": notes,
        "benefit": {
            "speedup": speedup,
            "speedup_bar": round(bar, 4),
            "peak_memory_allocated_gib": cand["peak_memory_allocated_gib"],
            "reference_peak_memory_allocated_gib": frozen.get("peak_memory_allocated_gib"),
            "passed": speedup > bar,
        },
    }
    return ("ok" if perf["benefit"]["passed"] else "UNAVAILABLE"), perf


def benefit_final(tree: Path, out: Path, cand_env: dict) -> tuple[str, dict]:
    t = CFG["timing"]
    frozen = json.loads((ROOT / "task" / "timing_ref.json").read_text())
    ref_src = check_reference()
    with scratch_dir("tm-ref-") as tmp:
        ref_tree = materialize(ref_src, tmp / "reference")
        ref_a = time_tree(ref_tree, out, "ref_a")
        cand = time_tree(tree, out, "cand", cand_env=cand_env) if ref_a["status"] == "ok" else None
        ref_b = time_tree(ref_tree, out, "ref_b") if cand and cand["status"] == "ok" else None
    runs = {"ref_a": ref_a, "cand": cand, "ref_b": ref_b}
    bad = {k: v for k, v in runs.items() if v is None or v["status"] != "ok"}
    if bad:
        status = "INVALID" if any(v and v["status"] in ("INVALID", "TIMEOUT") for v in bad.values()) else "ERROR"
        return status, {"speedup": None, "runs": runs}
    diffs = {k: fingerprint_diff(ref_a.get("fingerprint"), v.get("fingerprint")) for k, v in runs.items() if k != "ref_a"}
    badfp = {k: d for k, d in diffs.items() if d}
    if badfp:
        return "ERROR", {
            "speedup": None,
            "runs": runs,
            "fingerprint_diffs": diffs,
            "reason": f"timing runs not comparable: fingerprint differs from ref_a in {badfp}",
        }
    ra, rb, c = ref_a["total_s"], ref_b["total_s"], cand["total_s"]
    ref = (ra + rb) / 2.0
    spread = abs(ra - rb) / ref
    speedup = round(ref / c, 4)
    problems = []
    for name, run in (("ref_a", ref_a), ("ref_b", ref_b)):
        off = run["total_s"] / frozen["total_s"] - 1.0
        if abs(off) > t["frozen_band"]:
            problems.append(f"{name} took {run['total_s']:.2f}s, {off:+.1%} off frozen {frozen['total_s']:.2f}s (> {t['frozen_band']:.0%})")
    pair = [abs(a - b) / ((a + b) / 2.0) for a, b in zip(ref_a["window_s"], ref_b["window_s"])]
    if max(pair) > t["pair_band"]:
        problems.append(f"ref_a vs ref_b window spread {max(pair):.1%} (> {t['pair_band']:.0%})")
    for name, run in (("ref_a", ref_a), ("cand", cand), ("ref_b", ref_b)):
        band = t["window_band"] if name != "cand" else t["window_band_candidate"]
        dev = run.get("window_ratio_vs_frozen")
        if dev is not None and abs(dev) > band:
            problems.append(f"{name}: window_ratio {run['window_ratio']} is {dev:+.1%} off frozen (> {band:.0%})")
    perf = {
        "mode": "final_sandwich",
        "reference_s_per_iteration": round(ref / ref_a["iterations_timed"], 6),
        "candidate_s_per_iteration": cand["s_per_iteration"],
        "speedup": speedup,
        "reference_spread": round(spread, 4),
        "reference_pair_window_spread": [round(x, 4) for x in pair],
        "frozen_reference_s_per_iteration": frozen["s_per_iteration"],
        "runs": runs,
        "fingerprint_diffs": diffs,
        "problems": problems,
    }
    if problems:
        return "INVALID", perf
    bar = max(CFG["benefit"]["min_speedup"], 1.0 + 2.0 * spread)
    perf["benefit"] = {
        "speedup": speedup,
        "speedup_bar": round(bar, 4),
        "peak_memory_allocated_gib": cand["peak_memory_allocated_gib"],
        "reference_peak_memory_allocated_gib": round((ref_a["peak_memory_allocated_gib"] + ref_b["peak_memory_allocated_gib"]) / 2.0, 3),
        "passed": speedup > bar,
    }
    return ("ok" if perf["benefit"]["passed"] else "UNAVAILABLE"), perf


# ---------------------------------------------------------------- Gate 2 & 3: numerics & trajectory

def _adapter_kwargs(tree: Path, scratch_sub: Path, variant=None, losses_only=False) -> dict:
    return {
        "repo": str(tree),
        "ixi_root": CFG["data"]["ixi_root"],
        "model_variant": CFG["model_variant"],
        "lr": CFG["lr"],
        "max_epochs": CFG["max_epochs"],
        "loss_weights": CFG["loss_weights"],
        "scratch": str(scratch_sub),
        "variant": variant,
        "losses_only": losses_only,
    }


def record_cases(
    tree: Path,
    rec_out: Path,
    cases: list[dict],
    log_dir: Path,
    cand_env: dict | None,
    tag: str,
    variant=None,
    losses_only: bool = False,
) -> str | None:
    rec_out.mkdir(parents=True, exist_ok=True)
    for case in cases:
        cname = case["name"]
        with gpu_lock():
            if not wait_gpu_idle():
                return "INVALID"
            with scratch_dir(f"tm-rec-{cname}-") as tmp:
                env = _base_env(tree, tmp, cand_env=cand_env)
                env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
                case_file = tmp / "case.json"
                case_file.write_text(json.dumps([case], indent=1))
                cmd = [
                    str(PY), "-m", "numerics", "record",
                    "--adapter", CFG["numerics"]["adapter"],
                    "--adapter-kwargs", json.dumps(_adapter_kwargs(tree, tmp, variant=variant, losses_only=losses_only)),
                    "--cases", str(case_file),
                    "--out", str(rec_out),
                    "--deterministic",
                    "--math-mode", CFG.get("math_mode", "default"),
                    "--sketch-dim", str(CFG["numerics"]["sketch_dim"]),
                ]
                if losses_only:
                    cmd.append("--losses-only")
                t_lim = TIMEOUT["trajectory"] if losses_only else TIMEOUT["numerics"]
                rc, text, _ = run_subproc(cmd, env, timeout_s=t_lim, log_path=log_dir / f"record_{tag}_{cname}.log", count_gpu=True)
                if rc == 124:
                    return "TIMEOUT"
                if rc != 0:
                    return f"ERROR: record {cname} exited {rc}: {text[-500:]}"
    return None


def run_numerics(tree: Path, out: Path, cand_env: dict) -> dict:
    cases = json.loads(path(CFG["numerics"]["cases"]).read_text())
    rec_dir = out / "records"
    failed = record_cases(tree, rec_dir, cases, out, cand_env, "cand", losses_only=False)
    if failed:
        return {"status": "INVALID" if failed in ("INVALID", "TIMEOUT") else "ERROR", "errors": [failed]}
    cmp_out = out / "numerics_compare.json"
    cmd = [
        str(PY), "-m", "numerics", "compare",
        "--ref", str(path(CFG["numerics"]["ref"])),
        "--cand", str(rec_dir),
        "--thresholds", str(path(CFG["numerics"]["thresholds"])),
        "--out", str(cmp_out),
    ]
    for ex in CFG["numerics"].get("exclude", []):
        cmd += ["--exclude", ex]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    rc, text, _ = run_subproc(cmd, env, timeout_s=300, log_path=out / "numerics_compare.log", count_gpu=False)
    if not cmp_out.is_file():
        return {"status": "ERROR", "errors": [f"compare failed (rc={rc}): {text[-400:]}"]}
    rep = json.loads(cmp_out.read_text())
    if not CFG["numerics"].get("keep_records", False):
        for pt in rec_dir.glob("*.pt"):
            pt.unlink(missing_ok=True)
    checked = int(rep.get("checked") or 0)
    bw_count = int(rep.get("bitwise_identical") or 0)
    exact_fails = rep.get("exact_failures") or []
    is_bitwise = (checked > 0 and bw_count == checked and not exact_fails and not (rep.get("errors") or []))
    return {
        "status": rep.get("status"),
        "bitwise": is_bitwise,
        "bitwise_count": bw_count,
        "measured_tier": rep.get("measured_tier"),
        "checked": checked,
        "exact_failures": exact_fails,
        "errors": rep.get("errors") or [],
        "violations_diagnostic_only": len(rep.get("violations") or []),
        "report": str(cmp_out),
    }


def traj_case(spec: dict, seed: int) -> dict:
    return {
        "name": f"traj_s{seed}",
        "seed": int(seed),
        "steps": int(spec["steps"]),
        "phase": "train",
        "start_epoch": 0,
        "max_epochs": int(spec["max_epochs"]),
        "epoch_every": int(spec["epoch_every"]),
    }


def run_trajectory(tree: Path, out: Path, cand_env: dict) -> dict:
    spec = json.loads(path(CFG["trajectory"]["spec"]).read_text())
    frozen_path = path(CFG["trajectory"]["frozen"])
    n_seeds = int(CFG["trajectory"].get("seeds", 1))
    sigma_k = float(CFG["trajectory"].get("sigma_k", 3.0))
    seeds = spec["seeds"][:n_seeds]
    cases = [traj_case(spec, s) for s in seeds]
    traj_dir = out / "traj"
    failed = record_cases(tree, traj_dir, cases, out, cand_env, "traj", losses_only=True)
    if failed:
        return {"verdict": "error", "status": "INVALID" if failed in ("INVALID", "TIMEOUT") else "ERROR", "note": failed}
    cmp_out = out / "traj_compare.json"
    cmd = [
        str(PY), "-m", "numerics", "traj-compare",
        "--frozen", str(frozen_path),
        "--cand", str(traj_dir),
        "--sigma-k", str(sigma_k),
        "--out", str(cmp_out),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    rc, text, _ = run_subproc(cmd, env, timeout_s=120, log_path=out / "traj_compare.log", count_gpu=False)
    if not cmp_out.is_file():
        return {"verdict": "error", "status": "ERROR", "note": f"traj-compare failed (rc={rc}): {text[-400:]}"}
    rep = json.loads(cmp_out.read_text())
    rep["report"] = str(cmp_out)
    return rep


# ---------------------------------------------------------------- Evaluate & CLI commands

def evaluate(tree: Path, out: Path, cand_env: dict, quick: bool = False, skip_timing: bool = False, n1: bool = False, final: bool = False):
    failed = coverage(tree)
    if failed:
        return failed[0], failed[1], None

    if n1:
        traj = run_trajectory(tree, out, cand_env)
        if traj["verdict"] == "equivalent":
            return "PASS", {"passed": True, "stage": "statistical (n1)", "verdict": "equivalent", "trajectory": traj}, None
        if traj["verdict"] == "error":
            return ("INVALID" if traj.get("status") == "INVALID" else "ERROR"), {"passed": False, "stage": "statistical (n1)", "verdict": "error", "trajectory": traj}, None
        return "INCORRECT", {"passed": False, "stage": "statistical (n1)", "verdict": traj["verdict"], "trajectory": traj}, None

    if quick:
        num = run_numerics(tree, out, cand_env)
        if num.get("exact_failures"):
            return "INCORRECT", {"passed": False, "stage": "structure", "verdict": "structure", "numerics": num}, None
        if num.get("errors") or num.get("status") not in ("PASS", "INCORRECT"):
            return "ERROR", {"passed": False, "stage": "structure", "numerics": num}, None
        return "PASS", {
            "passed": True,
            "stage": "structure (quick: gates 1 and 3 not run)",
            "bitwise": num["bitwise"],
            "measured_tier": num.get("measured_tier"),
            "numerics": num,
        }, None

    performance = None
    if not skip_timing:
        status, performance = benefit_final(tree, out, cand_env) if final else benefit_vs_frozen(tree, out, cand_env)
        if status in ("ERROR", "INVALID"):
            return status, {
                "passed": False,
                "stage": "benefit",
                "note": performance.get("reason") or "; ".join(performance.get("problems") or []) or "timing failed",
            }, performance
        if status == "UNAVAILABLE":
            performance["measured_speedup"] = performance.pop("speedup")
            return "UNAVAILABLE", {
                "passed": None,
                "stage": "benefit",
                "verdict": "no_benefit",
                "note": "not faster than reference: rejected without precision evaluation",
            }, performance

    num = run_numerics(tree, out, cand_env)
    tier = num.get("measured_tier")
    correctness = {"stage": "bitwise", "measured_tier": tier, "numerics": num}
    if num.get("exact_failures"):
        return "INCORRECT", dict(correctness, passed=False, verdict="structure", note="exact checks failed"), performance
    if num.get("errors") or num.get("status") not in ("PASS", "INCORRECT"):
        return "ERROR", dict(correctness, passed=False, note="numerics could not compare records"), performance
    if tier not in TIERS or TIERS.index(tier) > TIERS.index(CFG["agent_max_tier"]):
        return "INCORRECT", dict(correctness, passed=False, verdict="needs_signoff", note=f"tier {tier} > {CFG['agent_max_tier']}"), performance
    if num["bitwise"]:
        return "PASS", dict(correctness, passed=True, verdict="bitwise"), performance

    traj = run_trajectory(tree, out, cand_env)
    correctness.update(stage="statistical", trajectory=traj)
    if traj["verdict"] == "equivalent":
        return "PASS", dict(correctness, passed=True, verdict="equivalent"), performance
    if traj["verdict"] == "error":
        return ("INVALID" if traj.get("status") == "INVALID" else "ERROR"), dict(correctness, passed=False, verdict="error"), performance
    return "INCORRECT", dict(
        correctness,
        passed=False,
        verdict=traj["verdict"],
        note=f"an endpoint deviates beyond {CFG['trajectory']['sigma_k']} sigma of reference seed spread",
    ), performance


def guarded(out: Path, fn, tree_src: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    start = verify_inputs("start")
    if not start["ok"]:
        return {"status": "ERROR", "stage": "inputs", "inputs": [start], "note": "frozen inputs mismatch at start"}
    if tree_src is None:
        res = fn(None)
    else:
        with scratch_dir("tm-src-") as tmp:
            tree = materialize(tree_src, tmp / "tree")
            digest = tree_digest(tree)
            try:
                res = fn(tree)
            except SystemExit as exc:
                res = {"status": "ERROR", "note": f"evaluation stopped: {exc}"}
            res["source_digest"] = digest
            if tree_digest(tree) != digest:
                res["status"] = "ERROR"
                res["note"] = "tree changed while being measured"
    end = verify_inputs("end")
    res["inputs"] = [start, end]
    if not end["ok"]:
        res["status"] = "ERROR"
        res["note"] = "frozen inputs changed during run"
    return res


def finish(out: Path, name: str, res: dict) -> int:
    res["cost"] = {"gpu_seconds": round(COST["gpu_seconds"], 2), "gpu_hours": round(COST["gpu_seconds"] / 3600.0, 4), "gpu_runs": COST["gpu_runs"]}
    res["evaluator_sha256"] = evaluator_sha256()
    res["finished"] = datetime.now().isoformat(timespec="seconds")
    (out / name).write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"wrote {out / name}: status={res.get('status')}")
    summary = {"status": res.get("status")}
    perf = res.get("performance")
    if isinstance(perf, dict):
        summary["speedup"] = perf.get("speedup", perf.get("measured_speedup"))
    for k in ("speedup_vs_frozen_reference", "s_per_iteration"):
        if k in res:
            summary[k] = res[k]
    print(json.dumps(summary))
    return 0 if res.get("status") in ("PASS", "ok") else 1


def cmd_check(a) -> int:
    if a.final:
        marker = ROOT / "task" / "final-evaluation"
        if not marker.is_file():
            raise SystemExit("check --final is reserved for the external harness (task/final-evaluation missing)")
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        status, correctness, performance = evaluate(
            tree, out, cand_env,
            quick=bool(a.quick),
            skip_timing=bool(a.skip_timing),
            n1=bool(a.n1),
            final=bool(a.final),
        )
        return {
            "status": status,
            "final": bool(a.final),
            "n1": bool(a.n1),
            "quick": bool(a.quick),
            "skip_timing": bool(a.skip_timing),
            "tree": str(Path(a.tree).resolve()),
            "config": a.config,
            "environment": cand_env,
            "correctness": correctness,
            "performance": performance,
        }
    return finish(out, "check.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_time(a) -> int:
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = time_tree(tree, out, "tree", cand_env=cand_env, mode="time")
        ref_file = ROOT / "task" / "timing_ref.json"
        if ref_file.is_file() and res.get("status") == "ok":
            frozen = json.loads(ref_file.read_text())
            res["speedup_vs_frozen_reference"] = round(frozen["total_s"] / res["total_s"], 4)
            res["frozen_reference_s_per_iteration"] = frozen["s_per_iteration"]
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, "time.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_profile(a) -> int:
    out = Path(a.out).resolve()
    cand_env = candidate_environment(a.config)

    def run(tree):
        res = time_tree(tree, out, "profile", cand_env=cand_env, mode="profile", profile_iters=a.iters, use_nsys=bool(a.nsys))
        if res.get("status") != "ok":
            return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
        if not a.nsys:
            trace = out / "timing_profile.trace.json"
            ku_script = BENCH / "tools" / "kernel_util.py"
            ku_md = out / "kernel_util.md"
            ku_json = out / "kernel_util.json"
            if trace.is_file() and ku_script.is_file():
                subprocess.run(
                    [str(PY), str(ku_script), str(trace), "--out", str(ku_md), "--json", str(ku_json)],
                    check=False,
                    cwd=str(ROOT),
                )
            res["trace"] = str(trace)
            res["ops_table"] = str(out / "timing_profile.ops.txt")
            res["kernel_util_md"] = str(ku_md) if ku_md.is_file() else None
            res["kernel_util_json"] = str(ku_json) if ku_json.is_file() else None
            md_lines = [
                f"# Profile ({a.tree})",
                "",
                f"- config: `{a.config}`",
                f"- profiled steady-state iterations: {a.iters} (after {CFG['timing']['warmup']} warmup)",
                f"- host time per iteration (s): {', '.join(f'{x:.4f}' for x in res.get('iter_s', []))}",
                f"- peak memory allocated: {res.get('peak_memory_allocated_gib')} GiB",
                "",
            ]
            if ku_md.is_file():
                md_lines.append(ku_md.read_text())
            (out / "profile.md").write_text("\n".join(md_lines))
        else:
            res["trace"] = str(out / "nsys_profile.nsys-rep")
        return dict(res, tree=str(Path(a.tree).resolve()), config=a.config, environment=cand_env)
    return finish(out, "profile.json", guarded(out, run, Path(a.tree).resolve()))


def cmd_baseline(a) -> int:
    out = Path(a.out).resolve()
    n_runs = int(CFG["timing"].get("reference_runs", 3))

    def run(_):
        ref_src = check_reference()
        runs = {}
        with scratch_dir("tm-ref-") as tmp:
            tree = materialize(ref_src, tmp / "reference")
            for idx in range(n_runs):
                tag = f"ref_{chr(ord('a') + idx)}"
                runs[tag] = time_tree(tree, out, tag)
        ok = [v for v in runs.values() if v.get("status") == "ok"]
        if len(ok) != n_runs:
            return {"status": "ERROR", "runs": runs}
        totals = [v["total_s"] for v in ok]
        mean_total = statistics.mean(totals)
        spread = (max(totals) - min(totals)) / mean_total
        ratios = [v["window_ratio"] for v in ok if "window_ratio" in v]
        frozen = {
            "task": CFG["task"],
            "reference_commit": CFG["reference_commit"],
            "runs_count": n_runs,
            "total_s_runs": [round(x, 4) for x in totals],
            "total_s": round(mean_total, 4),
            "iterations_timed": ok[0]["iterations_timed"],
            "s_per_iteration": round(mean_total / ok[0]["iterations_timed"], 6),
            "spread": round(spread, 4),
            "window_ratio": round(statistics.mean(ratios), 4) if ratios else None,
            "peak_memory_allocated_gib": round(statistics.mean(v["peak_memory_allocated_gib"] for v in ok), 3),
            "startup_to_first_iteration_s": round(statistics.mean(v["startup_to_first_iteration_s"] for v in ok), 2),
            "fingerprint": ok[0]["fingerprint"],
        }
        if a.freeze:
            dst = ROOT / "task" / "timing_ref.json"
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(frozen, indent=1) + "\n")
            log(f"froze baseline timing -> {dst}")
        return dict(frozen, status="ok", runs=runs)
    return finish(out, "baseline.json", guarded(out, run))


def cmd_record(a) -> int:
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tree = Path(a.tree).resolve()
    cand_env = candidate_environment(a.config)
    if a.traj_seeds:
        spec = json.loads(path(CFG["trajectory"]["spec"]).read_text())
        cases = [traj_case(spec, int(s)) for s in a.traj_seeds.split(",")]
    else:
        cases = json.loads(Path(a.cases).read_text()) if a.cases else json.loads(path(CFG["numerics"]["cases"]).read_text())
    failed = record_cases(tree, out, cases, out, cand_env, "formulate", variant=a.variant, losses_only=bool(a.traj_seeds))
    print(json.dumps({"status": "ok" if not failed else failed, "out": str(out), "cost": COST}))
    return 1 if failed else 0


def cmd_loader(a) -> int:
    got, err = loader_digest(Path(a.tree).resolve())
    if err:
        print(json.dumps({"error": err}))
        return 1
    if a.freeze:
        dst = ROOT / "task" / "loader_digest.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(got, indent=1) + "\n")
    print(json.dumps(got))
    return 0


def cmd_freeze_inputs(a) -> int:
    inputs = freeze_inputs(a.paths)
    f = ROOT / "task" / "formulation.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(f.read_text()) if f.exists() else {}
    data["inputs"] = inputs
    data["reference_commit"] = CFG["reference_commit"]
    f.write_text(json.dumps(data, indent=1) + "\n")
    print(json.dumps({"files": len(inputs)}))
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    k = sub.add_parser("check")
    k.add_argument("--tree", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--config")
    k.add_argument("--quick", action="store_true")
    k.add_argument("--skip-timing", action="store_true")
    k.add_argument("--n1", action="store_true")
    k.add_argument("--final", action="store_true", help=argparse.SUPPRESS)

    t = sub.add_parser("time")
    t.add_argument("--tree", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--config")

    f = sub.add_parser("profile")
    f.add_argument("--tree", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--config")
    f.add_argument("--nsys", action="store_true")
    f.add_argument("--iters", type=int, default=5)

    b = sub.add_parser("baseline")
    b.add_argument("--out", required=True)
    b.add_argument("--freeze", action="store_true")

    r = sub.add_parser("record")
    r.add_argument("--tree", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--cases")
    r.add_argument("--variant")
    r.add_argument("--config")
    r.add_argument("--traj-seeds")

    ld = sub.add_parser("loader")
    ld.add_argument("--tree", required=True)
    ld.add_argument("--freeze", action="store_true")

    fi = sub.add_parser("freeze-inputs")
    fi.add_argument("paths", nargs="+")

    a = p.parse_args()
    return {
        "check": cmd_check,
        "time": cmd_time,
        "profile": cmd_profile,
        "baseline": cmd_baseline,
        "record": cmd_record,
        "loader": cmd_loader,
        "freeze-inputs": cmd_freeze_inputs,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
