from __future__ import annotations

# -----------------------------------------------------------------------------
# compute_report.py: computational-cost reporting for the experiments.
#
# Captures the standard information an AI publication should disclose about the
# resources a run consumed:
#   Hardware   GPU/CPU model, memory, number of accelerators, interconnect.
#   Compute    wall-clock time, GPU-hours, number of devices used.
#   Inference  latency + throughput of the LLM requests this run made.
#   Software   Python / framework / CUDA / compiler / distributed-lib versions.
#
# The LLM is served by a separate vLLM process, so "inference" here is the
# CLIENT-side view (requests this experiment issued, and how fast they came back);
# GPU-hours are wall-clock x the number of serving accelerators. Everything is best-
# effort: missing tools/packages degrade to "unavailable" rather than erroring.
#
# Usage from an experiment:
#   env = snapshot_environment()                       # once, cheap
#   ... run, timing wall_clock and counting LLM calls ...
#   rep = build_compute_report(env, wall_clock_s=..., concurrency=...,
#                              llm_calls_new=..., llm_calls_cached=..., model=...)
#   write_compute_report(out_dir, rep)                 # compute_report.{txt,json}
# -----------------------------------------------------------------------------

import json
import platform
import re
import shutil
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Optional


def _run(cmd: List[str], timeout: float = 8.0) -> Optional[str]:
    """Run a command, returning stripped stdout or None on any failure."""
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def _pkg(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except Exception:  # noqa: BLE001
        return None


def model_slug(model: Optional[str]) -> str:
    """Filesystem-safe short id for a model name (for per-model output dirs)."""
    if not model:
        return "unknown-model"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model.strip()).strip("-") or "unknown-model"


def count_jsonl_lines(path: Path) -> int:
    """Non-empty line count of a jsonl file (0 if absent); used to count LLM calls."""
    p = Path(path)
    if not p.exists():
        return 0
    with p.open(encoding="utf-8") as f:
        return sum(1 for ln in f if ln.strip())


# ---------------------------------------------------------------------------
# Hardware
# ---------------------------------------------------------------------------

def _gpu_info() -> Dict:
    info: Dict = {"accelerators": [], "count": 0, "driver_version": None,
                  "cuda_driver_version": None, "interconnect": None}
    q = _run(["nvidia-smi",
              "--query-gpu=name,memory.total,driver_version,compute_cap",
              "--format=csv,noheader,nounits"])
    if q:
        for line in q.splitlines():
            parts = [c.strip() for c in line.split(",")]
            if len(parts) >= 2:
                info["accelerators"].append({
                    "name": parts[0],
                    "memory_mib": int(parts[1]) if parts[1].isdigit() else parts[1],
                    "compute_capability": parts[3] if len(parts) > 3 else None,
                })
                if len(parts) > 2 and info["driver_version"] is None:
                    info["driver_version"] = parts[2]
        info["count"] = len(info["accelerators"])
    # CUDA version reported by the driver (top-right of nvidia-smi)
    smi = _run(["nvidia-smi"])
    if smi:
        m = re.search(r"CUDA Version:\s*([\d.]+)", smi)
        if m:
            info["cuda_driver_version"] = m.group(1)
    # interconnect: NVLink topology for multi-GPU, else N/A
    if info["count"] > 1:
        topo = _run(["nvidia-smi", "topo", "-m"])
        if topo:
            info["interconnect"] = ("NVLink" if "NV" in topo else "PCIe")
            info["topology"] = topo.splitlines()[:info["count"] + 1]
    elif info["count"] == 1:
        info["interconnect"] = "N/A (single accelerator)"
    return info


def _cpu_info() -> Dict:
    info: Dict = {"model": platform.processor() or None,
                  "logical_cores": None, "memory_gib": None}
    try:
        import os
        info["logical_cores"] = os.cpu_count()
    except Exception:  # noqa: BLE001
        pass
    # Linux: richer model + RAM from /proc
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for ln in cpuinfo.read_text().splitlines():
            if ln.lower().startswith("model name"):
                info["model"] = ln.split(":", 1)[1].strip()
                break
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        m = re.search(r"MemTotal:\s*(\d+)\s*kB", meminfo.read_text())
        if m:
            info["memory_gib"] = round(int(m.group(1)) / (1024 ** 2), 1)
    return info


# ---------------------------------------------------------------------------
# Software
# ---------------------------------------------------------------------------

def _software_info() -> Dict:
    info: Dict = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: _pkg(name) for name in
                     ("torch", "vllm", "transformers", "sacrebleu", "scipy",
                      "numpy", "requests", "tqdm")},
        "cuda_runtime": None, "cudnn": None, "nccl": None,
        "nvcc": None, "gcc": None,
    }
    # torch-reported CUDA / cuDNN / NCCL (if torch is importable in this env)
    try:
        import torch  # type: ignore
        info["cuda_runtime"] = torch.version.cuda
        try:
            info["cudnn"] = torch.backends.cudnn.version()
        except Exception:  # noqa: BLE001
            pass
        try:
            nccl = torch.cuda.nccl.version()
            info["nccl"] = ".".join(map(str, nccl)) if isinstance(nccl, tuple) else str(nccl)
        except Exception:  # noqa: BLE001
            pass
    except Exception:  # noqa: BLE001
        pass
    nvcc = _run(["nvcc", "--version"])
    if nvcc:
        m = re.search(r"release\s+([\d.]+)", nvcc)
        info["nvcc"] = m.group(1) if m else nvcc.splitlines()[-1]
    gcc = _run(["gcc", "--version"])
    if gcc:
        info["gcc"] = gcc.splitlines()[0]
    return info


# ---------------------------------------------------------------------------
# Assembly + rendering
# ---------------------------------------------------------------------------

def snapshot_environment() -> Dict:
    """Capture the (run-independent) hardware + software environment once."""
    return {"hardware": {"gpu": _gpu_info(), "cpu": _cpu_info()},
            "software": _software_info()}


def build_compute_report(env: Dict, *, wall_clock_s: float, concurrency: int,
                         llm_calls_new: int, llm_calls_cached: int = 0,
                         n_devices: Optional[int] = None, model: Optional[str] = None,
                         backend: Optional[str] = None, extra: Optional[Dict] = None) -> Dict:
    """Combine the environment snapshot with this run's measured cost + inference stats.

    n_devices defaults to the number of serving accelerators detected; GPU-hours =
    wall-clock hours x n_devices. Inference throughput/latency are client-side over the
    LLM calls that actually hit the server this run (cached hits excluded)."""
    gpu = env["hardware"]["gpu"]
    n_dev = n_devices if n_devices is not None else max(1, gpu.get("count", 0) or 0)
    hours = wall_clock_s / 3600.0
    throughput = (llm_calls_new / wall_clock_s) if (wall_clock_s > 0 and llm_calls_new) else None
    # amortized per-request latency at the run's concurrency (server-side view unknown)
    eff_latency = (concurrency / throughput) if (throughput and throughput > 0) else None
    return {
        "model": model,
        "backend": backend,
        "hardware": env["hardware"],
        "software": env["software"],
        "compute": {
            "wall_clock_s": round(wall_clock_s, 2),
            "wall_clock_h": round(hours, 4),
            "n_devices_used": n_dev,
            "gpu_hours": round(hours * n_dev, 4),
        },
        "inference": {
            "llm_calls_new": llm_calls_new,
            "llm_calls_cached": llm_calls_cached,
            "concurrency": concurrency,
            "throughput_req_per_s": round(throughput, 3) if throughput else None,
            "amortized_latency_s_per_req": round(eff_latency, 3) if eff_latency else None,
        },
        **({"extra": extra} if extra else {}),
    }


def render_compute_report(rep: Dict) -> str:
    hw, sw = rep["hardware"], rep["software"]
    gpu, cpu = hw["gpu"], hw["cpu"]
    comp, inf = rep["compute"], rep["inference"]
    L = ["=" * 84, "COMPUTATIONAL COST REPORT", "=" * 84]
    L.append(f"LLM: {rep.get('model')}   backend: {rep.get('backend')}")
    L.append("")
    L.append("HARDWARE")
    if gpu["accelerators"]:
        for i, g in enumerate(gpu["accelerators"]):
            mem = g["memory_mib"]
            mem_s = f"{mem/1024:.0f} GiB" if isinstance(mem, int) else str(mem)
            L.append(f"  GPU[{i}]: {g['name']}  ({mem_s}, compute {g.get('compute_capability')})")
        L.append(f"  accelerators: {gpu['count']}   interconnect: {gpu.get('interconnect')}")
        L.append(f"  GPU driver: {gpu.get('driver_version')}   CUDA (driver): {gpu.get('cuda_driver_version')}")
    else:
        L.append("  GPU: none detected (nvidia-smi unavailable)")
    L.append(f"  CPU: {cpu.get('model')}   logical cores: {cpu.get('logical_cores')}   "
             f"RAM: {cpu.get('memory_gib')} GiB")
    L.append("")
    L.append("COMPUTE")
    L.append(f"  wall-clock: {comp['wall_clock_s']} s ({comp['wall_clock_h']} h)   "
             f"devices used: {comp['n_devices_used']}   GPU-hours: {comp['gpu_hours']}")
    L.append("")
    L.append("INFERENCE (LLM requests, client-side)")
    L.append(f"  requests this run: {inf['llm_calls_new']} new"
             + (f"  (+{inf['llm_calls_cached']} cache hits)" if inf['llm_calls_cached'] else "")
             + f"   concurrency: {inf['concurrency']}")
    L.append(f"  throughput: {inf['throughput_req_per_s']} req/s   "
             f"amortized latency: {inf['amortized_latency_s_per_req']} s/req")
    L.append("")
    L.append("SOFTWARE")
    L.append(f"  python: {sw['python']}   platform: {sw['platform']}")
    pk = sw["packages"]
    L.append("  packages: " + (", ".join(f"{k}={v}" for k, v in pk.items() if v) or "(none)"))
    missing = [k for k, v in pk.items() if not v]
    if missing:
        L.append(f"  packages not installed in this env: {', '.join(missing)}")
    L.append(f"  CUDA runtime (torch): {sw.get('cuda_runtime')}   cuDNN: {sw.get('cudnn')}   "
             f"NCCL: {sw.get('nccl')}")
    L.append(f"  nvcc: {sw.get('nvcc')}   compiler: {sw.get('gcc')}")
    L.append("=" * 84)
    return "\n".join(L)


def write_compute_report(out_dir: Path, rep: Dict) -> str:
    """Write compute_report.txt + compute_report.json into out_dir; return the text."""
    out_dir = Path(out_dir)
    text = render_compute_report(rep)
    (out_dir / "compute_report.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "compute_report.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return text
