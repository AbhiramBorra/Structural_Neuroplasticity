"""Background sampling of machine load while a phase runs, so timings can be judged.

    with LoadMonitor() as mon:
        ...                       # timed work
    mon.summary()                 # {"cpu_percent": {...}, "gpu_util_percent": {...}, "busiest_processes": [...]}

CPU load needs psutil (optional; fields are null without it). GPU utilisation is read with
nvidia-smi when available. Busy processes are recorded by name only.
"""
import shutil, subprocess, threading, time

import numpy as np

try:
    import psutil
except ImportError:              # pragma: no cover
    psutil = None


def _gpu_util():
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.strip().splitlines()[0])
    except Exception:
        return None


def busiest_processes(n=8, interval=1.0):
    """Names of the processes using the most CPU over `interval` seconds (this process excluded)."""
    if psutil is None:
        return None
    import os
    procs = []
    for p in psutil.process_iter(["name", "pid"]):
        try:
            p.cpu_percent(None); procs.append(p)
        except Exception:
            pass
    time.sleep(interval)
    rows = []
    for p in procs:
        try:
            if p.pid != os.getpid():
                rows.append((p.cpu_percent(None), p.info["name"]))
        except Exception:
            pass
    agg = {}
    for c, name in rows:
        agg[name] = agg.get(name, 0.0) + c
    top = sorted(agg.items(), key=lambda kv: -kv[1])[:n]
    return [{"name": k, "cpu_percent": round(v, 1)} for k, v in top if v > 0.5]


def _describe(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    a = np.array(v, dtype=float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9)),
            "max": float(a.max())}


class LoadMonitor:
    def __init__(self, interval=5.0, gpu=True):
        self.interval, self.gpu = interval, gpu
        self.cpu, self.gpu_util = [], []
        self._stop = threading.Event()
        self._t = None

    def _sample(self):
        self.cpu.append(psutil.cpu_percent(None) if psutil else None)     # load since the previous sample
        if self.gpu:
            self.gpu_util.append(_gpu_util())

    def _loop(self):
        while not self._stop.wait(self.interval):
            self._sample()

    def __enter__(self):
        self.t0 = time.time()
        self.processes_at_start = busiest_processes()
        if psutil:
            psutil.cpu_percent(None)
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join()
        self._sample()
        self.seconds = time.time() - self.t0
        return False

    def summary(self):
        return {"seconds": self.seconds, "sample_interval_s": self.interval,
                "cpu_percent": _describe(self.cpu), "gpu_util_percent": _describe(self.gpu_util),
                "busiest_processes_at_start": self.processes_at_start,
                "logical_cpus": psutil.cpu_count() if psutil else None}
