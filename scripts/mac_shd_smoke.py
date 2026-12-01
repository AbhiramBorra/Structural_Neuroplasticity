"""SHD + supernetwork smoke test for an Apple-silicon Mac (mps).

Run from the repository root, after downloading SHD into data/shd/:

    .venv/bin/python scripts/mac_shd_smoke.py

Steps (stops at the first failure):
  1. checks that PyTorch sees the Mac GPU (mps);
  2. runs the repository's SHD adapter test (binning checked against the raw HDF5 spike times);
  3. runs a tiny end-to-end supernetwork run on real SHD data on mps: train -> search -> benchmark,
     same settings as tests/test_adapters.py::test_tiny_supernet_runs, but SHD only (the repo test
     also needs AG News embeddings and would otherwise be skipped);
  4. times full-size training steps (700-800-800-20, T = 100, batch 128) to estimate the pilot runtime.
Nothing here writes into audio/results/.
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import torch  # noqa: E402


def step(n, msg):
    print(f"\n[{n}/4] {msg}", flush=True)


step(1, "device")
print("torch", torch.__version__, "| mps available:", torch.backends.mps.is_available())
if not torch.backends.mps.is_available():
    sys.exit("mps is not available: this needs an Apple-silicon Mac and a recent PyTorch (pip install -U torch).")
DEV = "mps"
for s in ("train", "test"):
    if not any(os.path.exists(os.path.join("data", "shd", f"shd_{s}.h5{ext}")) for ext in ("", ".gz")):
        sys.exit(f"data/shd/shd_{s}.h5.gz not found: download SHD first (see audio/AUDIO_HANDOFF.md, Setup step 2).")

step(2, "SHD adapter test (pytest tests/test_adapters.py::test_shd_adapter)")
r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_adapters.py::test_shd_adapter"])
if r.returncode != 0:
    sys.exit("SHD adapter test failed: stop and report (data or binning mismatch).")

step(3, "tiny SHD supernetwork run on mps (train -> search -> benchmark)")
from core import supernet_protocol as SP  # noqa: E402

cfg = json.load(open("audio/configs/shd_supernet.json"))
tmp = tempfile.mkdtemp(prefix="shd_smoke_")
cfg.update({"experiment": cfg["experiment"] + "_tiny", "output_root": tmp, "seeds": [0]})
cfg["dataset"]["subsample"] = {"train": 800, "val": 300, "test": 300}
cfg["supernet"].update({"epochs": 1, "widths1": [128, 800], "widths2": [128, 800]})
cfg["benchmark"] = {"inherited": [[128, 128], "selected"], "independent": [[128, 128], [800, 800]],
                    "reference_checkpoints": {}}
cfg["timing"] = None
t0 = time.time()
res = SP.main(None, "all", device=DEV, cfg_override=cfg, log=print)
errs = SP.validate(res)
ps = res["per_seed"]["0"]
ok = (errs == [] and res["status"]["phases_completed"] == ["train", "search", "benchmark"]
      and len(ps["search"]["candidates"]) == 4)
if ps["search"]["selection"]["selected_widths"]:
    ok = ok and ps["search"]["export"]["verification"]["logits_equal"]
print(f"tiny run: {time.time() - t0:.0f}s | schema errors: {errs} | phases: {res['status']['phases_completed']}")
if not ok:
    sys.exit("Tiny supernetwork run FAILED on mps. Try again with PYTORCH_ENABLE_MPS_FALLBACK=1 in front of the "
             "command; if it still fails, report the error.")

step(4, "full-size step timing on mps")
from core.model import SNN  # noqa: E402

torch.manual_seed(0)
m = SNN.from_config(700, 20, (800, 800), T=100).to(DEV)
opt = torch.optim.Adam(m.parameters(), 1e-3)
x = (torch.rand(128, 100, 700, device=DEV) < 0.02).float()
y = torch.randint(0, 20, (128,), device=DEV)
times = []
for i in range(6):
    torch.mps.synchronize(); t = time.time()
    opt.zero_grad(); torch.nn.functional.cross_entropy(m(x), y).backward(); opt.step()
    torch.mps.synchronize(); times.append(time.time() - t)
st = sorted(times[1:])[len(times[1:]) // 2]
steps_per_epoch = 6931 // 128 + 1
sandwich_h = 40 * steps_per_epoch * st * 4 / 3600        # a sandwich step ~ 4 standalone steps (handoff)
bench_h = 40 * steps_per_epoch * st * 3.5 / 3600         # 6 independent nets of mixed width ~ 3.5 x 800x800
print(f"800x800 training step: {st:.3f}s (batch 128, T=100)")
print(f"rough pilot estimate: supernet training ~{sandwich_h:.1f} h + benchmark ~{bench_h:.1f} h "
      f"= ~{sandwich_h + bench_h:.1f} h for 1 seed")
print("\nALL SMOKE CHECKS PASSED. Next: edit audio/supernet_pilot_PREREGISTRATION.md (Expected outcome), save it, then\n"
      "  caffeinate -i .venv/bin/python run.py --config audio/configs/shd_supernet_pilot.json --phase all")
