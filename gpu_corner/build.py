#!/usr/bin/env python
"""Build gpu_corner.cu: quench audit (cubin, spill check) + host binary build, prints ptxas table + provenance."""
import sys, subprocess, json
from pathlib import Path
import quench
here = Path(__file__).resolve().parent
src = here / "gpu_corner.cu"
arch = quench.detect_sm_arch()
print("quench metadata:", json.dumps(quench.get_metadata()), "arch:", arch)
res = quench.compile_and_audit_cu(src, arch=arch)
bad = 0
print("%-60s %5s %7s %7s" % ("kernel", "regs", "spill_st", "spill_ld"))
for name, d in res.items():
    print("%-60s" % name[:60], {k: d[k] for k in ("sass_ops","local_spill_ops","zero_sfu_pass") if k in d})
out = here / "gpu_corner"
cmd = ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "-Xcompiler", "-fopenmp,-O3", "-Xptxas", "-v", str(src), "-o", str(out)]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stderr)
parsed = quench.parse_ptxas_log(r.stderr)
for n, d in parsed.items():
    print("PTXAS", n[:70], d)
    if d.get("spill_stores", d.get("spill_store_bytes", 0)) or d.get("spill_loads", d.get("spill_load_bytes", 0)): bad += 1
sys.exit(r.returncode or (1 if bad else 0))
