"""Compile only for the current host unless --target is supplied."""
import argparse, os, sys, subprocess
from pathlib import Path

os.chdir(Path(__file__).resolve().parent)
p = argparse.ArgumentParser()
p.add_argument("--cc", default=os.getenv("CC","gcc" if os.name=="nt" else "cc"))
p.add_argument("--target", default="native", choices=["native","portable","avx2","avx512","neon"])
a = p.parse_args()
arch = subprocess.check_output([a.cc,"-dumpmachine"], text=True).split("-")[0]
arm = arch in ("arm64","aarch64")
if a.target=="neon" and not arm:
    p.error("NEON requires ARM64")
flags = {"native":["-mcpu=native" if arm else "-march=native"],
         "avx2":["-mavx2","-mfma"], "avx512":["-mavx512f","-mfma"],
         "neon":[], "portable":["-DNW_BASELINE"]}[a.target]
ext = {"darwin":".dylib","win32":".dll"}.get(sys.platform,".so")
Path("build").mkdir(exist_ok=True)
cmd = [a.cc, "-std=c11","-O3","-ffp-contract=fast","-fno-math-errno","-Wall","-Wextra",
       *flags, *([] if os.name=="nt" else ["-fPIC"]),
       "-dynamiclib" if sys.platform=="darwin" else "-shared",
       "src/neuroweave.c","-o","build/neuroweave"+ext,"-lm"]
print(subprocess.list2cmdline(cmd))
subprocess.run(cmd, check=True)
