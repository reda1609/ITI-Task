"""Reproduce everything from data/:  python -m src.run_all"""
import subprocess
import sys

STEPS = ["audit", "calibrate", "transfer", "evaluate", "train", "predict", "report"]

for step in STEPS:
    print(f"=== {step} ===", flush=True)
    subprocess.run([sys.executable, "-m", f"src.{step}"], check=True)
