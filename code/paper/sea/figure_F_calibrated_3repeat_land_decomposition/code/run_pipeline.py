#!/usr/bin/env python3
"""Run the isolated random-land Bias pipeline."""
from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent

def run(script,*args):subprocess.run([sys.executable,str(HERE/script),*args],cwd=HERE,check=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("pilot","full"),default="pilot");p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto");p.add_argument("--force",action="store_true");a=p.parse_args();force=["--force"] if a.force else []
    run("generate_networks.py",*force);run("build_samples.py","--mode",a.mode,*force);run("train_models.py","--mode",a.mode,"--device",a.device,*force);run("evaluate_bias.py","--mode",a.mode,"--device",a.device,*force);run("compose_and_plot.py","--mode",a.mode);run("validate.py","--mode",a.mode)
if __name__=="__main__":main()
