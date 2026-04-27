#!/usr/bin/env python
"""
Launch parallel Optuna hyperparameter sweeps, one worker per GPU. Each worker
contributes trials to the shared study identified by OPTUNA_DB_URL +
OPTUNA_STUDY_NAME.
"""
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Run hyperparameter sweeps in parallel across multiple GPUs"
    )
    parser.add_argument("--trials", type=int, required=True, help="Number of trials per GPU")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7",
                        help="Comma-separated list of GPU device IDs to use")
    args = parser.parse_args()

    if not os.getenv("OPTUNA_DB_URL"):
        sys.exit("Error: OPTUNA_DB_URL must be set to your Postgres URL.")

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    script = os.path.abspath(os.path.join(os.path.dirname(__file__), "sweep_worker.py"))

    procs = []
    for gpu in gpu_ids:
        cmd = [sys.executable, script, "--trials", str(args.trials), "--gpu", str(gpu)]
        print(f"Launching GPU {gpu}: {' '.join(cmd)}")
        procs.append(subprocess.Popen(cmd, env=os.environ.copy()))

    for p in procs:
        p.wait()
    print("All sweeps completed.")


if __name__ == "__main__":
    main()