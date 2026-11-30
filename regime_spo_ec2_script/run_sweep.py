import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) #lets "python regime_spo_ec2_script/run_sweep.py" import src.* and regime_spo_ec2_script.* from the repo root

from regime_spo_ec2_script.configs import CHECKPOINT_ROOT, COARSE_AXES, SMOKE_AXES, TARGETED_AXES
from regime_spo_ec2_script.regime_spo_sweep import load_sweep_inputs, sweep_regime_spo

AXES_OF_STAGES = {"smoke": SMOKE_AXES, "coarse": COARSE_AXES, "targeted": TARGETED_AXES} #each stage checkpoints to CHECKPOINT_ROOT/<stage>

def log(message:str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)

def run_stage(name:str, axes:dict, inputs:dict) -> None:
    """Backtest every permutation of one stage into the checkpoints in CHECKPOINT_ROOT/name. Evaluation is left to the notebook, which loads the checkpoints."""
    log(f"{name}: starting, axes {axes}")
    start = time.time()
    grid, _ = sweep_regime_spo(axes, inputs, os.path.join(CHECKPOINT_ROOT, name))
    log(f"{name}: swept {len(grid)} permutations in {(time.time() - start) / 60:.1f} min")

def main() -> None:
    parser = argparse.ArgumentParser(description="Checkpointed Regime SPO+ parameter sweep. Run from the repo root.")
    parser.add_argument("--stage", choices=list(AXES_OF_STAGES), default="coarse", help="smoke: SMOKE_AXES, to check the setup. coarse: COARSE_AXES. targeted: TARGETED_AXES. All of them, and the worker count (N_JOBS), are set in configs.py.")
    args = parser.parse_args()

    log("loading inputs")
    inputs = load_sweep_inputs()
    run_stage(args.stage, AXES_OF_STAGES[args.stage], inputs)
    log("done")

if __name__ == "__main__":
    main()
