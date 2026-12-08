"""Run the published checkpoint trajectory, final suite, depth and sparsity sweeps."""

import argparse
from filelock import FileLock, Timeout
import json
import subprocess
import sys
from pathlib import Path

from befond.config import load_config
from befond.data.files import sha256_file
from befond.evaluation.protocol import _save_json


def evaluation_jobs(final):
    trajectory = ("diagnostics", "sae_probes", "ravel")
    yield "trajectory", 10, None, 512, trajectory
    if final:
        yield "final", 10, None, 32000, ("diagnostics", "core", "absorption", "scr", "tpp")
        for steps in (1, 2, 5, 20, 50, 100):
            yield f"depth-{steps}", steps, None, 512, trajectory
        for target in (200, 400, 600, 800):
            yield f"l0-{target}", 10, target, 512, ("diagnostics", "core", "sae_probes", "ravel")


def run(args):
    config_file = args.config or args.run / "config.json"
    config = load_config(config_file)
    total, interval = config["train"]["train_steps"], config["train"]["chkpt_freq"]
    expected = sorted({total, *(range(interval, total, interval) if interval else [])})
    for step in args.steps or expected:
        if step not in expected:
            raise ValueError(f"Step {step} is outside this run's checkpoint schedule.")
        checkpoint = args.run / "checkpoints" / f"checkpoint-{step:08d}.pt"
        if not args.plan and not checkpoint.is_file():
            raise FileNotFoundError(f"Missing retained step checkpoint: {checkpoint}")
        digest = None if args.plan else sha256_file(checkpoint)
        for name, depth, target, prompts, evals in evaluation_jobs(step == total):
            output = args.run / "evaluations" / f"step-{step:08d}" / name
            command = [sys.executable, "-m", "experiments.gemma.evaluate", str(checkpoint),
                       "--config", str(config_file), "--device", args.device,
                       "--cache", str(args.cache), "--output", str(output), "--steps", str(depth),
                       "--diagnostic-prompts", str(prompts), "--evals", *evals]
            if args.data_dir is not None:
                command += ["--data-dir", str(args.data_dir)]
            if args.wandb_source:
                command += ["--wandb-source", args.wandb_source]
            if target is not None:
                command += ["--target-l0", str(target)]
            if args.plan:
                print(f"step {step}, {name}: T={depth}, {', '.join(evals)}")
                continue
            output.mkdir(parents=True, exist_ok=True)
            specification = dict(checkpoint_sha256=digest, config_sha256=sha256_file(config_file),
                                 depth=depth, target_l0=target, diagnostic_prompts=prompts, evals=list(evals))
            lock = FileLock(output / "job.lock")
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                completion = output / "complete.json"
                if completion.exists():
                    previous = json.loads(completion.read_text())
                    if previous["specification"] != specification:
                        raise ValueError(f"Completed job has a different recipe: {output}")
                    if all((output / path).is_file() and sha256_file(output / path) == sha
                           for path, sha in previous["files"].items()):
                        if args.wandb_source:
                            subprocess.run(command, check=True)
                        continue
                    raise ValueError(f"Completed evaluation files failed verification: {output}")
                subprocess.run(command, check=True)
                paths = [output / f"{family}.json" for family in evals]
                paths.extend((output / "evaluation_config.json", output / "diagnostics" / "activity.pt"))
                _save_json(completion, dict(specification=specification,
                           files={p.relative_to(output).as_posix(): sha256_file(p) for p in paths}))
            finally:
                lock.release()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training output with retained step checkpoints")
    parser.add_argument("--config", type=Path, help="Defaults to the saved run configuration")
    parser.add_argument("--steps", nargs="+", type=int, help="Subset of checkpoint update numbers")
    parser.add_argument("--cache", type=Path, default=Path("data/gemma/evaluation"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--wandb-source", help="Training run path to associate with Explorer summaries")
    parser.add_argument("--plan", action="store_true", help="Print the evaluation schedule")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
