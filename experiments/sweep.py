"""Schedule a JSON hyperparameter grid on local devices and resume interrupted fits."""

import argparse
from collections import deque
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from befond.config import json_ready, load_config, resolve_config, write_config


def trials(spec_path):
    """Resolve every combination with the training CLI's own config validator."""
    spec = json.loads(spec_path.read_text())
    if set(spec) != {"config", "grid"} or not isinstance(spec["grid"], dict):
        raise ValueError("A sweep needs a config path and a grid of section.key lists.")
    path = spec_path.parent / spec["config"]
    keys, values = list(spec["grid"]), list(spec["grid"].values())
    if not all(isinstance(v, list) and v for v in values):
        raise ValueError("Each grid axis must be a nonempty list.")
    seen = set()
    for combination in itertools.product(*values):
        overrides = [f"{key}={json.dumps(value, allow_nan=False)}"
                     for key, value in zip(keys, combination, strict=True)]
        config = json_ready(load_config(path, overrides))
        # Preserve trial directory names generated before the fixed moment-mode key was retired.
        identity = {**config, "train": {**config["train"], "ngd_moment_mode": "current"}}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()[:20]
        if key in seen:
            raise ValueError("Two trials resolve to the same configuration.")
        seen.add(key)
        yield key, config


def artifacts_complete(folder, config):
    """Check that the exported bundle belongs to this exact recipe and stopping step."""
    metadata = folder / "pretrained" / "metadata.json"
    if not metadata.is_file() or not all((folder / f).is_file() for f in
            ("checkpoint.pt", "pretrained/model.pt", "pretrained/config.json")):
        return False
    try:
        saved = json.loads(metadata.read_text())
        if json_ready(resolve_config(saved["config"])) != config:
            return False
    except (KeyError, TypeError, ValueError):
        return False
    train = config["train"]
    expected = min(train["train_steps"], train["stop_after_updates"] or train["train_steps"])
    return (saved.get("step") == expected and
            (not saved.get("normalization_file") or
             (folder / "pretrained" / saved["normalization_file"]).is_file()))


def available(device, min_free_gib):
    if device == "cpu":
        return True
    import torch
    return torch.cuda.mem_get_info(device)[0] >= min_free_gib * (1024 ** 3)


def launch(folder, config, device, lock_fd):
    folder.mkdir(parents=True, exist_ok=True)
    recipe = folder / "recipe.json"
    if recipe.exists():
        if json_ready(load_config(recipe)) != config:
            raise ValueError(f"Saved recipe differs in {folder}.")
    else:
        write_config(recipe, config)
    command = [sys.executable, "-m", "befond.training", "--config", str(recipe),
               "--device", device, "--output", str(folder)]
    checkpoint = folder / "checkpoint.pt"
    if checkpoint.is_file():
        command += ["--resume", str(checkpoint)]
    env = os.environ.copy()
    if config["logging"].get("wandb"):
        identity = folder / "wandb-run-id"
        if not identity.exists():
            identity.write_text(uuid.uuid4().hex[:12])
        env.update(WANDB_RUN_ID=identity.read_text().strip(), WANDB_RESUME="allow")
    with (folder / "train.log").open("ab") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                pass_fds=(lock_fd,))


def run(queue, devices, root, min_free_gib, wait_seconds):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    failed = []
    active = {}
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A sweep or training worker is still active in {root}.") from error
        pending = deque((root / key, config) for key, config in queue
                        if not artifacts_complete(root / key, config))
        try:
            while pending or active:
                for device in devices:
                    if device in active:
                        proc, folder, config = active[device]
                        if proc.poll() is None:
                            continue
                        if proc.returncode or not artifacts_complete(folder, config):
                            failed.append(str(folder))
                        del active[device]
                    if pending and available(device, min_free_gib):
                        folder, config = pending.popleft()
                        print(f"{device}  {folder}", flush=True)
                        active[device] = launch(folder, config, device, lock.fileno()), folder, config
                if pending or active:
                    time.sleep(wait_seconds)
        finally:
            for proc, _, _ in active.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc, _, _ in active.values():
                proc.wait()
    if failed:
        raise RuntimeError("Failed trials (see train.log): " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--output", type=Path, default=Path("outputs/sweeps"))
    parser.add_argument("--devices", nargs="+", default=["cpu"], metavar="DEVICE")
    parser.add_argument("--min-free-gib", type=float, default=0.)
    parser.add_argument("--poll-seconds", type=float, default=5.)
    parser.add_argument("--list", action="store_true", help="Print trial keys and configurations")
    args = parser.parse_args()
    tasks = list(trials(args.spec))
    if args.list:
        print(json.dumps(dict(tasks), indent=2, allow_nan=False))
        return
    import torch
    devices = []
    for name in args.devices:
        device = torch.device(name)
        if device.type == "cuda" and torch.cuda.is_available():
            index = device.index if device.index is not None else torch.cuda.current_device()
            if index >= torch.cuda.device_count():
                parser.error(f"CUDA device unavailable: {name}")
            device = torch.device("cuda", index)
        elif name != "cpu":
            parser.error(f"Supply cpu or an available cuda:N device, got {name}")
        devices.append(str(device))
    if len(set(devices)) != len(devices):
        parser.error("Each device can appear only once.")
    if not math.isfinite(args.min_free_gib) or args.min_free_gib < 0:
        parser.error("--min-free-gib requires a finite nonnegative value.")
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds requires a finite positive value.")
    for device in devices:
        if device != "cpu" and args.min_free_gib * 1024 ** 3 > torch.cuda.get_device_properties(device).total_memory:
            parser.error(f"--min-free-gib exceeds the capacity of {device}.")
    run(tasks, devices, args.output.resolve(), args.min_free_gib, args.poll_seconds)


if __name__ == "__main__":
    main()
