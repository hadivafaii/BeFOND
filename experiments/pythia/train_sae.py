import argparse
import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import pathlib
import sys

import torch

from befond.training import wandb_project_dir
from experiments.pythia.provenance import (
    load_token_data_manifest,
    validate_token_data_file,
)
from experiments.pythia.spec import (
    CONTEXT_LENGTH,
    DATASET_KEY,
    DEFAULT_TOKEN_DATA_PATH,
    HOOKPOINT,
    K_ACTIVE,
    MAX_EXAMPLES,
    MODEL_NAME,
    MODEL_REVISION,
    NUM_LATENTS,
    PROTOCOL_GLOBAL_BATCH_SIZE,
    SPARSIFY_COMMIT,
    CanonicalSAERun,
)

WANDB_ENTITY = os.environ.get("WANDB_ENTITY")
WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "BeFOND-Pythia")


def _dependency_error() -> RuntimeError:
    return RuntimeError(
        "The paper reproduction dependencies are missing. Install "
        "experiments/pythia/requirements-sparsify.txt in the runtime environment."
    )


def _rank_info() -> tuple[int, int, bool]:
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None:
        return 0, 1, False
    return int(local_rank), int(os.environ["WORLD_SIZE"]), True


def _check_optimizer(required: str) -> str:
    try:
        from bitsandbytes.optim import Adam8bit

        assert Adam8bit is not None
        resolved = "adam8bit"
    except ImportError:
        resolved = "torch_adam"
    if resolved != required:
        raise RuntimeError(
            f"Historical trainer would select {resolved!r}, but this run requires "
            f"{required!r}. Use an isolated environment with the corresponding "
            "bitsandbytes installation state."
        )
    return resolved


def _runtime_versions() -> dict:
    packages = {}
    for name in (
        "sae",
        "transformers",
        "accelerate",
        "safetensors",
        "numpy",
        "datasets",
        "huggingface-hub",
        "natsort",
    ):
        packages[name] = importlib.metadata.version(name)
    if importlib.util.find_spec("bitsandbytes") is not None:
        packages["bitsandbytes"] = importlib.metadata.version("bitsandbytes")
    if importlib.util.find_spec("wandb") is not None:
        packages["wandb"] = importlib.metadata.version("wandb")
    return {
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "packages": packages,
    }


def _validate_resume_manifest(existing: dict, current: dict) -> None:
    for section in ("paper", "code", "model", "data", "sae", "optimization"):
        if existing.get(section) != current.get(section):
            raise ValueError(f"Resume manifest does not match the requested {section} settings.")
    for field in (
        "data_path",
        "historical_package",
        "required_optimizer",
        "resolved_optimizer",
        "versions",
    ):
        if existing.get("runtime", {}).get(field) != current["runtime"].get(field):
            raise ValueError(f"Resume manifest runtime field {field!r} does not match.")


def _fix_historical_periodic_checkpoint_cursor(trainer, optimizer_steps: int):
    """Make periodic state.pt cursors count the update already applied."""
    original_save = trainer.save

    def save():
        periodic = trainer.global_step < int(optimizer_steps)
        if periodic:
            trainer.global_step += 1
        try:
            return original_save()
        finally:
            if periodic:
                trainer.global_step -= 1

    trainer.save = save


def _init_wandb_run(config, manifest: dict, output_dir: pathlib.Path):
    """Route the pinned trainer's module-level logs to the shared SAE project."""
    import wandb

    wandb_dir = wandb_project_dir(WANDB_PROJECT) / "sae_overlap" / output_dir.name
    wandb_dir.mkdir(parents=True, exist_ok=True)
    logged_config = dataclasses.asdict(config)
    logged_config.update(
        {
            "dataset": DATASET_KEY,
            "seed": manifest.get("optimization", {}).get("init_seed"),
            "mechinterp/method": "topk_sae",
            "mechinterp/reproduction_manifest": manifest,
        }
    )
    run = wandb.init(
        entity=WANDB_ENTITY,
        project=WANDB_PROJECT,
        name=str(output_dir),
        config=logged_config,
        dir=str(wandb_dir),
        save_code=False,
    )
    return run


def _finish_wandb_run(run, exit_code: int):
    if run is None:
        return
    try:
        run.finish(exit_code=int(exit_code))
    except TypeError:
        run.finish()


def resolved_manifest(args, world_size: int) -> tuple[CanonicalSAERun, dict]:
    run = CanonicalSAERun(
        protocol=args.protocol,
        model=args.model,
        model_revision=args.model_revision,
        hookpoint=args.hookpoint,
        num_latents=args.num_latents,
        k_active=args.k_active,
        context_length=args.context_length,
        max_examples=args.max_examples,
        global_batch_size=args.global_batch_size,
        init_seed=args.init_seed,
    )
    manifest = run.manifest(world_size=world_size)
    manifest["optimization"]["optimizer"] = args.require_optimizer
    manifest["optimization"]["warmup_steps"] = args.warmup_steps
    manifest["optimization"]["save_every_steps"] = args.save_every
    manifest["optimization"]["checkpoint_cursor_semantics"] = "completed_optimizer_updates"
    manifest["runtime"] = {
        "data_path": str(pathlib.Path(args.data).expanduser().resolve()),
        "output_dir": str(pathlib.Path(args.output_dir).expanduser().resolve()),
        "resume": bool(args.resume),
        "wandb": bool(args.wandb),
        "wandb_entity": WANDB_ENTITY,
        "wandb_project": WANDB_PROJECT,
        "historical_package": f"sae@{SPARSIFY_COMMIT}",
        "required_optimizer": args.require_optimizer,
    }
    return run, manifest


def run_training(args):
    local_rank, world_size, distributed = _rank_info()
    run, manifest = resolved_manifest(args, world_size=world_size)
    data_path = pathlib.Path(args.data).expanduser().resolve()
    output_dir = pathlib.Path(args.output_dir).expanduser().resolve()
    if not torch.cuda.is_available():
        raise RuntimeError("The historical paper trainer requires CUDA.")
    if distributed:
        global_rank = int(os.environ["RANK"])
        local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", world_size))
        if global_rank != local_rank or local_world_size != world_size:
            raise RuntimeError(
                "The historical SAE launcher supports one node only; use the "
                "documented --standalone torchrun command."
            )
        import torch.distributed as dist

        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
    else:
        torch.cuda.set_device(args.device)
        local_rank = int(args.device)

    if distributed:
        payload = [None]
        if local_rank == 0:
            try:
                validate_token_data_file(data_path, run)
                data_manifest = (
                    None if args.allow_unverified_data else load_token_data_manifest(data_path, run)
                )
                payload[0] = {"manifest": data_manifest, "error": None}
            except Exception as error:
                payload[0] = {
                    "manifest": None,
                    "error": f"{type(error).__name__}: {error}",
                }
        dist.broadcast_object_list(payload, src=0)
        if payload[0]["error"] is not None:
            dist.destroy_process_group()
            raise RuntimeError(payload[0]["error"])
        manifest["data"]["prepared_prefix_manifest"] = payload[0]["manifest"]
    else:
        validate_token_data_file(data_path, run)
        manifest["data"]["prepared_prefix_manifest"] = (
            None if args.allow_unverified_data else load_token_data_manifest(data_path, run)
        )
    if output_dir.exists() and not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")
    if output_dir.exists() and any(output_dir.iterdir()) and not args.resume:
        raise FileExistsError(
            f"Output directory is not empty; pass --resume or choose a new path: {output_dir}"
        )
    if args.resume:
        required = [
            output_dir / "reproduction_manifest.json",
            output_dir / "state.pt",
            output_dir / "optimizer.pt",
            output_dir / "lr_scheduler.pt",
            output_dir / run.hookpoint / "sae.safetensors",
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Resume directory is incomplete; missing: " + ", ".join(missing)
            )

    try:
        from sae import SaeConfig, SaeTrainer, TrainConfig
        from sae.data import MemmapDataset
        from transformers import AutoModel
    except ImportError as error:
        raise _dependency_error() from error
    if args.wandb:
        try:
            import wandb

            assert wandb is not None
        except ImportError as error:
            raise RuntimeError(
                "W&B logging requires the pinned wandb package from "
                "experiments/pythia/requirements-sparsify.txt. Use --no_wandb to disable it."
            ) from error
    manifest["runtime"]["resolved_optimizer"] = _check_optimizer(args.require_optimizer)
    manifest["runtime"]["versions"] = _runtime_versions()
    if args.resume:
        with open(output_dir / "reproduction_manifest.json") as file:
            _validate_resume_manifest(json.load(file), manifest)

    def load_artifacts():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else "auto"
        model = AutoModel.from_pretrained(
            run.model,
            revision=run.model_revision,
            device_map={"": f"cuda:{local_rank}"},
            torch_dtype=dtype,
        )
        dataset = MemmapDataset(
            str(data_path),
            run.context_length,
            run.max_examples,
        )
        return model, dataset

    if not distributed or local_rank == 0:
        model, dataset = load_artifacts()
    if distributed:
        dist.barrier()
        if local_rank != 0:
            model, dataset = load_artifacts()
        dataset = dataset.shard(world_size, local_rank)

    # The public launches did not record initialization seeds. We set it
    # explicitly so new runs differ only in this declared field.
    torch.manual_seed(run.init_seed)
    torch.cuda.manual_seed(run.init_seed)
    config = TrainConfig(
        sae=SaeConfig(
            expansion_factor=32,
            normalize_decoder=True,
            num_latents=run.num_latents,
            k=run.k_active,
            multi_topk=False,
            skip_connection=False,
        ),
        batch_size=run.local_batch_size(world_size),
        grad_acc_steps=1,
        micro_acc_steps=1,
        lr=None,
        lr_warmup_steps=args.warmup_steps,
        auxk_alpha=0.0,
        dead_feature_threshold=10_000_000,
        hookpoints=[run.hookpoint],
        layers=[],
        layer_stride=1,
        transcode=False,
        distribute_modules=False,
        save_every=args.save_every,
        log_to_wandb=args.wandb,
        run_name=str(output_dir),
        wandb_log_frequency=args.wandb_log_frequency,
    )
    if local_rank == 0 and not args.resume:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "reproduction_manifest.json", "w") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
    if distributed:
        dist.barrier()
    trainer = SaeTrainer(config, dataset, model)
    _fix_historical_periodic_checkpoint_cursor(trainer, optimizer_steps=run.optimizer_steps)
    wandb_run = None
    succeeded = False
    try:
        if args.resume:
            trainer.load_state(str(output_dir))
        wandb_run = (
            _init_wandb_run(config, manifest, output_dir)
            if args.wandb and (not distributed or local_rank == 0)
            else None
        )
        # Pinned W&B reuses this active run when the historical trainer calls
        # wandb.init(project="sae"), preserving its training implementation.
        trainer.fit()
        succeeded = True
    finally:
        try:
            _finish_wandb_run(wandb_run, exit_code=0 if succeeded else 1)
        finally:
            if distributed and dist.is_initialized():
                dist.destroy_process_group()
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the canonical Pythia-160M TopK SAE using the pinned historical EleutherAI trainer."
        )
    )
    parser.add_argument("--data", default=DEFAULT_TOKEN_DATA_PATH)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--protocol", choices=tuple(PROTOCOL_GLOBAL_BATCH_SIZE), default="paper")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--model_revision", default=MODEL_REVISION)
    parser.add_argument("--hookpoint", default=HOOKPOINT)
    parser.add_argument("--num_latents", type=int, default=NUM_LATENTS)
    parser.add_argument("--k_active", type=int, default=K_ACTIVE)
    parser.add_argument("--context_length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--max_examples", type=int, default=MAX_EXAMPLES)
    parser.add_argument("--global_batch_size", type=int)
    parser.add_argument("--init_seed", type=int, default=0)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--save_every", type=int, default=1000)
    parser.add_argument("--wandb_log_frequency", type=int, default=1)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--require_optimizer",
        choices=("torch_adam", "adam8bit"),
        default="adam8bit",
    )
    parser.add_argument("--allow_unverified_data", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument(
        "--dry_run_world_size",
        type=int,
        default=8,
        help="Intended rank count to resolve in a dry-run manifest (default: 8).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help=("Use two contexts per rank, K=128, k=4, local batch=1, and one-step schedules."),
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.smoke:
        smoke_world_size = (
            args.dry_run_world_size if args.dry_run else int(os.environ.get("WORLD_SIZE", "1"))
        )
        args.num_latents = 128
        args.k_active = 4
        args.max_examples = 2 * smoke_world_size
        args.global_batch_size = smoke_world_size
        args.warmup_steps = 1
        args.save_every = 1
        args.wandb = False
    if args.dry_run:
        world_size = args.dry_run_world_size
        _, manifest = resolved_manifest(args, world_size=world_size)
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return manifest
    return run_training(args)


if __name__ == "__main__":
    main()
