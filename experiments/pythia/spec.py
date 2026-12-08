import dataclasses
import math

PAPER_ID = "EjInprGpk9"
SPARSIFY_COMMIT = "da0e08042708e5def826d02d5c3a40ada8fafc94"
ANALYSIS_COMMIT = "0c9eb5ec503b3e861bfac9e7f27e18d0d44397e7"
MODEL_NAME = "EleutherAI/pythia-160m"
MODEL_REVISION = "50f5173d932e8e61f858120bcb800b97af589f46"
DATASET_KEY = "Pythia160M-MLP6"
DATASET_NAME = "EleutherAI/pile-standard-pythia-preshuffled"
DATASET_REVISION = "bac79b6820adb34e451f9a02cc1dc7cd920febf0"
DATASET_SHARD = "document-00000-of-00020.bin"
DATASET_URL = (
    f"https://huggingface.co/datasets/{DATASET_NAME}/resolve/"
    f"{DATASET_REVISION}/{DATASET_SHARD}?download=true"
)
DEFAULT_TOKEN_DATA_PATH = "data/pythia/first_4m_ctx2049.bin"
DEFAULT_HELDOUT_TOKEN_DATA_PATH = "data/pythia/heldout_after_4m_64_ctx2049.bin"
HOOKPOINT = "layers.6.mlp"
INPUT_DIM = 768
NUM_LATENTS = 32_768
K_ACTIVE = 32
CONTEXT_LENGTH = 2_049
MAX_EXAMPLES = 4_000_000
HELDOUT_START_EXAMPLE = MAX_EXAMPLES
HELDOUT_EXAMPLES = 64
PAPER_INTERPRETED_GLOBAL_BATCH_SIZE = 32
RELEASED_SEED2_GLOBAL_BATCH_SIZE = 64
BASE_SAE_REPOSITORY = "EleutherAI/sae-pythia-160m-32k"
BASE_SAE_REVISION = "2046768ae0c8cb69a2e8ed64f2eafb9f8c5fa294"
SEED2_SAE_REPOSITORY = "EleutherAI/sae_overlap"
SEED2_SAE_REVISION = "c383958e8bc68440caa68332edacd11a5b408906"
SEED2_SAE_PREFIX = "k32-sae-mlp-32k-seed2"

PROTOCOL_GLOBAL_BATCH_SIZE = {
    "paper": PAPER_INTERPRETED_GLOBAL_BATCH_SIZE,
    "released_seed2": RELEASED_SEED2_GLOBAL_BATCH_SIZE,
}


@dataclasses.dataclass(frozen=True)
class CanonicalSAERun:
    """Resolved configuration for the canonical Pythia overlap SAE."""

    protocol: str = "paper"
    model: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    hookpoint: str = HOOKPOINT
    input_dim: int = INPUT_DIM
    num_latents: int = NUM_LATENTS
    k_active: int = K_ACTIVE
    context_length: int = CONTEXT_LENGTH
    max_examples: int = MAX_EXAMPLES
    global_batch_size: int | None = None
    init_seed: int = 0

    def __post_init__(self):
        if self.protocol not in PROTOCOL_GLOBAL_BATCH_SIZE:
            raise ValueError(
                f"Unknown protocol {self.protocol!r}; choose from "
                f"{tuple(PROTOCOL_GLOBAL_BATCH_SIZE)}."
            )
        for name in (
            "input_dim",
            "num_latents",
            "k_active",
            "context_length",
            "max_examples",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        if self.k_active > self.num_latents:
            raise ValueError("k_active cannot exceed num_latents.")
        if self.init_seed < 0:
            raise ValueError("init_seed must be nonnegative.")
        if self.global_batch_size is None:
            object.__setattr__(
                self,
                "global_batch_size",
                PROTOCOL_GLOBAL_BATCH_SIZE[self.protocol],
            )
        if int(self.global_batch_size) <= 0:
            raise ValueError("global_batch_size must be positive.")

    @property
    def stored_tokens(self) -> int:
        return self.max_examples * self.context_length

    @property
    def required_data_bytes(self) -> int:
        return 2 * self.stored_tokens

    @property
    def learning_rate(self) -> float:
        return 2e-4 / math.sqrt(self.num_latents / 2**14)

    @property
    def optimizer_steps(self) -> int:
        return self.max_examples // int(self.global_batch_size)

    def local_batch_size(self, world_size: int) -> int:
        world_size = int(world_size)
        if world_size <= 0:
            raise ValueError("world_size must be positive.")
        if int(self.global_batch_size) % world_size:
            raise ValueError(
                f"global batch {self.global_batch_size} is not divisible by "
                f"world size {world_size}."
            )
        if self.max_examples % int(self.global_batch_size):
            raise ValueError(
                "max_examples must be divisible by global_batch_size for an exact one-pass run."
            )
        return int(self.global_batch_size) // world_size

    def manifest(self, world_size: int) -> dict:
        local_batch_size = self.local_batch_size(world_size)
        return {
            "paper": {
                "openreview_id": PAPER_ID,
                "protocol": self.protocol,
                "provenance_note": (
                    "The accepted paper states batch size 32 without global/per-rank "
                    "semantics; this protocol interprets it as global. The released "
                    "seed-2 checkpoint is consistent with global batch 64 if it used "
                    "eight ranks."
                ),
            },
            "code": {
                "repository": "https://github.com/EleutherAI/sparsify",
                "commit": SPARSIFY_COMMIT,
                "provenance_note": (
                    "This is the best-matching public historical commit for the "
                    "released seed-2 config schema; the release did not record a commit."
                ),
            },
            "model": {
                "name": self.model,
                "revision": self.model_revision,
                "hookpoint": self.hookpoint,
                "input_dim": self.input_dim,
                "dtype": "bfloat16 when supported",
            },
            "data": {
                "repository": DATASET_NAME,
                "revision": DATASET_REVISION,
                "shard": DATASET_SHARD,
                "dtype": "uint16",
                "context_length": self.context_length,
                "max_examples": self.max_examples,
                "stored_tokens": self.stored_tokens,
                "required_prefix_bytes": self.required_data_bytes,
                "shuffle": False,
                "distributed_sharding": "contiguous numpy.array_split per rank",
            },
            "sae": {
                "architecture": "TopK",
                "training_scope": "single declared hookpoint",
                "scope_note": (
                    "The released run trained all 12 MLP hookpoints. A one-hook run "
                    "has independent losses and parameters but is not RNG-initialization "
                    "equivalent to the sequential all-layer construction."
                ),
                "num_latents": self.num_latents,
                "k": self.k_active,
                "normalize_decoder": True,
                "multi_topk": False,
                "skip_connection": False,
                "auxk_alpha": 0.0,
                "dead_feature_threshold": 10_000_000,
            },
            "optimization": {
                "optimizer": "resolved by the launcher",
                "optimizer_provenance": (
                    "The released optimizer state contains quantized byte moments and "
                    "absmax blocks, identifying bitsandbytes Adam8bit. Its package "
                    "version was not recorded."
                ),
                "learning_rate": self.learning_rate,
                "warmup_steps": 1_000,
                "schedule": "linear decay to zero",
                "gradient_clip": 1.0,
                "global_batch_size_sequences": int(self.global_batch_size),
                "world_size": int(world_size),
                "local_batch_size_sequences": local_batch_size,
                "optimizer_steps": self.optimizer_steps,
                "init_seed": self.init_seed,
            },
        }
