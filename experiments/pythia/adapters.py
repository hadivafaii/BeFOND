"""Model-neutral feature representations and model-specific adapters."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np
import torch

ZERO_NORM_EPS = 1e-12


@dataclass(frozen=True)
class FeatureInference:
    """Deterministic codes and reconstruction for one activation batch."""

    codes: torch.Tensor
    reconstruction: torch.Tensor
    posterior_variance: torch.Tensor | None = None


def _feature_matrix(value, name):
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    value = value.detach()
    if value.ndim > 2:
        value = value.flatten(start_dim=1)
    if value.ndim != 2 or min(value.shape) == 0:
        raise ValueError(f"{name} must have shape [features, dimensions]")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")
    return value


def _feature_vector(value, n_features, name, nonnegative=False):
    if value is None:
        return None
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (n_features,):
        raise ValueError(f"{name} must have shape ({n_features},), got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values")
    if nonnegative and np.any(value < 0):
        raise ValueError(f"{name} must be nonnegative")
    return value


@dataclass(frozen=True)
class FeatureRun:
    """A model-neutral feature dictionary and optional feature statistics."""

    name: str
    decoder: torch.Tensor
    family: str
    encoder: torch.Tensor | None = None
    encoder_kind: str | None = None
    activity: np.ndarray | None = None
    importance: np.ndarray | None = None
    metadata: Mapping = field(default_factory=dict)
    infer: Callable | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if not self.name:
            raise ValueError("name must not be empty")
        if not self.family:
            raise ValueError("family must not be empty")
        decoder = _feature_matrix(self.decoder, "decoder")
        object.__setattr__(self, "decoder", decoder)
        if self.encoder is not None:
            encoder = _feature_matrix(self.encoder, "encoder")
            if encoder.shape != decoder.shape:
                raise ValueError(
                    "encoder and decoder must have the same [features, dimensions] shape"
                )
            object.__setattr__(self, "encoder", encoder)
        object.__setattr__(
            self,
            "activity",
            _feature_vector(self.activity, len(decoder), "activity", nonnegative=True),
        )
        object.__setattr__(
            self,
            "importance",
            _feature_vector(self.importance, len(decoder), "importance", nonnegative=True),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def n_features(self):
        return int(self.decoder.shape[0])

    @property
    def input_dim(self):
        return int(self.decoder.shape[1])

    def with_feature_statistics(self, activity, importance):
        return replace(self, activity=activity, importance=importance)


def _sae_inference_function(sae):
    @torch.inference_mode()
    def infer(x, steps=None):
        x = torch.as_tensor(x, device=sae.device, dtype=sae.dtype)
        code = sae.encode(x)
        dense = torch.zeros(
            len(x),
            sae.num_latents,
            device=sae.device,
            dtype=sae.dtype,
        ).scatter_(-1, code.top_indices, code.top_acts)
        return {
            0: FeatureInference(
                codes=dense,
                reconstruction=sae.decode(code),
            )
        }

    return infer


def feature_run_from_sae(
    sae,
    name: str | None = None,
    activity=None,
    importance=None,
) -> FeatureRun:
    """Adapt a :class:`released_saes.ReleasedSAE` without depending on its loader."""
    seed = getattr(sae, "seed", None)
    metadata = {
        "seed": seed,
        "config": getattr(sae, "config", {}),
        "provenance": getattr(sae, "provenance", {}),
        "paths": getattr(sae, "paths", {}),
    }
    return FeatureRun(
        name=name or (f"SAE seed {seed}" if seed is not None else "SAE"),
        family="SAE",
        decoder=sae.decoder,
        encoder=sae.encoder,
        encoder_kind="learned SAE encoder",
        activity=activity,
        importance=importance,
        metadata=metadata,
        infer=_sae_inference_function(sae),
    )
