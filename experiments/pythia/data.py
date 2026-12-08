"""Pythia activation extraction and deterministic FOND data streams."""

import pathlib

import numpy as np
import torch

from experiments.pythia.spec import (
    CONTEXT_LENGTH,
    HOOKPOINT,
    INPUT_DIM,
    MAX_EXAMPLES,
    MODEL_NAME,
    MODEL_REVISION,
)

DATA_SEED = 0
ACTIVATION_BUFFER_CONTEXTS = 64


def capture_mlp_activations(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    hookpoint: str = HOOKPOINT,
) -> torch.Tensor:
    """Capture the same module output and flattening used by Sparsify."""
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, tuple) else output)

    handle = model.get_submodule(hookpoint).register_forward_hook(hook)
    try:
        with torch.inference_mode():
            model(input_ids=input_ids)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError(f"Expected one output from hook {hookpoint!r}, got {len(captured)}.")
    activations = captured[0]
    if activations.ndim != 3:
        raise ValueError(
            f"Hook output must have shape [batch, tokens, features], got "
            f"{tuple(activations.shape)}."
        )
    return activations.flatten(0, 1)


class PythiaActivationSource:
    """Lazy Pythia hook source over the pinned preshuffled token mmap."""

    def __init__(
        self,
        path: str | pathlib.Path,
        device: str | torch.device,
        max_examples: int = MAX_EXAMPLES,
        model_name: str = MODEL_NAME,
        model_revision: str = MODEL_REVISION,
        hookpoint: str = HOOKPOINT,
        context_length: int = CONTEXT_LENGTH,
        input_dim: int = INPUT_DIM,
        model: torch.nn.Module = None,
    ):
        self.path = pathlib.Path(path).expanduser().resolve()
        self.device = torch.device(device)
        self.max_examples = int(max_examples)
        self.model_name = model_name
        self.model_revision = model_revision
        self.hookpoint = hookpoint
        self.context_length = int(context_length)
        self.input_dim = int(input_dim)
        if self.max_examples < 1:
            raise ValueError("max_examples must be positive.")
        required_values = self.max_examples * self.context_length
        available_values = self.path.stat().st_size // np.dtype(np.uint16).itemsize
        if available_values < required_values:
            raise ValueError(
                f"Token mmap contains {available_values} values but this run needs "
                f"{required_values}."
            )
        self.tokens = np.memmap(
            self.path,
            mode="r",
            dtype=np.uint16,
            shape=(self.max_examples, self.context_length),
        )
        self.model = model
        self._cached_context = None
        self._cached_activations = None

    @property
    def num_tokens(self) -> int:
        return self.max_examples * self.context_length

    def _get_model(self):
        if self.model is None:
            try:
                from transformers import AutoModel
            except ImportError as error:
                raise RuntimeError(
                    "Install BeFOND[pythia] to extract Pythia activations."
                ) from error
            dtype = (
                torch.bfloat16
                if self.device.type == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float32
            )
            self.model = AutoModel.from_pretrained(
                self.model_name,
                revision=self.model_revision,
                torch_dtype=dtype,
            )
        self.model = self.model.to(self.device).eval()
        return self.model

    def _context_activations(self, context_index: int) -> torch.Tensor:
        context_index = int(context_index)
        if context_index == self._cached_context:
            return self._cached_activations
        tokens = np.array(self.tokens[context_index], dtype=np.int64, copy=True)
        input_ids = torch.from_numpy(tokens)[None].to(self.device)
        activations = capture_mlp_activations(
            model=self._get_model(),
            input_ids=input_ids,
            hookpoint=self.hookpoint,
        )
        if activations.shape != (self.context_length, self.input_dim):
            raise ValueError(
                f"Expected activations with shape "
                f"{(self.context_length, self.input_dim)}, got "
                f"{tuple(activations.shape)}."
            )
        activations = activations.detach().to(dtype=torch.float32, copy=True)

        self._cached_context = context_index
        self._cached_activations = activations
        return activations

    def read(self, start: int, count: int) -> torch.Tensor:
        start, count = int(start), int(count)
        if start < 0 or count < 1 or start + count > self.num_tokens:
            raise ValueError(
                f"Invalid activation span start={start}, count={count}, "
                f"num_tokens={self.num_tokens}."
            )
        pieces = []
        stop = start + count
        while start < stop:
            context_index, token_index = divmod(start, self.context_length)
            n = min(stop - start, self.context_length - token_index)
            pieces.append(self._context_activations(context_index)[token_index : token_index + n])
            start += n
        return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


class ActivationBatches:
    """Shuffle contiguous blocks deterministically and reserve the final context."""

    def __init__(self, source, buffer_contexts=64):
        if source.max_examples < 2 or buffer_contexts < 1:
            raise ValueError("need two contexts and a positive shuffle buffer")
        self.source = source
        self.count = source.num_tokens - source.context_length
        self.block_size = buffer_contexts * source.context_length
        self.block = self.values = None

    def sample(self, size, step):
        if not 1 <= size <= self.count:
            raise ValueError("training batch must fit the training stream")
        start = step % (self.count // size) * size
        pieces = []
        while size:
            block, offset = divmod(start, self.block_size)
            if block != self.block:
                first = block * self.block_size
                raw = self.source.read(first, min(self.count - first, self.block_size))
                order = np.random.default_rng([DATA_SEED, block]).permutation(len(raw))
                self.values = raw[torch.as_tensor(order, device=raw.device)]
                self.block = block
            take = min(size, len(self.values) - offset)
            pieces.append(self.values[offset : offset + take])
            start += take
            size -= take
        return torch.cat(pieces) if len(pieces) > 1 else pieces[0]
