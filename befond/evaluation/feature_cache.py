"""Task-local, lossless caches for frozen inference; never persist BeFOND codes."""

from contextlib import contextmanager
import hashlib
import pathlib
import shutil
import tempfile
from unittest.mock import patch

import torch


def tensor_key(value):
	value = value.detach().cpu().contiguous()
	digest = hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
	return str(value.dtype), tuple(value.shape), digest


class TensorStore:
	"""Bound resident code memory, spilling the remainder to temporary local disk."""

	_tile_elements = 64 * 1024 ** 2

	def __init__(self, memory_bytes=256 * 1024 ** 2, *, compact=False):
		self.memory_bytes = memory_bytes
		self.compact = compact
		self.memory, self.paths = {}, {}
		self.shapes = {}
		self.resident_bytes = 0
		self.temporary = tempfile.TemporaryDirectory(prefix="befond-saebench-")
		self.serial = 0

	def __enter__(self):
		return self

	def __exit__(self, *_):
		self.memory.clear()
		self.paths.clear()
		self.shapes.clear()
		self.temporary.cleanup()

	def __contains__(self, key):
		return key in self.memory or key in self.paths

	def put(self, key, value):
		if self.compact:
			# Keep the dense tensor on the evaluator GPU. Transfer only the nonzero
			# bit patterns from one tile at a time, including signed zero.
			if value.dtype != torch.float32:
				raise ValueError("Compact feature caching requires FP32 codes.")
			folder = pathlib.Path(self.temporary.name) / str(self.serial)
			self.serial += 1
			folder.mkdir()
			for i, tile in enumerate(value.detach().reshape(-1).split(self._tile_elements)):
				offsets = tile.view(torch.int32).nonzero().flatten()
				torch.save((offsets.to(device="cpu", dtype=torch.int32), tile[offsets].cpu()), folder / f"{i}.pt")
			self.paths[key] = folder
			self.shapes[key] = value.shape
			return
		# Copies are owned by the cache; upstream can mutate returned codes.
		value = value.detach().to(device="cpu", copy=True)
		size = value.numel() * value.element_size()
		if self.resident_bytes + size <= self.memory_bytes:
			self.memory[key] = value
			self.resident_bytes += size
		else:
			path = pathlib.Path(self.temporary.name) / f"{self.serial}.pt"
			self.serial += 1
			torch.save(value, path)
			self.paths[key] = path

	@torch.inference_mode(False)
	@torch.no_grad()
	def get(self, key, device="cpu"):
		if key in self.shapes:
			value = torch.zeros(self.shapes[key], dtype=torch.float32, device=device)
			for i, tile in enumerate(value.view(-1).split(self._tile_elements)):
				offsets, stored = torch.load(self.paths[key] / f"{i}.pt", map_location=device, weights_only=True)
				tile.index_copy_(0, offsets.long(), stored)
			return value
		if key in self.memory:
			return self.memory[key].to(device=device, copy=True)
		return torch.load(self.paths[key], map_location=device, weights_only=True)

	def discard(self, key):
		if key in self.memory:
			value = self.memory.pop(key)
			self.resident_bytes -= value.numel() * value.element_size()
		if key in self.shapes:
			self.shapes.pop(key)
			shutil.rmtree(self.paths.pop(key))
		elif key in self.paths:
			self.paths.pop(key).unlink()


@contextmanager
def cached_encode(adapter, *, compact=False):
	"""Reuse only identical whole batches, without changing inference arithmetic."""
	encode = adapter.encode
	with TensorStore(compact=compact) as cache:
		def memoized(x):
			key = tensor_key(x)
			if key in cache:
				return cache.get(key, adapter.device)
			codes = encode(x)
			cache.put(key, codes)
			return codes
		with patch.object(adapter, "encode", memoized):
			yield
