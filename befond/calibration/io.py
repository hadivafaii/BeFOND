"""Local dictionary imports, including Gemma Scope params.npz files."""

import hashlib
from pathlib import Path

import numpy as np
import torch


def load_dictionary(path, *, transpose=False):
    """Read [K, M] atoms and an optional decoder bias without loading an encoder."""
    path = Path(path).expanduser().resolve()
    if path.suffix == '.npy':
        payload = np.load(path, allow_pickle=False)
    elif path.suffix == '.npz':
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files
                if key in ('w_dec', 'W_dec', 'decoder_atoms', 'dictionary', 'b_dec', 'bias')}
    elif path.suffix == '.pt':
        payload = torch.load(path, map_location='cpu', weights_only=True)
    else:
        raise ValueError('Use a .npy matrix, .npz dictionary, or .pt tensor/dictionary artifact.')
    bias = None
    if isinstance(payload, dict):
        key = next((key for key in ('decoder_atoms', 'w_dec', 'W_dec', 'dictionary')
            if key in payload), None)
        if key is None:
            raise ValueError('Dictionary archive requires decoder_atoms, w_dec, W_dec or dictionary.')
        bias = payload.get('b_dec', payload.get('bias'))
        payload = payload[key]
    atoms = torch.as_tensor(payload, dtype=torch.float32)
    if transpose:
        atoms = atoms.T
    if atoms.ndim != 2:
        raise ValueError('Dictionary atoms must be a matrix [K, M]; use --transpose for [M, K].')
    with path.open('rb') as handle:
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return atoms.contiguous(), bias, {'path': str(path), 'sha256': digest.hexdigest(),
        'transposed': transpose}
