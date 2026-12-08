from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


class ParamGrid:
    def __init__(self, parameter_dict: Mapping[str, Any]):
        if not parameter_dict:
            raise ValueError("parameter_dict must be non-empty")
        self.param_dict = {str(key): _as_1d_array(val) for key, val in parameter_dict.items()}
        self.param_lengths = tuple(len(vals) for vals in self.param_dict.values())
        self.total_combinations = int(np.prod(self.param_lengths))

    def __len__(self):
        return self.total_combinations

    def __getitem__(self, item: int | str):
        if isinstance(item, str):
            return self.param_dict[item]
        if isinstance(item, (int, np.integer)):
            return self.params_at(int(item))
        raise TypeError(f"unsupported index type: {type(item)}")

    @property
    def keys(self):
        return tuple(self.param_dict)

    @property
    def condition_shape(self):
        return self.param_lengths

    def get_param_vectors(self):
        param_vectors = {}
        for i, (name, values) in enumerate(self.param_dict.items()):
            repeats = (
                int(np.prod(self.param_lengths[i + 1 :])) if i < len(self.param_lengths) - 1 else 1
            )
            tiles = int(np.prod(self.param_lengths[:i])) if i > 0 else 1
            param_vectors[name] = np.tile(np.repeat(values, repeats), tiles)
        return param_vectors

    def params_at(self, flat_index: int):
        coords = np.unravel_index(flat_index, self.param_lengths)
        return {
            name: values[idx].item() if np.asarray(values[idx]).ndim == 0 else values[idx]
            for (name, values), idx in zip(self.param_dict.items(), coords)
        }

    def reshape_axis(self, values, axis: int = 0):
        arr = np.asarray(values)
        axis = _normalize_axis(axis, arr.ndim)
        if arr.shape[axis] != len(self):
            raise ValueError(f"axis {axis} has length {arr.shape[axis]}, expected {len(self)}")
        shape = arr.shape[:axis] + self.condition_shape + arr.shape[axis + 1 :]
        return arr.reshape(shape)


def cartesian_param_vectors(axes: Mapping[str, Sequence[Any]]):
    return ParamGrid(axes).get_param_vectors()


def _as_1d_array(value):
    if isinstance(value, np.ndarray):
        arr = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        arr = np.asarray(list(value))
    else:
        arr = np.asarray([value])
    return arr.reshape(-1)


def _normalize_axis(axis: int, ndim: int):
    if axis < 0:
        axis += ndim
    if not 0 <= axis < ndim:
        raise ValueError(f"axis {axis} out of bounds for ndim {ndim}")
    return axis
