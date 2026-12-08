import numpy as np

from .param_grid import ParamGrid


def first_harmonic_response(
    spike_train,
    cycle_length: int,
    bin_size_in_seconds: float = 1.0,
):
    if cycle_length <= 0:
        raise ValueError("cycle_length must be positive")
    if bin_size_in_seconds <= 0:
        raise ValueError("bin_size_in_seconds must be positive")
    spike_train = np.asarray(spike_train, dtype=float)
    total_time = spike_train.shape[-1]
    ts = np.arange(total_time)
    t_freq = 1.0 / float(cycle_length)
    coeff = (
        np.sum(
            spike_train * np.exp(-2j * np.pi * t_freq * ts),
            axis=-1,
        )
        / total_time
    )
    amplitude = 2.0 * np.abs(coeff) / float(bin_size_in_seconds)
    phase_degrees = np.degrees(np.angle(coeff))
    return {
        "amplitude": amplitude,
        "phase_degrees": phase_degrees,
        "coefficient": coeff,
    }


def average_repeated_conditions(
    values,
    n_conditions: int,
    n_repeats: int,
    axis: int = 0,
):
    if n_conditions < 1 or n_repeats < 1:
        raise ValueError("n_conditions and n_repeats must be positive")
    values = np.asarray(values)
    axis = _normalize_axis(axis, values.ndim)
    if values.shape[axis] != n_conditions * n_repeats:
        raise ValueError(
            f"axis {axis} has length {values.shape[axis]}, expected {n_conditions * n_repeats}"
        )
    moved = np.moveaxis(values, axis, 0)
    grouped = moved.reshape(n_conditions, n_repeats, *moved.shape[1:])
    return {
        "mean": grouped.mean(axis=1),
        "std": grouped.std(axis=1),
        "grouped": grouped,
    }


def _normalize_axis(axis: int, ndim: int):
    if axis < 0:
        axis += ndim
    if not 0 <= axis < ndim:
        raise ValueError(f"axis {axis} out of bounds for ndim {ndim}")
    return axis


def summarize_contrast_latency(
    f1: np.ndarray,
    mean_response: np.ndarray,
    param_grid: ParamGrid,
    n_frames_per_cycle: int,
    reference_contrast: float = None,
    min_ref_amplitude: float = 0.0,
    responsive_quantile: float = 0.75,
) -> dict:
    contrast_values = np.asarray(param_grid["contrast"], dtype=float)
    s_freq_values = np.asarray(param_grid["s_freq"], dtype=float)
    theta_values = np.asarray(param_grid["theta"], dtype=float)
    if reference_contrast is None:
        reference_contrast = float(np.max(contrast_values))
    ref_contrast_idx = int(np.argmin(np.abs(contrast_values - float(reference_contrast))))
    reference_contrast = float(contrast_values[ref_contrast_idx])

    latent_shape = tuple(f1.shape[1:])
    n_units = int(np.prod(latent_shape))
    condition_shape = param_grid.condition_shape
    f1_grid = f1.reshape((*condition_shape, *latent_shape))
    mean_grid = mean_response.reshape((*condition_shape, *latent_shape))
    amp_grid = np.abs(f1_grid)

    ref_amp_grid = amp_grid[ref_contrast_idx]
    ref_amp_flat = ref_amp_grid.reshape(len(s_freq_values) * len(theta_values), n_units)
    preferred_flat = np.argmax(ref_amp_flat, axis=0)
    preferred_s_freq_index, preferred_theta_index = np.unravel_index(
        preferred_flat,
        (len(s_freq_values), len(theta_values)),
    )

    f1_by_unit = f1_grid.reshape(
        len(contrast_values),
        len(s_freq_values) * len(theta_values),
        n_units,
    )
    mean_by_unit = mean_grid.reshape(
        len(contrast_values),
        len(s_freq_values) * len(theta_values),
        n_units,
    )
    unit_ids = np.arange(n_units)
    selected_f1 = np.stack(
        [f1_by_unit[i, preferred_flat, unit_ids] for i in range(len(contrast_values))], axis=0
    )
    selected_mean = np.stack(
        [mean_by_unit[i, preferred_flat, unit_ids] for i in range(len(contrast_values))], axis=0
    )
    selected_amp = (2.0 * np.abs(selected_f1)).astype(np.float32)

    ref_f1 = selected_f1[ref_contrast_idx]
    ref_amp = selected_amp[ref_contrast_idx]
    relative_phase = np.angle(selected_f1 * np.conj(ref_f1[None, :]))
    latency_shift = (-relative_phase / (2.0 * np.pi) * float(n_frames_per_cycle)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = selected_amp / ref_amp[None, :]

    responsive_mask = _responsive_mask(
        ref_amp=ref_amp,
        min_ref_amplitude=min_ref_amplitude,
        responsive_quantile=responsive_quantile,
    )
    return {
        "reference_contrast": np.asarray([reference_contrast], dtype=np.float32),
        "reference_contrast_index": np.asarray([ref_contrast_idx], dtype=np.int64),
        "preferred_s_freq_index": preferred_s_freq_index.reshape(latent_shape).astype(np.int64),
        "preferred_theta_index": preferred_theta_index.reshape(latent_shape).astype(np.int64),
        "preferred_flat_index": preferred_flat.reshape(latent_shape).astype(np.int64),
        "selected_f1_coefficient": selected_f1.reshape(
            (len(contrast_values), *latent_shape)
        ).astype(np.complex64),
        "selected_amplitude": selected_amp.reshape((len(contrast_values), *latent_shape)).astype(
            np.float32
        ),
        "selected_mean_response": selected_mean.reshape(
            (len(contrast_values), *latent_shape)
        ).astype(np.float32),
        "relative_phase_degrees": np.degrees(relative_phase)
        .reshape((len(contrast_values), *latent_shape))
        .astype(np.float32),
        "latency_shift_frames": latency_shift.reshape((len(contrast_values), *latent_shape)).astype(
            np.float32
        ),
        "gain_relative_to_ref": gain.reshape((len(contrast_values), *latent_shape)).astype(
            np.float32
        ),
        "responsive_mask": responsive_mask.reshape(latent_shape),
    }


def _responsive_mask(
    ref_amp: np.ndarray,
    min_ref_amplitude: float,
    responsive_quantile: float,
):
    ref_amp = np.asarray(ref_amp, dtype=float)
    finite = np.isfinite(ref_amp)
    if not np.any(finite):
        return np.zeros(ref_amp.shape, dtype=bool)
    q = float(np.clip(responsive_quantile, 0.0, 1.0))
    threshold = float(np.quantile(ref_amp[finite], q))
    threshold = max(float(min_ref_amplitude), threshold)
    return finite & (ref_amp >= threshold)
