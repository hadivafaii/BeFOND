from dataclasses import dataclass
from pathlib import Path

from experiments.vision.generators.captcha.alphabet import build_alphabet
from experiments.vision.generators.captcha.distortions import DISTORTION_CHOICES, parse_distortions


CAPTCHA_DATASET_PREFIX = "Captcha"
DEFAULT_RENDERER = "captcha"
RENDERER_CHOICES = ("captcha", "glyph")


@dataclass(frozen=True)
class CaptchaNames:
    base_name: str
    variant_name: str
    dataset_key: str
    width: int
    height: int
    width_auto: bool


def captcha_names(
    alphabet: str,
    chars: int,
    height: int,
    width: int = None,
    distortions: str | tuple[str, ...] = "none",
    distortion_strength: str = "mild",
    renderer: str = DEFAULT_RENDERER,
) -> CaptchaNames:
    height = int(height)
    chars = int(chars)
    if height < 1:
        raise ValueError("height must be positive")
    if chars < 0:
        raise ValueError("chars must be non-negative")

    auto_width = _auto_width(height=height, chars=chars)
    width_auto = width is None
    width = auto_width if width is None else int(width)
    if width < 1:
        raise ValueError("width must be positive")

    base_name = captcha_base_name(
        alphabet=alphabet,
        chars=chars,
        height=height,
        width=width,
        auto_width=auto_width,
    )
    variant_name = captcha_variant_name(
        distortions=distortions,
        distortion_strength=distortion_strength,
        renderer=renderer,
    )
    return CaptchaNames(
        base_name=base_name,
        variant_name=variant_name,
        dataset_key=captcha_dataset_key(base_name, variant_name),
        width=width,
        height=height,
        width_auto=width_auto,
    )


def captcha_base_name(
    alphabet: str,
    chars: int,
    height: int,
    width: int,
    auto_width: int = None,
) -> str:
    alphabet_name = captcha_alphabet_name(alphabet)
    auto_width = _auto_width(height=height, chars=chars) if auto_width is None else auto_width
    if width == auto_width:
        geometry = str(height)
    else:
        geometry = f"{width}x{height}"
    parts = [alphabet_name, geometry]
    if chars != 1:
        parts.append(f"c{chars}")
    return "-".join(parts)


def captcha_variant_name(
    distortions: str | tuple[str, ...] = "none",
    distortion_strength: str = "mild",
    renderer: str = DEFAULT_RENDERER,
) -> str:
    if renderer not in RENDERER_CHOICES:
        raise ValueError(f"renderer must be one of {RENDERER_CHOICES}")
    distortion_names = parse_distortions(distortions)
    if not distortion_names:
        variant = "clean"
    elif tuple(distortion_names) == DISTORTION_CHOICES:
        variant = "distortions-all"
    else:
        variant = "distortions-" + "_".join(sorted(distortion_names))
    if distortion_strength != "mild":
        variant = f"{variant}-{distortion_strength}"
    if renderer != DEFAULT_RENDERER:
        variant = f"renderer-{renderer}_{variant}"
    return variant


def captcha_dataset_key(base_name: str, variant_name: str = "clean") -> str:
    if variant_name == "clean":
        return f"{CAPTCHA_DATASET_PREFIX}{base_name}"
    return f"{CAPTCHA_DATASET_PREFIX}{base_name}_{variant_name}"


def captcha_dataset_path(save_dir: str | Path, base_name: str, variant_name: str) -> Path:
    return Path(save_dir).expanduser() / base_name / variant_name


def parse_captcha_dataset_key(dataset: str) -> tuple[str, str]:
    if not dataset.startswith(CAPTCHA_DATASET_PREFIX):
        raise ValueError(dataset)
    name = dataset.removeprefix(CAPTCHA_DATASET_PREFIX)
    if "_" not in name:
        return name, "clean"
    base_name, variant_name = name.split("_", 1)
    if not base_name or not variant_name:
        raise ValueError(dataset)
    return base_name, variant_name


def captcha_alphabet_name(alphabet: str) -> str:
    chars = build_alphabet(alphabet)
    lower = "abcdefghijklmnopqrstuvwxyz"
    upper = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    digits = "0123456789"
    if chars == lower + upper + digits:
        return "Alnum62"
    if chars == upper + digits:
        return "Alnum36"
    if chars == lower:
        return "Lower26"
    if chars == upper:
        return "Upper26"
    if chars == digits:
        return "Digits10"
    return f"Chars{len(chars)}"


def _auto_width(height: int, chars: int) -> int:
    return int(height) * max(1, int(chars))
