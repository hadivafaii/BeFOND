"""CAPTCHA dataset generation utilities."""

from experiments.vision.generators.captcha.alphabet import build_alphabet


def build_dictionary(*args, **kwargs):
    from experiments.vision.generators.captcha.dictionary import build_dictionary as _build

    return _build(*args, **kwargs)


def generate_dataset(*args, **kwargs):
    from experiments.vision.generators.captcha.generate import generate_dataset as _generate

    return _generate(*args, **kwargs)


__all__ = [
    "build_alphabet",
    "build_dictionary",
    "generate_dataset",
]
