import argparse
from contextlib import ExitStack
from pathlib import Path


import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from tqdm.auto import tqdm

from experiments.vision.generators import split_indices, write_metadata
from experiments.vision.generators.captcha.alphabet import build_alphabet
from experiments.vision.generators.captcha.distortions import (
    apply_distortions,
    parse_distortions,
)
from experiments.vision.generators.captcha.naming import (
    RENDERER_CHOICES,
    captcha_dataset_path,
    captcha_names,
)


DEFAULT_SAVE_DIR = Path("data/vision/captcha")


def generate_dataset(
    save_dir: Path = DEFAULT_SAVE_DIR,
    count: int = 100,
    chars: int = 1,
    height: int = 16,
    width: int = None,
    alphabet: str = "upper,digits",
    seed: int = 0,
    vld_fraction: float = 0.1,
    tst_fraction: float = 0.1,
    save_npy: bool = True,
    save_png: bool = True,
    distortions: str | tuple[str, ...] = "none",
    distortion_strength: str = "mild",
    renderer: str = "captcha",
    progress: bool = True,
) -> dict:
    if count < 1:
        raise ValueError("count must be positive")
    if chars < 0:
        raise ValueError("chars must be non-negative")
    if not (save_npy or save_png):
        raise ValueError("At least one of save_npy or save_png must be true")
    if renderer not in RENDERER_CHOICES:
        raise ValueError(f"renderer must be one of {RENDERER_CHOICES}")

    save_dir = Path(save_dir).expanduser()
    alphabet_chars = build_alphabet(alphabet)
    char_to_id = {char: i for i, char in enumerate(alphabet_chars)}
    distortion_names = parse_distortions(distortions)
    names = captcha_names(
        alphabet=alphabet,
        chars=chars,
        height=height,
        width=width,
        distortions=distortion_names,
        distortion_strength=distortion_strength,
        renderer=renderer,
    )
    width = names.width
    height = names.height
    output = captcha_dataset_path(
        save_dir=save_dir,
        base_name=names.base_name,
        variant_name=names.variant_name,
    )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is in use: {output}")
    output.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    split_idxs = split_indices(
        n_samples=count,
        rng=rng,
        vld_fraction=vld_fraction,
        tst_fraction=tst_fraction,
    )
    sample_to_split, split_positions, counts = _split_lookup(split_idxs, count)

    files = {}
    x_arrays = {}
    y_arrays = {}
    label_paths = {}
    if save_npy:
        for split in ("trn", "vld", "tst"):
            files[f"x_{split}"] = f"x_{split}.npy"
            files[f"y_{split}"] = f"y_{split}.npy"
            x_arrays[split] = np.lib.format.open_memmap(
                output / files[f"x_{split}"],
                mode="w+",
                dtype=np.float32,
                shape=(counts[split], 1, height, width),
            )
            y_arrays[split] = np.lib.format.open_memmap(
                output / files[f"y_{split}"],
                mode="w+",
                dtype=np.int64,
                shape=(counts[split], chars),
            )

    for split in ("trn", "vld", "tst"):
        files[f"labels_{split}"] = f"labels_{split}.txt"
        label_paths[split] = output / files[f"labels_{split}"]

    png_root = output / "png"
    if save_png:
        for split in ("trn", "vld", "tst"):
            (png_root / split).mkdir(parents=True, exist_ok=True)

    ImageCaptcha, random_color = _load_captcha()
    image = ImageCaptcha(width=width, height=height)
    glyph_font_path = _find_font() if renderer == "glyph" else None
    with ExitStack() as stack:
        label_files = {
            split: stack.enter_context(open(label_paths[split], "w"))
            for split in ("trn", "vld", "tst")
        }
        for index in tqdm(
            range(count),
            desc=f"Generating {names.dataset_key}",
            unit="img",
            disable=not progress,
        ):
            label_ids = rng.integers(0, len(alphabet_chars), size=chars, dtype=np.int64)
            label = "".join(alphabet_chars[i] for i in label_ids)
            img = _render_image(
                label=label,
                width=width,
                height=height,
                renderer=renderer,
                image=image,
                ImageCaptcha=ImageCaptcha,
                random_color=random_color,
                rng=rng,
                font_path=glyph_font_path,
            )
            img = apply_distortions(
                img=img,
                distortions=distortion_names,
                rng=rng,
                strength=distortion_strength,
            )

            split = sample_to_split[index]
            pos = split_positions[index]
            label_files[split].write(f"{label}\n")
            if save_npy:
                x_arrays[split][pos] = _image_to_array(img)
                y_arrays[split][pos] = label_ids
            if save_png:
                img.save(png_root / split / f"{pos:06d}_{label or 'NULL'}.png")

    for array in list(x_arrays.values()) + list(y_arrays.values()):
        array.flush()

    metadata = {
        "name": names.dataset_key,
        "base_dataset": names.base_name,
        "variant": names.variant_name,
        "dataset_key": names.dataset_key,
        "generator": "experiments.vision.generators.captcha",
        "shape": [1, height, width],
        "dtype": "float32",
        "value_range": [0.0, 1.0],
        "label_shape": [chars],
        "label_dtype": "int64",
        "alphabet_spec": alphabet,
        "alphabet": alphabet_chars,
        "char_to_id": char_to_id,
        "id_to_char": {str(i): char for i, char in enumerate(alphabet_chars)},
        "chars_per_image": int(chars),
        "count": int(count),
        "counts": counts,
        "seed": int(seed),
        "width": int(width),
        "height": int(height),
        "width_auto": bool(names.width_auto),
        "renderer": renderer,
        "save_npy": bool(save_npy),
        "save_png": bool(save_png),
        "png_dir": "png" if save_png else None,
        "distortions": list(distortion_names),
        "distortion_strength": distortion_strength,
        "files": files,
    }
    write_metadata(output / "metadata.json", metadata)
    print(f"Saved CAPTCHA dataset to {output}")
    return metadata


def _split_lookup(
    split_idxs: dict[str, np.ndarray],
    count: int,
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    sample_to_split = [None] * count
    split_positions = np.empty(count, dtype=np.int64)
    counts = {}
    for split in ("trn", "vld", "tst"):
        idxs = split_idxs[split]
        counts[split] = int(len(idxs))
        for pos, idx in enumerate(idxs):
            sample_to_split[int(idx)] = split
            split_positions[int(idx)] = pos
    return sample_to_split, split_positions, counts


def _render_image(
    label: str,
    width: int,
    height: int,
    renderer: str,
    image,
    ImageCaptcha,
    random_color,
    rng: np.random.Generator,
    font_path: Path | None,
) -> Image.Image:
    if renderer == "glyph":
        return _render_glyph_image(
            label=label,
            width=width,
            height=height,
            rng=rng,
            font_path=font_path,
        )
    if renderer != "captcha":
        raise ValueError(renderer)
    if label:
        return image.generate_image(label).convert("RGB")
    background = random_color(238, 255)
    color = random_color(10, 200, 220)
    img = Image.new("RGB", (width, height), background)
    ImageCaptcha.create_noise_dots(img, color)
    ImageCaptcha.create_noise_curve(img, color)
    return img.filter(ImageFilter.SMOOTH)


def _render_glyph_image(
    label: str,
    width: int,
    height: int,
    rng: np.random.Generator,
    font_path: Path | None,
) -> Image.Image:
    scale = 4
    canvas_size = (width * scale, height * scale)
    img = Image.new("RGB", canvas_size, (255, 255, 255))
    if not label:
        return img.resize((width, height), Image.Resampling.LANCZOS)

    font_size = int(
        rng.integers(
            max(4, int(0.62 * height * scale)),
            max(5, int(0.84 * height * scale)) + 1,
        )
    )
    font = _fit_font(
        label=label,
        font_path=font_path,
        font_size=font_size,
        canvas_size=canvas_size,
    )
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), label, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    jitter = max(1, int(0.035 * min(canvas_size)))
    x = (canvas_size[0] - text_w) // 2 - bbox[0] + int(rng.integers(-jitter, jitter + 1))
    y = (canvas_size[1] - text_h) // 2 - bbox[1] + int(rng.integers(-jitter, jitter + 1))
    draw.text((x, y), label, fill=(0, 0, 0), font=font)
    return img.resize((width, height), Image.Resampling.LANCZOS)


def _fit_font(
    label: str,
    font_path: Path | None,
    font_size: int,
    canvas_size: tuple[int, int],
) -> ImageFont.FreeTypeFont:
    font_size = max(4, int(font_size))
    while font_size >= 4:
        font = ImageFont.truetype(str(font_path), font_size)
        bbox = ImageDraw.Draw(Image.new("RGB", canvas_size)).textbbox(
            (0, 0),
            label,
            font=font,
        )
        if (bbox[2] - bbox[0]) <= 0.90 * canvas_size[0] and (
            bbox[3] - bbox[1]
        ) <= 0.90 * canvas_size[1]:
            return font
        font_size -= 1
    return ImageFont.truetype(str(font_path), 4)


def _find_font() -> Path:
    try:
        from matplotlib import font_manager

        font = font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold"),
            fallback_to_default=True,
        )
        return Path(font)
    except Exception:
        return Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")


def _image_to_array(img: Image.Image) -> np.ndarray:
    gray = ImageOps.grayscale(img)
    return np.asarray(gray, dtype=np.float32)[None] / 255.0


def _load_captcha():
    try:
        from captcha.image import ImageCaptcha, random_color
    except ImportError as exc:
        raise RuntimeError(
            "The CAPTCHA generator requires the 'captcha' package. "
            "Install it with: python -m pip install captcha"
        ) from exc
    return ImageCaptcha, random_color


def _non_negative_int(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError(f"Number of characters must be >= 0, got {n}")
    return n


def true_fn(s: str) -> bool:
    return str(s).lower() == "true"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate CAPTCHA datasets")
    parser.add_argument("--save_dir", type=Path, default=DEFAULT_SAVE_DIR)
    parser.add_argument("--count", "-n", type=int, default=100)
    parser.add_argument("--chars", "-c", type=_non_negative_int, default=1)
    parser.add_argument("--height", type=int, default=16)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--alphabet", type=str, default="upper,digits")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vld_fraction", type=float, default=0.1)
    parser.add_argument("--tst_fraction", type=float, default=0.1)
    parser.add_argument("--save_npy", type=true_fn, default=True)
    parser.add_argument("--save_png", type=true_fn, default=True)
    parser.add_argument("--distortions", type=str, default="none")
    parser.add_argument("--renderer", type=str, default="captcha", choices=RENDERER_CHOICES)
    parser.add_argument("--progress", type=true_fn, default=True)
    parser.add_argument(
        "--distortion_strength",
        type=str,
        default="mild",
        choices=("mild", "strong"),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    generate_dataset(
        save_dir=args.save_dir,
        count=args.count,
        chars=args.chars,
        height=args.height,
        width=args.width,
        alphabet=args.alphabet,
        seed=args.seed,
        vld_fraction=args.vld_fraction,
        tst_fraction=args.tst_fraction,
        save_npy=args.save_npy,
        save_png=args.save_png,
        distortions=args.distortions,
        distortion_strength=args.distortion_strength,
        renderer=args.renderer,
        progress=args.progress,
    )


if __name__ == "__main__":
    main()
