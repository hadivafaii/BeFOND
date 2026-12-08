import argparse
import pickle
from pathlib import Path

from PIL import Image, ImageDraw

from experiments.vision.generators.captcha.alphabet import build_alphabet


def build_dictionary(
    width: int,
    height: int,
    alphabet: str = "upper,digits",
) -> dict[str, Image.Image]:
    ImageCaptcha = _load_captcha()
    font = ImageCaptcha(width=width, height=height).truefonts[0]
    chars = build_alphabet(alphabet)

    result = {}
    for char in chars:
        img = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        bbox = draw.textbbox((0, 0), char, font=font)
        x = (width - (bbox[2] - bbox[0])) // 2 - bbox[0]
        y = (height - (bbox[3] - bbox[1])) // 2 - bbox[1]
        draw.text((x, y), char, font=font, fill=(0, 0, 0))
        result[char] = img
    return result


def _load_captcha():
    try:
        from captcha.image import ImageCaptcha
    except ImportError as exc:
        raise RuntimeError(
            "The CAPTCHA dictionary generator requires the 'captcha' package. "
            "Install it with: python -m pip install captcha"
        ) from exc
    return ImageCaptcha


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate one clean glyph image per CAPTCHA character"
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("output/dictionary"),
        help="Directory to save per-character PNG files",
    )
    parser.add_argument("--width", type=int, default=40)
    parser.add_argument("--height", type=int, default=40)
    parser.add_argument("--alphabet", type=str, default="upper,digits")
    parser.add_argument(
        "--pickle",
        "-p",
        type=Path,
        default=None,
        help="If given, also write the dict as a pickle file at this path",
    )
    args = parser.parse_args()

    glyphs = build_dictionary(args.width, args.height, alphabet=args.alphabet)

    args.output.mkdir(parents=True, exist_ok=True)
    for char, img in glyphs.items():
        img.save(args.output / f"{char}.png")

    print(f"Saved {len(glyphs)} images to {args.output}/")

    if args.pickle is not None:
        with open(args.pickle, "wb") as f:
            pickle.dump(glyphs, f)
        print(f"Pickled dictionary to {args.pickle}")


if __name__ == "__main__":
    main()
