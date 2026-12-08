import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from scipy import ndimage


DISTORTION_CHOICES = ("affine", "warp", "noise", "occlusion", "blur_contrast")


def parse_distortions(value: str | tuple[str, ...] | list[str] = None) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        tokens = [token.strip() for token in value.split(",") if token.strip()]
    else:
        tokens = list(value)
    if not tokens or tokens == ["none"]:
        return ()
    if "all" in tokens:
        tokens = list(DISTORTION_CHOICES)
    invalid = sorted(set(tokens) - set(DISTORTION_CHOICES))
    if invalid:
        raise ValueError(
            f"Unknown distortion(s): {invalid}; choices are {DISTORTION_CHOICES}, 'all', or 'none'"
        )
    return tuple(tokens)


def apply_distortions(
    img: Image.Image,
    distortions: tuple[str, ...],
    rng: np.random.Generator,
    strength: str = "mild",
) -> Image.Image:
    if strength not in {"mild", "strong"}:
        raise ValueError("distortion_strength must be 'mild' or 'strong'")
    strong = strength == "strong"
    for distortion in distortions:
        if distortion == "affine":
            img = _affine(img, rng, strong=strong)
        elif distortion == "warp":
            img = _warp(img, rng, strong=strong)
        elif distortion == "noise":
            img = _noise(img, rng, strong=strong)
        elif distortion == "occlusion":
            img = _occlusion(img, rng, strong=strong)
        elif distortion == "blur_contrast":
            img = _blur_contrast(img, rng, strong=strong)
        else:
            raise ValueError(distortion)
    return img


def _background_color(img: Image.Image):
    rgb = img.convert("RGB")
    w, h = rgb.size
    points = [
        rgb.getpixel((0, 0)),
        rgb.getpixel((w - 1, 0)),
        rgb.getpixel((0, h - 1)),
        rgb.getpixel((w - 1, h - 1)),
    ]
    return tuple(int(v) for v in np.median(np.asarray(points), axis=0))


def _affine(img: Image.Image, rng: np.random.Generator, strong: bool) -> Image.Image:
    width, height = img.size
    fill = _background_color(img)
    angle = float(rng.uniform(-24.0, 24.0) if strong else rng.uniform(-10.0, 10.0))
    scale = float(rng.uniform(0.78, 1.16) if strong else rng.uniform(0.92, 1.06))
    max_shift = int(0.10 * min(width, height) if strong else 0.04 * min(width, height))
    img = img.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=fill)
    img = _scale_and_translate(img, rng, scale=scale, max_shift=max_shift, fill=fill)
    if rng.random() < (0.7 if strong else 0.35):
        img = _shear(img, rng, amount=0.16 if strong else 0.06, fill=fill)
    return img


def _scale_and_translate(
    img: Image.Image,
    rng: np.random.Generator,
    scale: float,
    max_shift: int,
    fill,
) -> Image.Image:
    width, height = img.size
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    scaled = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
    canvas = Image.new(img.mode, (width, height), fill)
    x = (width - new_width) // 2 + int(rng.integers(-max_shift, max_shift + 1))
    y = (height - new_height) // 2 + int(rng.integers(-max_shift, max_shift + 1))
    _paste_clipped(canvas, scaled, x, y)
    return canvas


def _shear(
    img: Image.Image,
    rng: np.random.Generator,
    amount: float,
    fill,
) -> Image.Image:
    width, height = img.size
    shear = float(rng.uniform(-amount, amount))
    xshift = abs(shear) * height
    out_width = width + int(round(xshift))
    data = (1, shear, -xshift if shear > 0 else 0, 0, 1, 0)
    sheared = img.transform(
        (out_width, height),
        Image.Transform.AFFINE,
        data,
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )
    canvas = Image.new(img.mode, (width, height), fill)
    _paste_clipped(canvas, sheared, (width - out_width) // 2, 0)
    return canvas


def _paste_clipped(canvas: Image.Image, img: Image.Image, x: int, y: int) -> None:
    cw, ch = canvas.size
    iw, ih = img.size
    left = max(0, x)
    top = max(0, y)
    right = min(cw, x + iw)
    bottom = min(ch, y + ih)
    if right <= left or bottom <= top:
        return
    src_left = left - x
    src_top = top - y
    src = img.crop((src_left, src_top, src_left + right - left, src_top + bottom - top))
    canvas.paste(src, (left, top))


def _warp(img: Image.Image, rng: np.random.Generator, strong: bool) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    height, width, channels = arr.shape
    sigma = float(rng.uniform(8.0, 16.0) if strong else rng.uniform(10.0, 20.0))
    alpha = float(rng.uniform(4.0, 10.0) if strong else rng.uniform(1.5, 4.0))
    dx = (
        ndimage.gaussian_filter(
            rng.normal(size=(height, width)),
            sigma=sigma,
            mode="reflect",
        )
        * alpha
    )
    dy = (
        ndimage.gaussian_filter(
            rng.normal(size=(height, width)),
            sigma=sigma,
            mode="reflect",
        )
        * alpha
    )
    yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    warped = np.empty_like(arr)
    fill = np.asarray(_background_color(img), dtype=np.float32) / 255.0
    for channel in range(channels):
        warped[..., channel] = ndimage.map_coordinates(
            arr[..., channel],
            [yy + dy, xx + dx],
            order=1,
            mode="constant",
            cval=float(fill[channel]),
        )
    return Image.fromarray(np.uint8(np.clip(warped, 0.0, 1.0) * 255.0), mode="RGB")


def _noise(img: Image.Image, rng: np.random.Generator, strong: bool) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    std = float(rng.uniform(0.03, 0.16) if strong else rng.uniform(0.015, 0.06))
    arr = arr + rng.normal(0.0, std, size=arr.shape)
    if rng.random() < (0.75 if strong else 0.35):
        p = float(rng.uniform(0.004, 0.035) if strong else rng.uniform(0.001, 0.008))
        mask = rng.random(arr.shape[:2]) < p
        values = rng.integers(0, 2, size=int(mask.sum()))[:, None]
        arr[mask] = values
    return Image.fromarray(np.uint8(np.clip(arr, 0.0, 1.0) * 255.0), mode="RGB")


def _occlusion(img: Image.Image, rng: np.random.Generator, strong: bool) -> Image.Image:
    img = img.convert("RGB")
    width, height = img.size
    short = min(width, height)
    area_scale = (width * height) / float(128 * 128)
    draw = ImageDraw.Draw(img)
    if strong:
        n_line_max = max(2, int(round(1 + short / 32.0)) + 1)
        n_lines = int(rng.integers(1, n_line_max))
    else:
        n_line_min = 0 if short <= 24 else 1
        n_line_max = max(n_line_min + 1, int(round(short / 64.0)) + 2)
        n_lines = int(rng.integers(n_line_min, n_line_max))
    colors = [(0, 0, 0), (255, 255, 255), (160, 160, 160)]
    for _ in range(n_lines):
        color = colors[int(rng.integers(0, len(colors)))]
        line_width_hi = max(2, int(round(short / (32.0 if strong else 64.0))) + 2)
        line_width = int(rng.integers(1, line_width_hi))
        points = [
            (int(rng.integers(0, width)), int(rng.integers(0, height)))
            for _ in range(int(rng.integers(2, 4)))
        ]
        draw.line(points, fill=color, width=line_width, joint="curve")
    dot_low, dot_high = (20, 80) if strong else (5, 25)
    dot_low = max(1, int(round(dot_low * area_scale)))
    dot_high = max(dot_low + 1, int(round(dot_high * area_scale)) + 1)
    n_dots = int(rng.integers(dot_low, dot_high))
    for _ in range(n_dots):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        r_hi = max(2, int(round(short / (48.0 if strong else 96.0))) + 1)
        r = int(rng.integers(1, r_hi) if strong else 1)
        color = colors[int(rng.integers(0, len(colors)))]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
    return img


def _blur_contrast(img: Image.Image, rng: np.random.Generator, strong: bool) -> Image.Image:
    blur = float(rng.uniform(0.2, 1.8) if strong else rng.uniform(0.0, 0.8))
    contrast = float(rng.uniform(0.55, 1.65) if strong else rng.uniform(0.80, 1.25))
    brightness = float(rng.uniform(0.75, 1.25) if strong else rng.uniform(0.90, 1.10))
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
    img = ImageEnhance.Contrast(img).enhance(contrast)
    img = ImageEnhance.Brightness(img).enhance(brightness)
    return img
