from __future__ import annotations

import io
import re
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

ALLOWED_FORMATS = {
    "JPEG": ("image/jpeg", "jpg"),
    "PNG": ("image/png", "png"),
    "WEBP": ("image/webp", "webp"),
    "BMP": ("image/bmp", "bmp"),
}


class ImageError(ValueError):
    pass


@dataclass
class LoadedImage:
    rgb: np.ndarray
    width: int
    height: int
    content_type: str
    ext: str


def safe_filename(name: str | None) -> str:
    base = (name or "fabric_sample.jpg").replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip()
    return (base or "fabric_sample.jpg")[:220]


def load_image(raw: bytes, max_pixels: int = 40_000_000) -> LoadedImage:
    if not raw:
        raise ImageError("Uploaded file is empty.")
    try:
        Image.MAX_IMAGE_PIXELS = max_pixels
        with Image.open(io.BytesIO(raw)) as im:
            fmt = (im.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise ImageError(f"Unsupported image format '{fmt or 'unknown'}'. Use JPEG, PNG, WebP, or BMP.")
            im.load()
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if w < 16 or h < 16:
                raise ImageError("Image dimensions are too small (minimum 16x16 pixels).")
            if w * h > max_pixels:
                raise ImageError("Image exceeds maximum allowed pixel count.")
            rgb = np.array(im, dtype=np.uint8)
            ct, ext = ALLOWED_FORMATS[fmt]
            return LoadedImage(rgb=rgb, width=w, height=h, content_type=ct, ext=ext)
    except ImageError:
        raise
    except Exception as e:
        raise ImageError(f"Invalid or corrupted image file: {e}")


def encode_jpeg(rgb: np.ndarray, quality: int = 90) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def make_thumbnail(rgb: np.ndarray, max_side: int = 360) -> tuple[bytes, int, int]:
    im = Image.fromarray(rgb)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82, optimize=True)
    return buf.getvalue(), im.width, im.height
