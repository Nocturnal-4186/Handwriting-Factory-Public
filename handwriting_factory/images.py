"""CPU-only page preparation. Keep grayscale alongside the disposable mask."""
from io import BytesIO
from pathlib import Path
from statistics import pvariance

from PIL import Image, ImageChops, ImageFilter, ImageOps


def correction(gray: Image.Image) -> float:
    # Horizontal lines concentrate ink in fewer rows. Skip ambiguous estimates.
    sample = gray.copy()
    sample.thumbnail((800, 800))
    if min(sample.size) < 100:
        return 0
    ink = ImageOps.invert(sample)
    scores = {}
    for step in range(-10, 11):
        angle = step / 2
        rotated = ink.rotate(angle, Image.Resampling.BILINEAR)
        rows = rotated.resize((1, rotated.height), Image.Resampling.BOX)
        scores[angle] = pvariance(rows.tobytes())
    best = max(scores, key=scores.get)
    return best if abs(best) < 5 and scores[best] > 1.2 * scores[0] else 0


class PillowProcessor:
    version = "pillow13-v1"
    pdf = False

    def process(self, data: bytes, destination: Path, max_pixels: int) -> dict:
        with Image.open(BytesIO(data), formats=("JPEG", "PNG")) as raw:
            if raw.width * raw.height > max_pixels or max(raw.size) > 20000:
                raise ValueError("image dimensions exceed limit")
            if getattr(raw, "is_animated", False):
                raise ValueError("multiple frames unsupported")
            orientation = raw.getexif().get(274, 1)
            page = ImageOps.exif_transpose(raw)
            if page.has_transparency_data:
                rgba = page.convert("RGBA")
                page = Image.new("RGB", rgba.size, "white")
                page.paste(rgba, mask=rgba.getchannel("A"))
            gray = page.convert("L")
        if self.pdf:
            (destination / "color.png").write_bytes(data)
        angle = 0 if self.pdf else correction(gray)
        aligned = gray.rotate(angle, Image.Resampling.BICUBIC, expand=True, fillcolor=255) if angle else gray
        aligned.save(destination / "gray.png")
        # Estimate local paper brightness. Mild smoothing affects only the mask.
        background = aligned.filter(ImageFilter.GaussianBlur(12))
        detail = ImageChops.subtract(background, aligned.filter(ImageFilter.GaussianBlur(0.45)))
        mask = detail.point(lambda d: 0 if d >= 10 else 255, mode="1")
        mask.save(destination / "mask.png")
        preview = Image.new("RGB" if self.pdf else "L", (1532, 512), "#d2d2d2" if self.pdf else 210)
        for i, image in enumerate((page if self.pdf else gray, aligned, mask)):
            tile = ImageOps.contain(image.convert(preview.mode), (508, 512))
            preview.paste(tile, (512 * i + (508 - tile.width) // 2, (512 - tile.height) // 2))
        preview.save(destination / "preview.png")
        low, high = gray.getextrema()
        return dict(exif=orientation, correction_degrees=angle, size=aligned.size,
                    pixels=gray.width * gray.height,
                    threshold=10, background_radius=12, smooth_radius=0.45,
                    review=high - low < 40 or mask.getextrema()[0] == 255)


class PdfProcessor(PillowProcessor):
    version = "pdf-color-v1"
    pdf = True
    extra_files = ("color.png",)
