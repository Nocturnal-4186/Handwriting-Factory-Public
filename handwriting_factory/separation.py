"""Local PDF evidence layers. Never serialize the modified in-memory document."""
import pymupdf as pdf
from PIL import Image, ImageChops, ImageDraw


def raster(page, matrix, annotations=True):
    pix = page.get_pixmap(matrix=matrix, annots=annotations, alpha=False)
    return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)


def chroma(image):
    r, g, b = image.split()
    hi = ImageChops.lighter(r, ImageChops.lighter(g, b))
    lo = ImageChops.darker(r, ImageChops.darker(g, b))
    return ImageChops.subtract(hi, lo).point(lambda x: 255 if x >= 32 else 0)


def curved_ink(page):
    # Rebuild saturated pen paths only. Text operators, images and straight
    # layout rules are never copied into this stream.
    commands = []
    count = 0
    for obj in page.get_cdrawings():
        color = obj.get("fill")
        items = obj["items"]
        if not color or len(color) != 3 or max(color) - min(color) < 0.22:
            continue
        if not items or any(seg[0] not in ("c", "l") for seg in items):
            continue
        if not any(seg[0] == "c" for seg in items):
            continue
        count += 1
        rgb = "%.5f %.5f %.5f" % color
        commands.append(f"{rgb} rg")
        last = None
        for op, start, *points in items:
            if last != start:
                commands.append("%.4f %.4f m" % start)
            if op == "c":
                commands.append("%.4f %.4f %.4f %.4f %.4f %.4f c" % tuple(points[0]+points[1]+points[2]))
            else:
                commands.append("%.4f %.4f l" % points[0])
            last = points[-1]
        commands.append("f*" if obj.get("even_odd") else "f")
    return commands, count


def refine_bitmap(image, selection, region):
    """Separate likely slide furniture and ambiguous dark marks without erasing source."""
    blank = Image.new("RGB", image.size, "white")
    r, g, b = image.split()
    # Pale blue rules and solid title bars have many cyan pixels on the same row.
    cyan = ImageChops.darker(ImageChops.subtract(b, g), ImageChops.subtract(g, r))
    cyan = ImageChops.darker(region, cyan.point(lambda v: 255 if v >= 12 else 0))
    rows = cyan.resize((1, image.height), Image.Resampling.BOX).tobytes()
    furniture = Image.new("L", image.size)
    draw = ImageDraw.Draw(furniture)
    for y, amount in enumerate(rows):
        if amount >= 23:
            draw.line((0, y, image.width, y), fill=255, width=7)
    block = ImageChops.darker(furniture, cyan)
    # Suppress red titles between paired cyan rules. Preserve the original.
    red = ImageChops.subtract(r, b).point(lambda v: 255 if v >= 32 else 0)
    bands = Image.new("L", image.size)
    draw = ImageDraw.Draw(bands)
    edges = [i for i, amount in enumerate(rows) if amount > 55]
    for top, bottom in zip(edges, edges[1:]):
        if 25 <= bottom-top <= 85:
            draw.rectangle((0, top, image.width, bottom), fill=255)
    block = ImageChops.lighter(block, ImageChops.darker(bands, red))
    selection = ImageChops.subtract(selection, block)
    dark = image.convert("L").point(lambda v: 255 if v < 185 else 0)
    neutral = ImageChops.subtract(ImageChops.darker(region, dark), chroma(image))
    tiles = selection.resize((max(1, image.width//20), max(1, image.height//20)), Image.Resampling.BOX)
    dense = sum(tiles.histogram()[60:])
    return (Image.composite(image, blank, selection), Image.composite(image, blank, neutral),
            dict(dense_tiles=dense, neutral_pixels=neutral.histogram()[255],
                 candidate_pixels=selection.histogram()[255]))


def isolate(page, long_edge=2000, template=False):
    """Consumes one page of a disposable PDF handle. No writes to source files."""
    if page.rotation:
        raise ValueError("rotated page requires review")
    zoom = long_edge / max(page.rect.width, page.rect.height)
    matrix = pdf.Matrix(zoom, zoom)
    original = raster(page, matrix)
    refs = page.annot_xrefs()
    ink = [xref for xref, kind, _ in refs if kind == pdf.PDF_ANNOT_INK]
    paths, count = ([], 0) if ink else curved_ink(page)
    base = raster(page, matrix, False) if refs else original
    photo = Image.new("L", original.size)
    # Embedded bitmap ink cannot be certified as handwriting. Keep separate.
    if not template and not count and len(ink) < 30:
        draw = ImageDraw.Draw(photo)
        for item in page.get_image_info():
            rect = pdf.Rect(item["bbox"]) & page.rect
            if rect.get_area() >= page.rect.get_area() * 0.025:
                draw.rectangle(tuple(rect * matrix), fill=255)
    selected = ImageChops.darker(photo, chroma(base))
    candidate, neutral, bitmap = refine_bitmap(base, selected, photo)
    native = Image.new("RGB", original.size, "white")
    if ink or count:
        doc = page.parent
        stream = doc.get_new_xref()
        doc.update_object(stream, "<<>>")
        data = f"q 1 0 0 -1 0 {page.rect.height} cm\n" + "\n".join(paths) + "\nQ"
        doc.update_stream(stream, data.encode("ascii"))
        page.set_contents(stream)
        doc.xref_set_key(page.xref, "Annots", "[" + " ".join(f"{x} 0 R" for x in ink) + "]")
        page = doc.reload_page(page)
        native = raster(page, matrix)
    metrics = dict(ink_objects=len(ink), excluded_annotations=len(refs)-len(ink),
                   curves=count, **bitmap,
                   baseline_pixels=chroma(original).histogram()[255],
                   native_pixels=native.convert("L").point(lambda v: 255 if v < 248 else 0).histogram()[255])
    return original, native, candidate, neutral, metrics
