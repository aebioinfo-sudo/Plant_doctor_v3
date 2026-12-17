"""
Leaf cleaning shared by the training notebook and the app.
Both MUST use this same file, so the model sees the same kind of picture in both places.

photo -> fix rotation -> cut out the leaf -> crop to it -> centre it on a white square
"""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

MARGIN = 0.06          # empty border left around the leaf
_session = None


def _get_session():
    global _session
    if _session is None:
        from rembg import new_session
        _session = new_session("u2netp", providers=["CPUExecutionProvider"])   # small model, about 5 MB
    return _session


def open_photo(file):
    """Open a photo the right way up (phones store the rotation separately) and limit its size."""
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    img.thumbnail((1024, 1024))
    return img


def leaf_mask(img):
    """Return a 0..1 mask of the main object in the photo."""
    from rembg import remove
    m = np.asarray(remove(img, session=_get_session(), only_mask=True).convert("L"), dtype="float32")
    m = np.clip((m - 20) / 80, 0, 1)                       # keep faint parts such as thin twigs
    labels, n = ndimage.label(m > 0.3)
    if n > 1:                                              # drop tiny specks of background
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        keep = sizes >= 0.01 * sizes.max()
        keep[0] = False
        m = m * ndimage.binary_dilation(keep[labels], iterations=2)
    return m


def cut_leaf(img, size, min_area=0.01)(img, size):
    """Return (RGBA square of the leaf, ok). ok=False means no clear leaf was found; the whole photo is used."""
    m = leaf_mask(img)
    area = float((m > 0.3).mean())
    ok = min_area < area < 0.97
    if not ok:
        m = np.ones_like(m)
    ys, xs = np.where(m > 0.3)
    box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    rgba = img.convert("RGB")
    rgba.putalpha(Image.fromarray((m * 255).astype("uint8")))
    rgba = rgba.crop(box)

    inner = max(1, round(size * (1 - 2 * MARGIN)))
    scale = inner / max(rgba.size)
    new = (max(1, round(rgba.width * scale)), max(1, round(rgba.height * scale)))
    rgba = rgba.resize(new, Image.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (255, 255, 255, 0))
    canvas.paste(rgba, ((size - new[0]) // 2, (size - new[1]) // 2))
    return canvas, ok


def on_white(rgba):
    """Put the cut-out leaf on a plain white background."""
    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, rgba).convert("RGB")
