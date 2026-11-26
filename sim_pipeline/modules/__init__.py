"""
Life Detectors - Infrared Detector Noise Calculator

A Python package for calculating total noise in infrared detectors on telescopes
observing stars.
"""

__version__ = "0.1.0"
__author__ = "Life Team"

from .utils.loader import load_config

import matplotlib.pyplot as plt

def peek(name="debug.png"):
    """Debug helper: save the current matplotlib figure to `name` and close it."""

    plt.savefig(name, dpi=120)
    plt.close()


def peek_fits(data, name="debug.fits"):
    """Debug helper: write an array (or astropy Quantity) to a FITS file for ds9."""
    import numpy as np
    from astropy.io import fits

    unit = getattr(data, "unit", None)
    hdu = fits.PrimaryHDU(np.asarray(getattr(data, "value", data), dtype=float))
    if unit is not None:
        hdu.header["BUNIT"] = str(unit)
    hdu.writeto(name, overwrite=True)


def show(obj, name="obj", max_depth=5, max_items=10):
    """
    Debug helper: print a nested object as a tree, one line per item, so you can see
    what is inside and where. Works on dicts, lists/tuples, dataclasses and ordinary
    objects (their attributes), down to max_depth levels.

    Arrays and astropy Quantities are summarized, not printed:
        shape, dtype, unit, and min / max / mean (ignoring NaNs)
    Lists/tuples with more than max_items entries show only the first max_items.

    ex.  show(instrument_dep_terms.output_channels, "output_channels")
         show(instrument_dep_terms.output_channels["output_3_dark"], max_depth=2)
    """
    import numpy as np

    already_seen = set()  # ids of objects printed so far (avoids infinite loops)

    def summarize_array(arr):
        # e.g. "Quantity (30,) float64 [ph / (s um)]  min=0.1 max=5e+03 mean=12"
        unit = getattr(arr, "unit", None)
        values = np.asarray(getattr(arr, "value", arr))
        text = f"{type(arr).__name__} {values.shape} {values.dtype}"
        if unit is not None:
            text += f" [{unit}]"
        if values.size > 0 and np.issubdtype(values.dtype, np.number):
            if np.iscomplexobj(values):
                values = np.abs(values)  # summarize complex arrays by magnitude
            finite = values[np.isfinite(values)]
            if finite.size > 0:
                text += (
                    f"  min={np.min(finite):.3g} max={np.max(finite):.3g}"
                    f" mean={np.mean(finite):.3g}"
                )
            else:
                text += "  (all NaN/inf)"
        return text

    def children_of(item):
        # the (label, value) pairs one level down, or None if item is a leaf
        if isinstance(item, dict):
            return [(repr(k), v) for k, v in item.items()]
        if isinstance(item, (list, tuple)):
            return [(f"[{i}]", v) for i, v in enumerate(item)]
        if hasattr(item, "__dict__") and not isinstance(item, type):
            return [
                (attr, v)
                for attr, v in vars(item).items()
                if not attr.startswith("_") and not callable(v)
            ]
        return None

    def describe(item):
        # one-line description of item itself
        if hasattr(item, "shape") and hasattr(item, "dtype"):  # numpy array / Quantity
            return summarize_array(item)
        if isinstance(item, (dict, list, tuple)):
            return f"{type(item).__name__}[{len(item)}]"
        if isinstance(item, str):
            return f"str {item[:60]!r}"
        if children_of(item) is not None:
            return type(item).__name__
        text = repr(item)
        return f"{type(item).__name__} {text[:60]}"

    def walk(label, item, prefix, is_last, depth):
        branch = "" if depth == 0 else ("└─ " if is_last else "├─ ")
        print(f"{prefix}{branch}{label}  {describe(item)}")

        # stop at arrays, leaves, max depth, and objects already printed
        if hasattr(item, "shape") and hasattr(item, "dtype"):
            return
        children = children_of(item)
        if not children or depth >= max_depth:
            return
        if id(item) in already_seen:
            print(f"{prefix}{'   ' if is_last else '│  '}└─ (same object, already shown above)")
            return
        already_seen.add(id(item))

        child_prefix = prefix if depth == 0 else prefix + ("   " if is_last else "│  ")
        # only long lists/tuples are cut short; dict keys and attributes all show
        n_show = max_items if isinstance(item, (list, tuple)) else len(children)
        shown = children[:n_show]
        for i, (child_label, child) in enumerate(shown):
            last = i == len(shown) - 1 and len(children) <= n_show
            walk(child_label, child, child_prefix, last, depth + 1)
        if len(children) > n_show:
            print(f"{child_prefix}└─ ... {len(children) - n_show} more")

    walk(name, obj, "", True, 0)


__all__ = ["load_config", "peek", "peek_fits", "show"]
