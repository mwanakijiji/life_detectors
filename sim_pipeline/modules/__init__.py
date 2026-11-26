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


__all__ = ["load_config", "peek", "peek_fits"]
