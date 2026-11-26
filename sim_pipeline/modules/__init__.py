"""
Life Detectors - Infrared Detector Noise Calculator

A Python package for calculating total noise in infrared detectors on telescopes
observing stars.
"""

__version__ = "0.1.0"
__author__ = "Life Team"

from .utils.loader import load_config


def peek(name="debug.png"):
    """Debug helper: save the current matplotlib figure to `name` and close it."""
    import matplotlib.pyplot as plt

    plt.savefig(name, dpi=120)
    plt.close()


__all__ = ["load_config", "peek"]
