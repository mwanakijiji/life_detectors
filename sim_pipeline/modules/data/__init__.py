"""Data handling modules for spectral data."""

import matplotlib.pyplot as plt
from .spectra import SpectralData, load_spectrum_from_file

__all__ = [
    "SpectralData",
    "load_spectrum_from_file",
]
