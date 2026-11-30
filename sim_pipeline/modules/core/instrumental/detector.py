"""Detector: pixel grid, QE, gain and noise parameters (not the spectrograph dispersion
law).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging

import astropy.units as u
import numpy as np

from ...utils.types import ConfigLike
from .effects import DetectorFrames, _config_get

logger = logging.getLogger(__name__)

# component name for non-astrophysical charge (readout FITS, extracted spectra, cubes)
SYSTEMATICS_KEY = "instrum_systematics"
# component name for the expected dark charge (dark_current effect)
DARK_CURRENT_KEY = "dark_current"


def _parse_dark_current_rates(dark_current_str: str) -> np.ndarray:
    if "," in dark_current_str:
        parts = [float(x.strip()) for x in dark_current_str.split(",")]
        # Historical tables.py behavior: any comma-separated list used as
        # np.arange(start, stop, step) when it has three parts.
        if len(parts) == 3:
            return np.arange(parts[0], parts[1], parts[2])
        return np.asarray(parts, dtype=float)
    return np.fromstring(dark_current_str, sep=",")


def detector_shape_from_config(config: ConfigLike) -> tuple[int, int]:
    """
    (n_pix_y, n_pix_x) from [detector] size_y and size_x; a single [detector] size
    (older configs) gives a square array.
    """
    size_y = _config_get(config, "detector", "size_y")
    size_x = _config_get(config, "detector", "size_x")
    if size_y is not None and size_x is not None:
        return int(size_y), int(size_x)
    size = _config_get(config, "detector", "size")
    if size is None:
        raise KeyError(
            "[detector] needs size_y and size_x (or size for a square array)"
        )
    return int(size), int(size)


def footprint_buffer_from_config(config: ConfigLike) -> tuple[int, int]:
    """
    (buffer_y, buffer_x) in pixels from [detector] buffer_footprint = y, x (a single
    value applies to both axes); (0, 0) if unset.
    """
    raw = _config_get(config, "detector", "buffer_footprint")
    if raw is None or not str(raw).strip():
        return 0, 0
    parts = [int(p.strip()) for p in str(raw).split(",") if p.strip()]
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or min(parts) < 0:
        raise ValueError(
            f"[detector] buffer_footprint must be 'y, x' non-negative integers; "
            f"got {raw!r}"
        )
    return parts[0], parts[1]


class Detector:
    """Sensor model: geometry, quantum efficiency, gain, read noise and dark current."""

    def __init__(self, config: ConfigLike, num_wavel_bins: int) -> None:
        self.n_pix_y, self.n_pix_x = detector_shape_from_config(config)
        self.pitch_pix = float(config["detector"]["pitch_pix"])
        self.num_wavel_bins = num_wavel_bins
        self.config = config
        self.quantum_efficiency = float(config["detector"]["quantum_efficiency"])
        self.gain = (
            float(_config_get(config, "detector", "gain", "1.0")) * u.electron / u.adu
        )
        self.e_per_ph = (
            float(_config_get(config, "detector", "e_per_ph", "1.0"))
            * u.electron
            / u.ph
        )

        read_noise_str = _config_get(config, "detector", "read_noise", "0")
        self.read_noise_e_rms = (
            np.fromstring(str(read_noise_str), sep=",") * u.electron / u.pix
        )
        logger.info("Read noise is %s rms", self.read_noise_e_rms)

        dark_current_str = str(_config_get(config, "detector", "dark_current", "0"))
        self.dark_current_rate_e_pix_sec = (
            _parse_dark_current_rates(dark_current_str)
            * u.electron
            / (u.pix * u.second)
        )
        logger.info(
            "Dark current array is %s e-/pix/sec", self.dark_current_rate_e_pix_sec
        )

        # unilluminated margin (y, x) kept around the trace in readout cutouts
        self.footprint_buffer_yx: tuple[int, int] = footprint_buffer_from_config(
            config
        )

        self.footprint_cube: np.ndarray | None = None
        self._wavel_map_um: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, int]:
        """Pixel grid shape (n_pix_y, n_pix_x)."""
        return self.n_pix_y, self.n_pix_x

    def set_footprint(self, footprint_cube: np.ndarray) -> None:
        """Attach an illumination footprint from a DispersionLaw."""
        if footprint_cube.shape[1:] != self.shape:
            raise ValueError(
                f"Footprint grid {footprint_cube.shape[1:]} does not match the "
                f"detector {self.shape}"
            )
        self.footprint_cube = footprint_cube
        self._wavel_map_um = None  # recomputed from the new footprint on request

    def wavelength_map(self, bin_centers: u.Quantity | np.ndarray) -> np.ndarray:
        """
        (n_pix_y, n_pix_x) wavelength of each pixel in um: the footprint-weighted mean
        of the bin centres, sum_b lambda_b F_b / sum_b F_b. NaN off the footprint.
        Cached until the footprint changes.
        """
        self._require_footprint()
        if getattr(self, "_wavel_map_um", None) is None:
            wavel_um = np.asarray(
                bin_centers.to_value(u.um)
                if hasattr(bin_centers, "to_value")
                else bin_centers,
                dtype=float,
            )
            weight = self.footprint_image()
            weighted = np.tensordot(wavel_um, self.footprint_cube, axes=(0, 0))
            with np.errstate(invalid="ignore", divide="ignore"):
                self._wavel_map_um = np.where(weight > 0, weighted / weight, np.nan)
        return self._wavel_map_um

    def footprint_image(self) -> np.ndarray:
        """Footprint summed over wavelength bins, as a 2D (n_pix_y, n_pix_x) image."""
        self._require_footprint()
        return np.sum(self.footprint_cube, axis=0)

    def bin_index_map(self) -> np.ndarray:
        """
        (n_pix_y, n_pix_x) map of the wavelength bin each pixel belongs to, for box
        extraction.

        A pixel shared by two bins goes entirely to the bin covering most of it
        (the lower bin on a tie); pixels off the footprint are -1.
        """
        self._require_footprint()
        bin_map = np.argmax(self.footprint_cube, axis=0)
        bin_map[self.footprint_image() <= 0] = -1
        return bin_map

    def footprint_bbox(
        self, buffer_yx: tuple[int, int] = (0, 0)
    ) -> tuple[int, int, int, int]:
        """(y0, y1, x0, x1) bounding box of the illuminated footprint (end-exclusive),
        grown by buffer_yx = (buffer_y, buffer_x) pixels on each side and clipped to
        the detector.
        """
        self._require_footprint()
        on_footprint = self.footprint_image() > 0
        rows = np.flatnonzero(on_footprint.any(axis=1))
        cols = np.flatnonzero(on_footprint.any(axis=0))
        buffer_y, buffer_x = buffer_yx
        return (
            max(int(rows[0]) - buffer_y, 0),
            min(int(rows[-1]) + 1 + buffer_y, self.n_pix_y),
            max(int(cols[0]) - buffer_x, 0),
            min(int(cols[-1]) + 1 + buffer_x, self.n_pix_x),
        )

    def apply_qe(self, flux: u.Quantity | np.ndarray) -> u.Quantity | np.ndarray:
        """Apply detector quantum efficiency to a photon-rate quantity or array."""
        return flux * self.quantum_efficiency

    def _require_footprint(self) -> None:
        if self.footprint_cube is None:
            raise RuntimeError(
                "Detector.footprint_cube is unset; call set_footprint() with a "
                "DispersionLaw result first"
            )

    def expose(self, astroph_signal: dict, t_frame: u.Quantity) -> DetectorFrames:
        """Paint each source's per-bin photon rate onto the pixel grid for one readout
        (e-/pix): the noiseless expectation, before any detector effect (dark
        current and noise included) is applied.
        """
        self._require_footprint()
        source_e = {}
        for source_name, sig in astroph_signal.items():
            e_pix_per_bin = (
                sig["flux_astro_1d_interpolated_ph_sec_pixel"] * t_frame * self.e_per_ph
            ).to_value(u.electron / u.pix)
            source_e[source_name] = np.tensordot(
                e_pix_per_bin, self.footprint_cube, axes=(0, 0)
            )
        systematics_e = np.zeros(self.shape, dtype=float)
        return DetectorFrames(source_e=source_e, systematics_e=systematics_e)
