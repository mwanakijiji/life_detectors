"""Read the spectral wavelength solution (written by DispersionLaw.write_wavel_solution)
and attach it to extracted spectra.

The extraction is per detector column: each column's wavelength is interpolated from
the solution's per-column wavelengths (WAVEL_COL). The solution's wavelength bins
(BINS table) are carried along untouched, for resampling into bins downstream."""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging
import os
from dataclasses import dataclass
from typing import Dict

import astropy.units as u
import numpy as np
from astropy.io import fits

from ...utils.helpers.output_dirs import INTERMEDIATE, resolve_in_run_dir
from ...utils.types import ConfigLike
from .effects import _config_get

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WavelSolution:
    """
    Wavelength of each extracted bin (all (n_bins,) Quantities in um), and, if known:
    each bin's start/end position along the detector x axis (continuous pixels;
    pixel k spans [k, k + 1)), and the wavelength at the centre of every detector
    column (x = k + 0.5; (n_pix_x,) um, NaN off the trace).
    """

    wavel_lo: u.Quantity
    wavel_cen: u.Quantity
    wavel_hi: u.Quantity
    width: u.Quantity
    source: str  # file it was read from, or a note on where it came from
    x_lo: u.Quantity | None = None  # (n_bins,) pix
    x_hi: u.Quantity | None = None  # (n_bins,) pix
    wavel_col: u.Quantity | None = None  # (n_pix_x,) um

    @property
    def n_bins(self) -> int:
        """Number of wavelength bins."""
        return int(self.wavel_cen.size)

    @classmethod
    def from_bin_edges(
        cls,
        bin_edges: u.Quantity,
        source: str,
        x_edges: np.ndarray | u.Quantity | None = None,
        wavel_col: u.Quantity | None = None,
    ) -> "WavelSolution":
        """Build from bin edges (n_bins + 1,), with geometric-mean bin centres, and
        optionally the bins' x edges on the detector (n_bins + 1,) in pixels and the
        per-column wavelengths (n_pix_x,)."""
        edges = u.Quantity(bin_edges).to(u.um)
        x_lo = x_hi = None
        if x_edges is not None:
            x_edges = u.Quantity(x_edges, u.pix)
            x_lo, x_hi = x_edges[:-1], x_edges[1:]
        return cls(
            wavel_lo=edges[:-1],
            wavel_cen=np.sqrt(edges[:-1] * edges[1:]),
            wavel_hi=edges[1:],
            width=edges[1:] - edges[:-1],
            source=source,
            x_lo=x_lo,
            x_hi=x_hi,
            wavel_col=None if wavel_col is None else u.Quantity(wavel_col, u.um),
        )


def wavel_solution_file_from_config(config: ConfigLike) -> str | None:
    """
    Path of the wavelength-solution FITS to read: [extraction]
    file_name_wavel_solution_read if set, else file_name_wavel_solution_write (the
    file this run writes in define_dispersion_on_detectors); None if neither is set.

    A bare file name (no directory) refers to this run's intermediate/ directory, as
    when it is written; a full path is used as given.
    """
    for key in ("file_name_wavel_solution_read", "file_name_wavel_solution_write"):
        value = _config_get(config, "extraction", key)
        if value is not None and str(value).strip():
            value = str(value).strip()
            if os.path.dirname(value):
                return value
            try:
                return resolve_in_run_dir(config, value, INTERMEDIATE)
            except (KeyError, TypeError):
                # no [dirs] output root (e.g. a minimal test config)
                return value
    return None


def read_wavel_solution(file_name: str) -> WavelSolution:
    """Read the BINS table (and WAVEL_COL, if present) of a wavelength-solution FITS
    file."""
    with fits.open(file_name) as hdul:
        bins = hdul["BINS"].data
        names = bins.columns.names
        has_x = "X_START_PIX" in names and "X_END_PIX" in names
        wavel_col = (
            np.asarray(hdul["WAVEL_COL"].data, dtype=float) * u.um
            if "WAVEL_COL" in hdul
            else None
        )
        solution = WavelSolution(
            wavel_lo=np.asarray(bins["WAVEL_LO_UM"], dtype=float) * u.um,
            wavel_cen=np.asarray(bins["WAVEL_CEN_UM"], dtype=float) * u.um,
            wavel_hi=np.asarray(bins["WAVEL_HI_UM"], dtype=float) * u.um,
            width=np.asarray(bins["WIDTH_UM"], dtype=float) * u.um,
            source=str(file_name),
            x_lo=(
                np.asarray(bins["X_START_PIX"], dtype=float) * u.pix if has_x else None
            ),
            x_hi=(
                np.asarray(bins["X_END_PIX"], dtype=float) * u.pix if has_x else None
            ),
            wavel_col=wavel_col,
        )
    logger.info(
        "Read wavelength solution (%d bins, %.3f-%.3f um) from %s",
        solution.n_bins,
        solution.wavel_lo[0].value,
        solution.wavel_hi[-1].value,
        file_name,
    )
    return solution


def wavel_at_x(solution: WavelSolution, x_pix: np.ndarray) -> np.ndarray:
    """
    Wavelength (um) at continuous detector x position(s), interpolated from the
    solution's per-column samples (WAVEL_COL: lambda at x = k + 0.5), linearly in
    log(lambda). Up to half a pixel beyond the first / last sampled column centre the
    end slopes are extrapolated (so the outer edges of the end columns have a
    wavelength); further out, and between unsampled columns, it is NaN.

    Uses only the per-column wavelengths: no knowledge of wavelength-bin edges.
    """
    if solution.wavel_col is None:
        raise ValueError(
            f"Wavelength solution ({solution.source}) has no per-column wavelengths "
            "(WAVEL_COL), which the per-column extraction needs"
        )
    wavel_col = np.asarray(solution.wavel_col.to_value(u.um), dtype=float)
    sampled = np.flatnonzero(np.isfinite(wavel_col) & (wavel_col > 0))
    if sampled.size < 2:
        raise ValueError(
            f"Wavelength solution ({solution.source}) has fewer than 2 columns with a "
            "wavelength"
        )
    x_samples = sampled + 0.5  # column centres
    log_wavel = np.log(wavel_col[sampled])

    x_pix = np.asarray(x_pix, dtype=float)
    out = np.exp(np.interp(x_pix, x_samples, log_wavel))
    # linear extrapolation in log(lambda), at most half a pixel past each end
    slope_lo = (log_wavel[1] - log_wavel[0]) / (x_samples[1] - x_samples[0])
    slope_hi = (log_wavel[-1] - log_wavel[-2]) / (x_samples[-1] - x_samples[-2])
    below = x_pix < x_samples[0]
    above = x_pix > x_samples[-1]
    out = np.where(
        below, np.exp(log_wavel[0] + slope_lo * (x_pix - x_samples[0])), out
    )
    out = np.where(
        above, np.exp(log_wavel[-1] + slope_hi * (x_pix - x_samples[-1])), out
    )
    out = np.where(
        (x_pix < x_samples[0] - 0.5) | (x_pix > x_samples[-1] + 0.5), np.nan, out
    )
    return out


def column_wavelengths(solution: WavelSolution, x0: int, n_x: int) -> dict:
    """
    Wavelengths of the detector columns x0 .. x0 + n_x - 1 (e.g. of a readout cutout),
    interpolated from the solution's per-column wavelengths (see wavel_at_x).

    Returns:
        {"x_col_pix":  (n_x,) column centres x0 + j + 0.5 (continuous pix),
         "wavel_cen":  (n_x,) um at the column centre (NaN off the trace),
         "wavel_lo", "wavel_hi":  (n_x,) um at the column's edges x and x + 1,
         "on_trace":   (n_x,) bool, True where the column centre has a wavelength}
    """
    x_lo = x0 + np.arange(n_x, dtype=float)
    wavel_cen = wavel_at_x(solution, x_lo + 0.5)
    return {
        "x_col_pix": x_lo + 0.5,
        "wavel_cen": wavel_cen,
        "wavel_lo": wavel_at_x(solution, x_lo),
        "wavel_hi": wavel_at_x(solution, x_lo + 1.0),
        "on_trace": np.isfinite(wavel_cen),
    }


def apply_wavel_solution(
    subsidiary_spectra_adu: Dict[str, Dict[str, u.Quantity]],
    solution: WavelSolution,
    extracted_errors_adu: Dict[str, Dict[str, u.Quantity]] | None = None,
    x_col_pix: Dict[str, np.ndarray] | None = None,
) -> Dict[str, dict]:
    """
    Put the per-column extracted spectra on the wavelength solution: each detector
    column gets the wavelength interpolated at its centre and edges (wavel_at_x).

    Args:
        subsidiary_spectra_adu: {channel: {component: (n_dc, n_readouts, n_cols) ADU}}
        solution: the wavelength solution (per-column wavelengths, plus the bins)
        extracted_errors_adu: optional {channel: {"error": (n_dc, n_readouts,
            n_cols) ADU, ...}} (Sharp & Birchall only)
        x_col_pix: {channel: (n_cols,) detector x of each extracted column's centre}

    Returns:
        {channel: {
            "x_col_pix": (n_cols,) column centres (pix),
            "wavel", "wavel_lo", "wavel_hi", "width": (n_cols,) um, at each column's
                centre and edges (lo/hi at x and x + 1) and hi - lo,
            "x_lo_pix", "x_hi_pix": (n_cols,) pix, each column's edges x and x + 1,
            "spectra_adu": {component: (n_dc, n_readouts, n_cols) ADU per column},
            "spectra_adu_per_um": {component: same / column width, ADU / um},
            "error_adu", "error_adu_per_um": total-spectrum 1-sigma, or None,
            "bins": the solution's wavelength bins, for resampling downstream (not
                used by the extraction): {"wavel_lo", "wavel_cen", "wavel_hi",
                "width": (n_bins,) um, "x_lo_pix", "x_hi_pix": (n_bins,) pix or None},
        }}

    Raises ValueError if a channel's number of columns differs from its x_col_pix.
    """
    extracted_errors_adu = extracted_errors_adu or {}
    x_col_pix = x_col_pix or {}
    bins = {
        "wavel_lo": solution.wavel_lo,
        "wavel_cen": solution.wavel_cen,
        "wavel_hi": solution.wavel_hi,
        "width": solution.width,
        "x_lo_pix": solution.x_lo,
        "x_hi_pix": solution.x_hi,
    }
    out: Dict[str, dict] = {}
    for channel_name, spectra in subsidiary_spectra_adu.items():
        if channel_name not in x_col_pix:
            raise ValueError(
                f"No column positions (x_col_pix) given for channel {channel_name}"
            )
        x_cen = np.asarray(x_col_pix[channel_name], dtype=float)
        for component, spectrum in spectra.items():
            if spectrum.shape[-1] != x_cen.size:
                raise ValueError(
                    f"{channel_name}/{component} has {spectrum.shape[-1]} columns, but "
                    f"{x_cen.size} column positions were given"
                )
        wavel_cen = wavel_at_x(solution, x_cen) * u.um
        wavel_lo = wavel_at_x(solution, x_cen - 0.5) * u.um
        wavel_hi = wavel_at_x(solution, x_cen + 0.5) * u.um
        width = wavel_hi - wavel_lo
        error = extracted_errors_adu.get(channel_name, {}).get("error")
        out[channel_name] = {
            "x_col_pix": x_cen,
            "wavel": wavel_cen,
            "wavel_lo": wavel_lo,
            "wavel_hi": wavel_hi,
            "width": width,
            "x_lo_pix": (x_cen - 0.5) * u.pix,
            "x_hi_pix": (x_cen + 0.5) * u.pix,
            "spectra_adu": spectra,
            "spectra_adu_per_um": {
                component: spectrum / width for component, spectrum in spectra.items()
            },
            "error_adu": error,
            "error_adu_per_um": None if error is None else error / width,
            "bins": bins,
        }
    return out


def rebin_columns_to_wavel_bins(
    values: np.ndarray,
    col_lo: np.ndarray,
    col_hi: np.ndarray,
    bin_lo: np.ndarray,
    bin_hi: np.ndarray,
    error: np.ndarray | None = None,
    min_coverage: float = 1.0 - 1e-6,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """
    Flux-conserving rebinning of per-column counts into wavelength bins.

    Each column j's counts are taken to be spread uniformly in wavelength over its
    span [col_lo_j, col_hi_j] (the wavelengths at its x edges). Bin b gets the
    fraction of each column that falls inside [bin_lo_b, bin_hi_b]:

        W[b, j] = overlap([bin_lo_b, bin_hi_b], [col_lo_j, col_hi_j]) / (col_hi_j - col_lo_j)
        binned[..., b] = sum_j W[b, j] values[..., j]

    Errors are propagated as sqrt(sum_j W[b, j]^2 error[..., j]^2), neglecting
    correlations between neighbouring columns.

    Args:
        values: (..., n_cols) counts per column (plain array, any unit)
        col_lo, col_hi: (n_cols,) wavelengths of each column's edges (either order;
            NaN columns, e.g. off the trace, get zero weight)
        bin_lo, bin_hi: (n_bins,) wavelength-bin edges, same unit as col_lo/col_hi
        error: optional (..., n_cols) 1-sigma per column
        min_coverage: bins whose wavelength range is covered by columns to less than
            this fraction are set to NaN

    Returns:
        (binned (..., n_bins), binned_error (..., n_bins) or None, coverage (n_bins,))
    """
    col_lo = np.asarray(col_lo, dtype=float)
    col_hi = np.asarray(col_hi, dtype=float)
    lo = np.fmin(col_lo, col_hi)
    hi = np.fmax(col_lo, col_hi)
    valid = np.isfinite(lo) & np.isfinite(hi) & (hi > lo)
    lo = np.where(valid, lo, 0.0)
    hi = np.where(valid, hi, 0.0)
    bin_lo = np.asarray(bin_lo, dtype=float)
    bin_hi = np.asarray(bin_hi, dtype=float)

    # (n_bins, n_cols) wavelength overlap of each bin with each column
    overlap = np.clip(
        np.minimum(bin_hi[:, None], hi[None, :])
        - np.maximum(bin_lo[:, None], lo[None, :]),
        0.0,
        None,
    )
    overlap[:, ~valid] = 0.0
    span = np.where(valid, hi - lo, 1.0)
    weights = overlap / span[None, :]
    coverage = overlap.sum(axis=1) / (bin_hi - bin_lo)

    values = np.asarray(values, dtype=float)
    # NaN columns carry zero weight; keep their NaNs from poisoning the sums
    binned = np.where(valid, values, 0.0) @ weights.T
    binned_error = None
    if error is not None:
        error = np.asarray(error, dtype=float)
        binned_error = np.sqrt(np.where(valid, error, 0.0) ** 2 @ (weights**2).T)

    short = coverage < min_coverage
    if np.any(short):
        logger.warning(
            "%d of %d wavelength bins are not fully covered by extracted columns "
            "(min coverage %.3f); setting them to NaN",
            int(short.sum()),
            short.size,
            float(coverage.min()),
        )
        binned[..., short] = np.nan
        if binned_error is not None:
            binned_error[..., short] = np.nan
    return binned, binned_error, coverage
