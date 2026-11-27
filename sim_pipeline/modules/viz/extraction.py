"""Plots of spectra extracted from the detector readouts."""

from __future__ import annotations

import logging
from typing import Callable, Dict, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

from ..utils.helpers.formatting import format_astro_source_label, format_plot_title
from ..utils.types import ConfigLike

logger = logging.getLogger(__name__)


def _wavel_pixel_transforms(
    entry: dict,
) -> Tuple[Callable, Callable] | None:
    """
    (wavelength um -> detector x pix, detector x pix -> wavelength um) from the
    extracted columns' wavelength and x edges, interpolating linearly in log(lambda) (as the wavelength
    solution does); None if the entry has no x positions.
    """
    x_lo, x_hi = entry.get("x_lo_pix"), entry.get("x_hi_pix")
    if x_lo is None or x_hi is None:
        return None
    x_edges = np.append(x_lo.to_value("pix"), x_hi.to_value("pix")[-1])
    wavel_edges_um = np.append(
        entry["wavel_lo"].to_value("um"), entry["wavel_hi"].to_value("um")[-1]
    )
    log_wavel_edges = np.log(wavel_edges_um)

    def wavel_to_pix(wavel_um):
        # matplotlib may probe non-positive limits; keep the log finite
        log_w = np.log(np.clip(np.asarray(wavel_um, dtype=float), 1e-12, None))
        return np.interp(log_w, log_wavel_edges, x_edges)

    def pix_to_wavel(x_pix):
        x_pix = np.asarray(x_pix, dtype=float)
        return np.exp(np.interp(x_pix, x_edges, log_wavel_edges))

    return wavel_to_pix, pix_to_wavel


def plot_extraction_profile(profile_info: dict, out_path: str) -> None:
    """
    FYI plot of the extraction profile on a readout cutout: the 2D profile (with
    its dimensions), its cross-section across the trace (pixel weights and the
    underlying Gaussian), and its cut along the trace.

    Args:
        profile_info: OutputChannel.extraction_profile ({"profile": (n_y, n_x),
            "y0", "x0", "center_y", "sigma_y", "method"})
        out_path: .png path
    """
    from scipy.stats import norm

    profile = np.asarray(profile_info["profile"], dtype=float)
    y0, x0 = int(profile_info["y0"]), int(profile_info["x0"])
    center_y, sigma_y = float(profile_info["center_y"]), float(profile_info["sigma_y"])
    n_y, n_x = profile.shape
    on_trace = profile.sum(axis=0) > 0
    trace_cols = x0 + np.flatnonzero(on_trace)
    rows = y0 + np.arange(n_y)
    cross_section = profile[:, np.flatnonzero(on_trace)[0]] if on_trace.any() else profile[:, 0]
    i_peak_row = int(np.argmax(cross_section))

    fig = plt.figure(figsize=(16, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.6])

    # 2D profile on the cutout, in full-frame pixel coordinates
    ax_img = fig.add_subplot(grid[0, :])
    im = ax_img.imshow(
        profile,
        origin="lower",
        aspect="auto",
        extent=[x0, x0 + n_x, y0, y0 + n_y],
        cmap="viridis",
        interpolation="nearest",
    )
    for y_line, style in ((center_y, "-"), (center_y - sigma_y, ":"), (center_y + sigma_y, ":")):
        ax_img.axhline(y_line, color="w", ls=style, lw=1)
    fig.colorbar(im, ax=ax_img, fraction=0.03, pad=0.01, label="profile weight")
    ax_img.set_xlabel("Detector x (pixel; column k spans k to k+1)")
    ax_img.set_ylabel("Detector y (row)")
    ax_img.set_title(
        f"Extraction profile on the readout cutout: {n_y} rows x {n_x} columns "
        f"(y {y0}..{y0 + n_y - 1}, x {x0}..{x0 + n_x - 1}); "
        f"on-trace columns {trace_cols.min()}..{trace_cols.max()} ({trace_cols.size})"
        if trace_cols.size
        else f"Extraction profile on the readout cutout: {n_y} x {n_x} (no on-trace columns)",
        fontsize=11,
    )

    # cross-section across the trace (y)
    ax_y = fig.add_subplot(grid[1, 0])
    ax_y.bar(rows + 0.5, cross_section, width=1.0, color="C0", alpha=0.5, edgecolor="C0",
             label="pixel weight (Gaussian integrated over the row)")
    y_fine = np.linspace(y0, y0 + n_y, 1000)
    ax_y.plot(y_fine, norm.pdf(y_fine, center_y, sigma_y), color="k", lw=1.2,
              label="Gaussian density (per pix)")
    ax_y.axvline(center_y, color="k", ls="--", lw=0.8)
    ax_y.set_xlabel("Detector y (row k spans k to k+1)")
    ax_y.set_ylabel("weight")
    ax_y.set_title(
        f"Cross-section across the trace: centre y = {center_y:g}, sigma = {sigma_y:g} "
        f"pix (FWHM {2.3548 * sigma_y:.3g} pix)",
        fontsize=10,
    )
    ax_y.legend(fontsize=8, loc="upper right")
    ax_y.grid(alpha=0.3)

    # cut along the trace (x), at the row with the largest weight
    ax_x = fig.add_subplot(grid[1, 1])
    ax_x.step(x0 + np.arange(n_x) + 0.5, profile[i_peak_row], where="mid", color="C1")
    ax_x.set_xlabel("Detector x (pixel; column k spans k to k+1)")
    ax_x.set_ylabel("weight")
    ax_x.set_title(
        f"Cut along the trace at row {rows[i_peak_row]} (constant on the trace; 0 off it)",
        fontsize=10,
    )
    ax_x.grid(alpha=0.3)

    fig.suptitle(
        f"Extended Gaussian extraction profile ({profile_info.get('method', '')}); "
        "normalized to 1 down each on-trace column",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved extraction profile plot to %s", out_path)


def plot_extracted_spectra(
    spectra_with_wavel: Dict[str, dict],
    config: ConfigLike,
    out_path: str,
    dc_rates: Sequence[float] | np.ndarray | None = None,
    angle_deg: float | None = None,
    extraction_method: str | None = None,
    i_dc: int = 0,
    i_readout: int = 0,
) -> None:
    """
    One panel per output channel: the extracted spectrum (ADU per detector column, one
    readout) against wavelength from the wavelength solution, per component (thin
    lines) and summed over components (black), with the 1-sigma band of the total if
    the extraction gave errors. If the entries have the columns' detector x
    positions, a secondary (top) axis gives the pixel column along the spectrum.

    Args:
        spectra_with_wavel: output of wavel_solution.apply_wavel_solution
        config: for the plot title
        out_path: .png path
        dc_rates: dark-current values (e-/pix/s) of the first spectrum axis, for the
            label
        angle_deg: rotation angle, for the title
        extraction_method: for the title
        i_dc, i_readout: which dark-current value and readout to show
    """
    channel_names = list(spectra_with_wavel)
    n_cols = 2
    n_rows = max(int(np.ceil(len(channel_names) / n_cols)), 1)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(18, 5.5 * n_rows), squeeze=False, sharex=True
    )

    dc_values = None if dc_rates is None else np.atleast_1d(dc_rates)
    if dc_values is not None and dc_values.size > i_dc:
        dc_label = f"DC = {float(dc_values[i_dc]):g} e-/pix/s"
    else:
        dc_label = f"DC index {i_dc}"

    for ax, channel_name in zip(axes.ravel(), channel_names):
        entry = spectra_with_wavel[channel_name]
        wavel_um = entry["wavel"].to_value("um")
        total = None
        positive_values = []  # positive values of every curve, to set the log y-range
        for component, spectrum in entry["spectra_adu"].items():
            values = np.asarray(spectrum[i_dc, i_readout].to_value("adu"), dtype=float)
            total = values.copy() if total is None else total + values
            positive_values.append(values[values > 0])
            label = format_astro_source_label(component)
            if np.all(values == 0):
                label += " (all zero)"
            ax.plot(wavel_um, values, drawstyle="steps-mid", lw=1.0, label=label)
        if total is not None:
            ax.plot(
                wavel_um, total, drawstyle="steps-mid", color="k", lw=2.0, label="Total"
            )
            positive_values.append(total[total > 0])
            error = entry.get("error_adu")
            if error is not None:
                sigma = np.asarray(error[i_dc, i_readout].to_value("adu"), dtype=float)
                ax.fill_between(
                    wavel_um,
                    total - sigma,
                    total + sigma,
                    step="mid",
                    color="k",
                    alpha=0.2,
                    label="Total ± 1σ",
                )

            # log y-scale, spanning the faintest positive component (e.g. the
            # exoplanet next to the star) up to the brightest curve. Zero and negative
            # values cannot be shown on a log axis (all-zero components are flagged
            # in the legend); the lower edge is floored at 1e-15 x the maximum so
            # rounding-level values do not stretch the axis over many decades
            positive = np.concatenate(positive_values)
            if positive.size:
                y_max = positive.max()
                y_min = max(positive.min(), y_max * 1e-15)
                ax.set_yscale("log")
                ax.set_ylim(y_min / 2, y_max * 2)

        # secondary x axis: detector pixel column along the spectrum
        transforms = _wavel_pixel_transforms(entry)
        if transforms is not None:
            secax = ax.secondary_xaxis("top", functions=transforms)
            secax.set_xlabel("Detector x (pixel; column k spans k to k+1)", fontsize=10)
            secax.minorticks_on()
            ax.set_title(channel_name, fontsize=14, pad=28)
        else:
            ax.set_title(channel_name, fontsize=14)
        ax.set_ylabel("ADU per detector column (one readout)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9, loc="best")
    for ax in axes[-1]:
        ax.set_xlabel("Wavelength (µm), from the wavelength solution")
    for ax in axes.ravel()[len(channel_names) :]:
        ax.set_visible(False)

    base_title = "Extracted spectra"
    if extraction_method:
        base_title += f" ({extraction_method})"
    if angle_deg is not None:
        base_title += f", angle {angle_deg:.2f} deg"
    base_title += f", readout {i_readout}, {dc_label}"
    fig.suptitle(
        format_plot_title(base_title, config),
        fontsize=11,
        family="monospace",
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved plot of extracted spectra vs. wavelength to %s", out_path)
