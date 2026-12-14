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


# the three blocks of plot_extracted_spectra: (key, heading, background colour)
SPECTRA_BLOCKS = (
    (
        "sim_truth",
        "SIM - per-source truth: each source's ADU per column, summed straight down its "
        "noiseless per-source frame (no extraction; not a measurement)",
        "#eef3fa",
    ),
    (
        "sim_extracted",
        "SIM - per-source extraction: each noiseless per-source frame extracted "
        "separately (for checking; not a measurement)",
        "#f6f0fa",
    ),
    (
        "extracted",
        "EXTRACTED - from the true readout (all ADU contributions summed): what the "
        "pipeline measures, one spectrum per channel",
        "#ffffff",
    ),
)


def _value_adu(spectrum, i_dc: int | None, i_readout: int) -> np.ndarray:
    """One readout (and DC slice, if the spectrum has a DC axis) as float ADU."""
    values = spectrum.to_value("adu") if hasattr(spectrum, "to_value") else spectrum
    values = np.asarray(values, dtype=float)
    return values[i_dc, i_readout] if i_dc is not None else values[i_readout]


def _channel_curves(entry: dict, block: str, i_dc: int, i_readout: int):
    """
    The curves of one channel in one block: a list of (label, values, style), and
    the 1-sigma (or None) for the extracted block. Returns None if the entry lacks
    that block's data.
    """
    curves = []
    if block in ("sim_truth", "sim_extracted"):
        if block == "sim_truth":
            spectra, tag, dc = entry.get("sim_truth_adu") or {}, "sim truth", i_dc
        else:
            spectra, tag, dc = entry["spectra_adu"], "sim extracted", i_dc
        if not spectra:
            return None
        total = None
        for component, spectrum in spectra.items():
            values = _value_adu(spectrum, dc, i_readout)
            total = values.copy() if total is None else total + values
            label = f"{tag}: {format_astro_source_label(component)}"
            if np.all(values == 0):
                label += " (all zero)"
            curves.append((label, values, {"lw": 1.0}))
        curves.append((f"{tag}: total", total, {"lw": 2.0, "color": "0.3", "ls": "--"}))
        return curves, None

    readout = entry.get("extracted_readout_adu")
    if readout is not None:
        values = _value_adu(readout, i_dc, i_readout)
        label = "extracted (true readout: measured, with noise)"
    else:
        # no true readout given: the sum of the per-source extractions (identical
        # for this linear extraction)
        values = sum(
            _value_adu(spectrum, i_dc, i_readout)
            for spectrum in entry["spectra_adu"].values()
        )
        label = "extracted (sum of per-source; no true readout)"
    curves.append((label, values, {"lw": 2.0, "color": "k"}))
    error = entry.get("error_adu")
    sigma = None if error is None else _value_adu(error, i_dc, i_readout)
    return curves, sigma


def _draw_spectra_panel(ax, entry, channel_name, curves, sigma, title_prefix):
    """Draw one panel: the curves (log y), the 1-sigma band, the pixel axis."""
    wavel_um = entry["wavel"].to_value("um")
    positive_values = []
    for label, values, style in curves:
        ax.plot(wavel_um, values, drawstyle="steps-mid", label=label, **style)
        positive_values.append(values[values > 0])
    if sigma is not None:
        main = curves[0][1]
        ax.fill_between(
            wavel_um,
            main - sigma,
            main + sigma,
            step="mid",
            color="k",
            alpha=0.2,
            label="± 1σ (modelled)",
        )
        # the band is too thin to see on a log axis next to the spectrum, so also
        # plot sigma itself
        ax.plot(
            wavel_um,
            sigma,
            drawstyle="steps-mid",
            color="C3",
            lw=1.2,
            ls=":",
            label="1σ (modelled)",
        )
        positive_values.append(sigma[sigma > 0])
    # log y-scale, spanning the faintest positive curve (e.g. the exoplanet next to
    # the star) up to the brightest. Zero and negative values cannot be shown on a log
    # axis (all-zero components are flagged in the legend); the lower edge is floored
    # at 1e-15 x the maximum so rounding-level values do not stretch the axis
    positive = np.concatenate(positive_values) if positive_values else np.array([])
    if positive.size:
        y_max = positive.max()
        y_min = max(positive.min(), y_max * 1e-15)
        ax.set_yscale("log")
        ax.set_ylim(y_min / 2, y_max * 2)

    # secondary x axis: detector pixel column along the spectrum
    transforms = _wavel_pixel_transforms(entry)
    title = f"{title_prefix}: {channel_name}"
    if transforms is not None:
        secax = ax.secondary_xaxis("top", functions=transforms)
        secax.set_xlabel("Detector x (pixel; column k spans k to k+1)", fontsize=9)
        secax.minorticks_on()
    ax.set_title(title, fontsize=12)
    ax.set_ylabel("ADU per detector column\n(one readout)")
    ax.set_xlabel("Wavelength (µm), from the wavelength solution")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")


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
    Spectra of one readout vs. wavelength (ADU per detector column), in up to three
    blocks of one panel per output channel, each block with its own heading and
    background (see SPECTRA_BLOCKS):

        SIM - per-source truth       entry["sim_truth_adu"]: each source summed
                                     straight down its noiseless per-source frame, and
                                     their total (skipped if absent)
        SIM - per-source extraction  entry["spectra_adu"]: each per-source frame
                                     extracted separately, and their total
        EXTRACTED                    entry["extracted_readout_adu"]: the spectrum
                                     extracted from the true readout (one curve per
                                     channel; else the per-source sum), with the
                                     modelled 1-sigma band (entry["error_adu"]) if any

    If the entries have the columns' detector x positions, a secondary (top) axis
    gives the pixel column along the spectrum.

    Args:
        spectra_with_wavel: output of wavel_solution.apply_wavel_solution (plus the
            optional "sim_truth_adu" / "extracted_readout_adu" keys)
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
    n_ch_rows = max(int(np.ceil(len(channel_names) / n_cols)), 1)
    blocks = [
        block
        for block in SPECTRA_BLOCKS
        if all(
            _channel_curves(spectra_with_wavel[name], block[0], i_dc, i_readout)
            is not None
            for name in channel_names
        )
    ]

    dc_values = None if dc_rates is None else np.atleast_1d(dc_rates)
    if dc_values is not None and dc_values.size > i_dc:
        dc_label = f"DC = {float(dc_values[i_dc]):g} e-/pix/s"
    else:
        dc_label = f"DC index {i_dc}"

    fig = plt.figure(
        figsize=(18, 5.5 * n_ch_rows * len(blocks) + 4.5), layout="constrained"
    )
    # header (run parameters) on top, then the blocks
    header_fig, *block_figs = fig.subfigures(
        len(blocks) + 1, 1, height_ratios=[0.8] + [n_ch_rows] * len(blocks)
    )
    base_title = "Spectra"
    if extraction_method:
        base_title += f" (extraction: {extraction_method})"
    if angle_deg is not None:
        base_title += f", angle {angle_deg:.2f} deg"
    base_title += f", readout {i_readout}, {dc_label}"
    header_fig.text(
        0.01,
        0.98,
        format_plot_title(base_title, config),
        fontsize=10,
        family="monospace",
        va="top",
        ha="left",
    )

    for (block, heading, colour), subfig in zip(blocks, block_figs):
        subfig.set_facecolor(colour)
        subfig.suptitle(heading, fontsize=13, fontweight="bold", x=0.01, ha="left")
        axes = subfig.subplots(n_ch_rows, n_cols, squeeze=False)
        prefix = {"sim_truth": "SIM truth", "sim_extracted": "SIM extracted"}.get(
            block, "EXTRACTED"
        )
        for ax, channel_name in zip(axes.ravel(), channel_names):
            entry = spectra_with_wavel[channel_name]
            curves, sigma = _channel_curves(entry, block, i_dc, i_readout)
            _draw_spectra_panel(ax, entry, channel_name, curves, sigma, prefix)
        for ax in axes.ravel()[len(channel_names) :]:
            ax.set_visible(False)

    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    logger.info(
        "Saved plot of spectra vs. wavelength (%s) to %s",
        ", ".join(block[0] for block in blocks),
        out_path,
    )


def plot_true_readouts(
    images_by_channel: Dict[str, np.ndarray],
    origins_by_channel: Dict[str, Tuple[int, int]],
    out_path: str,
    angle_deg: float | None = None,
) -> None:
    """
    FYI plot of the true readouts (all ADU contributions summed, as the detector
    records them): one panel per channel, the readout cutout in ADU on a log colour
    scale, in full-frame pixel coordinates.

    Args:
        images_by_channel: {channel name: (ny, nx) ADU} (one readout)
        origins_by_channel: {channel name: (y0, x0)} cutout lower-left pixel
        out_path: .png path
        angle_deg: rotation angle, for the title
    """
    from matplotlib.colors import LogNorm

    names = list(images_by_channel)
    n_cols = 2
    n_rows = max(int(np.ceil(len(names) / n_cols)), 1)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(18, 3.2 * n_rows + 1.2), squeeze=False
    )
    for ax, name in zip(axes.ravel(), names):
        image = np.asarray(images_by_channel[name], dtype=float)
        y0, x0 = origins_by_channel[name]
        n_y, n_x = image.shape
        positive = image[image > 0]
        norm = (
            # at most 6 decades below the peak, so near-zero slivers (e.g. a barely
            # illuminated end column) do not flatten the trace's own structure
            LogNorm(vmin=max(positive.min(), positive.max() * 1e-6), vmax=positive.max())
            if positive.size
            else None
        )
        im = ax.imshow(
            np.where(image > 0, image, np.nan),
            origin="lower",
            aspect="auto",
            extent=[x0, x0 + n_x, y0, y0 + n_y],
            norm=norm,
            cmap="magma",
            interpolation="nearest",
        )
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, label="ADU")
        ax.set_title(
            f"{name}: {n_y} x {n_x} pix cutout (y {y0}..{y0 + n_y - 1}, "
            f"x {x0}..{x0 + n_x - 1}); total {image.sum():.4g} ADU",
            fontsize=10,
        )
        ax.set_xlabel("Detector x (pixel)")
        ax.set_ylabel("Detector y (row)")
    for ax in axes.ravel()[len(names) :]:
        ax.set_visible(False)
    title = (
        "True readout: the recorded frame (all sources, systematics, dark charge and "
        "noise draws of the enabled detector effects)"
    )
    if angle_deg is not None:
        title += f", angle {angle_deg:.2f} deg"
    fig.suptitle(
        title + ", readout 0; pixels <= 0 blank; colour scale spans <= 6 decades",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved plot of the true readouts to %s", out_path)


def plot_true_readout_effects(
    effect_map_files: Dict[str, str],
    out_path: str,
    angle_deg: float | None = None,
    i_dc: int = 0,
    i_readout: int = 0,
) -> None:
    """
    FYI plot of what each detector effect did, one row per effect (in signal-chain
    order) and one column per channel, for one readout and dark-current value: the
    slices i >= 1 of the true_readout_effects_*.fits cubes (readouts.write_effect_maps).

        additive        the change in the recorded frame, ADU, on a linear diverging
                        scale centred on 0 (shared by the row; +-99.5th percentile of
                        |map|, so a few hot pixels or cosmic rays do not wash it out)
        multiplicative  the factor map, centred on 1

    NaN pixels (e.g. bad pixels) are black. Each panel title gives the map's mean
    and standard deviation (for a noise draw,
    the std is the rms that was drawn, in ADU). Nothing is written if no effect is
    switched on.

    Args:
        effect_map_files: {channel name: path to its true_readout_effects_*.fits}
        out_path: .png path
        angle_deg: rotation angle, for the title
        i_dc, i_readout: which dark-current value and readout to show
    """
    from astropy.io import fits

    channels = {}  # {channel: (origin, [(name, kind, unit, (ny, nx) map)])}
    for channel_name, file_name in effect_map_files.items():
        with fits.open(file_name) as hdul:
            header, cube = hdul[0].header, np.asarray(hdul[0].data, dtype=float)
        if cube.ndim == 4:  # no DC axis
            cube = cube[:, np.newaxis]
        slices = [
            (header[f"SLICE{i}"], header[f"KIND{i}"], header.get(f"BUNIT{i}", ""),
             cube[i, i_dc, i_readout])
            for i in range(1, int(header["NSLICE"]))
        ]
        channels[channel_name] = ((int(header["Y0"]), int(header["X0"])), slices)

    effect_rows = [(name, kind) for name, kind, _, _ in next(iter(channels.values()))[1]]
    if not effect_rows:
        logger.info("No detector effects switched on: no effect-map plot written")
        return

    # NaN (bad) pixels in black: the scale's centre is already near-white
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad("k")
    names = list(channels)
    n_rows, n_cols = len(effect_rows), len(names)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.5 * n_cols + 1, 2.4 * n_rows + 1.2), squeeze=False
    )
    for row, (effect_name, kind) in enumerate(effect_rows):
        maps = [channels[name][1][row][3] for name in names]
        finite = np.concatenate([m[np.isfinite(m)].ravel() for m in maps])
        if kind == "multiplicative":
            centre, label = 1.0, "factor"
        else:
            centre, label = 0.0, "ADU"
        lim = np.percentile(np.abs(finite - centre), 99.5) if finite.size else 0.0
        lim = lim or 1.0  # an all-zero (or constant) map: any symmetric range
        for col, name in enumerate(names):
            ax = axes[row, col]
            image = maps[col]
            y0, x0 = channels[name][0]
            n_y, n_x = image.shape
            im = ax.imshow(
                image,
                origin="lower",
                aspect="auto",
                extent=[x0, x0 + n_x, y0, y0 + n_y],
                cmap=cmap,
                vmin=centre - lim,
                vmax=centre + lim,
                interpolation="nearest",
            )
            good = image[np.isfinite(image)]
            stats = (
                f"mean {good.mean():.3g}, std {good.std():.3g}"
                if good.size
                else "all NaN"
            )
            n_nan = image.size - good.size
            if n_nan:
                stats += f", {n_nan} NaN"
            ax.set_title(f"{name}: {effect_name} ({kind})\n{stats} {label}", fontsize=9)
            if row == n_rows - 1:
                ax.set_xlabel("Detector x (pixel)")
            if col == 0:
                ax.set_ylabel("Detector y (row)")
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.01, label=label)

    title = "What each detector effect did (signal-chain order, top to bottom)"
    if angle_deg is not None:
        title += f", angle {angle_deg:.2f} deg"
    fig.suptitle(
        f"{title}, readout {i_readout}, DC index {i_dc}; additive: change in the "
        "recorded frame (ADU), multiplicative: factor",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved plot of the detector effect maps to %s", out_path)


def plot_extracted_column_vs_binned(
    extracted_spectra_adu: Dict[str, dict],
    out_path: str,
    angle_deg: float | None = None,
    i_dc: int = 0,
    i_readout: int = 0,
    dc_rates: Sequence[float] | None = None,
) -> None:
    """
    FYI plot of each channel's extracted spectrum (from its true readout), one panel
    per channel, with the per-column and the binned versions overplotted.

    The two are on different samplings (a wavelength bin spans ~2 detector columns),
    so both are shown per unit wavelength (ADU / um): each column's ADU divided by
    its wavelength span, each bin's ADU divided by its width. A flux-conserving
    rebinning then makes the binned steps the average of the column steps under them.
    Shaded bands are +/- 1 sigma where an error exists (Sharp & Birchall).

    Args:
        extracted_spectra_adu: {channel: {"per_column": {...}, "binned": {...}}}
            (see InstrumentDepTerms.extract_spectra_from_readouts)
        out_path: .png path
        angle_deg: rotation angle, for the title
        i_dc, i_readout: which dark-current value and readout to plot
        dc_rates: dark-current values (e-/pix/s), for the title
    """
    names = list(extracted_spectra_adu)
    n_cols = 2
    n_rows = max(int(np.ceil(len(names) / n_cols)), 1)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(16, 4.2 * n_rows + 1.0), squeeze=False
    )

    for ax, name in zip(axes.ravel(), names):
        per_column = extracted_spectra_adu[name]["per_column"]
        binned = extracted_spectra_adu[name]["binned"]

        # per column: ADU / um over each column's wavelength span
        col_lo = per_column["wavel_lo"].to_value("um")
        col_hi = per_column["wavel_hi"].to_value("um")
        col_width = np.abs(col_hi - col_lo)
        col_adu = per_column["adu"].to_value("adu")[i_dc, i_readout]
        col_density = col_adu / col_width
        # column edges in increasing wavelength order for the step plot
        order = np.argsort(per_column["wavel"].to_value("um"))
        col_edges = np.append(np.fmin(col_lo, col_hi)[order], np.fmax(col_lo, col_hi)[order][-1])

        # binned: ADU / um over each bin's width
        bin_lo = binned["wavel_lo"].to_value("um")
        bin_hi = binned["wavel_hi"].to_value("um")
        bin_width = binned["width"].to_value("um")
        bin_adu = binned["adu"].to_value("adu")[i_dc, i_readout]
        bin_density = bin_adu / bin_width
        bin_order = np.argsort(bin_lo)
        bin_edges = np.append(bin_lo[bin_order], bin_hi[bin_order][-1])

        ax.stairs(
            col_density[order], col_edges, color="tab:blue", lw=1.0, baseline=None,
            label=f"per column ({len(col_adu)} columns)",
        )
        ax.stairs(
            bin_density[bin_order], bin_edges, color="k", lw=1.6, baseline=None,
            label=f"binned ({np.isfinite(bin_adu).sum()} of {len(bin_adu)} bins filled)",
        )

        # +/- 1 sigma bands (S&B only)
        if per_column.get("error_adu") is not None:
            col_sigma = per_column["error_adu"].to_value("adu")[i_dc, i_readout] / col_width
            ax.stairs(
                (col_density + col_sigma)[order], col_edges,
                baseline=(col_density - col_sigma)[order],
                fill=True, color="tab:blue", alpha=0.25, label="per column +/- 1 sigma",
            )
        if binned.get("error_adu") is not None:
            bin_sigma = binned["error_adu"].to_value("adu")[i_dc, i_readout] / bin_width
            ax.stairs(
                (bin_density + bin_sigma)[bin_order], bin_edges,
                baseline=(bin_density - bin_sigma)[bin_order],
                fill=True, color="grey", alpha=0.35, label="binned +/- 1 sigma",
            )

        # log y if the spectrum is positive (it spans decades across the band)
        finite = np.concatenate([col_density, bin_density])
        positive = finite[np.isfinite(finite) & (finite > 0)]
        if positive.size:
            ax.set_yscale("log")
            ax.set_ylim(max(positive.min(), positive.max() * 1e-15) / 2, positive.max() * 2)

        total_col = np.nansum(col_adu)
        total_bin = np.nansum(bin_adu)
        ax.set_title(
            f"{name}: total {total_col:.5g} ADU per column, {total_bin:.5g} ADU binned",
            fontsize=10,
        )
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylabel("ADU / um")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    for ax in axes.ravel()[len(names) :]:
        ax.set_visible(False)

    title = "Extracted spectrum (true readout): per column vs. binned, shown as ADU / um"
    if angle_deg is not None:
        title += f"; angle {angle_deg:.2f} deg"
    title += f"; readout {i_readout}"
    if dc_rates is not None and len(dc_rates) > i_dc:
        title += f"; dark current {float(dc_rates[i_dc]):.3g} e-/pix/s"
    fig.suptitle(title + " (unfilled bins blank)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    logger.info("Saved plot of the extracted spectra, per column vs. binned, to %s", out_path)
