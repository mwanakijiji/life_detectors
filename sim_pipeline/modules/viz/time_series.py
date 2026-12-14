"""2D plots (and FITS equivalents) of extracted counts vs. wavelength and time (frame /
angle), per channel and for the chopped (dark output 3 - dark output 4) signal."""

from __future__ import annotations

import logging
import os
from typing import List, Sequence

import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, NullFormatter

from ..utils.helpers.formatting import format_astro_source_label, format_plot_title
from ..utils.helpers.output_dirs import run_id_from_path
from ..utils.types import ConfigLike

logger = logging.getLogger(__name__)

X_AXIS_CHOICES = ("frame", "time", "angle")
CHOP_PLUS, CHOP_MINUS = "CH3DK", "CH4DK"
# below this |chop| / |CH3DK|, the chopped panel is flagged as cancellation residue
CHOP_RESIDUE_RATIO = 1e-9
# the per-channel panels' log colour scale spans at most this many decades below the peak
LOG_COLOR_DECADES = 6
# default wavelength range (um) of the counts-vs-time plots (overridden by [plotting]
# counts_vs_time_wavel_min_um / counts_vs_time_wavel_max_um)
COUNTS_VS_TIME_WAVEL_RANGE_UM = (4.0, 18.5)


def _x_edges_and_label(cube: dict, x_axis: str) -> tuple[np.ndarray, str]:
    """Edges (n_readouts_total + 1,) along the readout axis, and the axis label."""
    n_total = cube["angle_deg"].size
    if x_axis == "frame":
        return np.arange(n_total + 1) - 0.5, "Frame number"
    if x_axis == "time":
        # frames back to back (no dead time between readouts or angles)
        return (
            np.arange(n_total + 1) * cube["t_frame_s"],
            "Time (s; frames back to back)",
        )
    if x_axis == "angle":
        # each angle's readouts spread evenly over its share of the full rotation
        d_angle = 360.0 / max(cube["n_angles"], 1)
        per_read = d_angle / max(cube["n_readouts_per_angle"], 1)
        starts = cube["angle_deg"] + cube["readout_index"] * per_read
        return np.append(starts, starts[-1] + per_read), "Rotation angle (deg)"
    raise ValueError(f"x_axis must be one of {X_AXIS_CHOICES}; got {x_axis!r}")


def _elapsed_time_edges(cube: dict) -> tuple[np.ndarray, float, str]:
    """
    Edges (n_readouts_total + 1,) of the readouts in total elapsed time, in a unit
    that suits the run length (s, min or h; frames back to back), with the unit's
    length in s and the axis label.
    """
    n_total = cube["angle_deg"].size
    t_frame_s = float(cube["t_frame_s"])
    t_total_s = n_total * t_frame_s
    if t_total_s >= 2 * 3600.0:
        unit_s, unit = 3600.0, "h"
    elif t_total_s >= 2 * 60.0:
        unit_s, unit = 60.0, "min"
    else:
        unit_s, unit = 1.0, "s"
    edges = np.arange(n_total + 1) * t_frame_s / unit_s
    return edges, unit_s, f"Total time elapsed ({unit}; frames back to back)"


def _color_limits(data: np.ndarray, symmetric: bool) -> tuple[float, float]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return -1.0, 1.0
    lo, hi = np.percentile(finite, [1.0, 99.0])
    if symmetric:
        half = max(abs(lo), abs(hi))
        lo, hi = -half, half
    if hi <= lo:  # constant image (e.g. all zero)
        lo, hi = lo - 1.0, hi + 1.0
    return float(lo), float(hi)


def _chop_ratio(chopped: np.ndarray, reference: np.ndarray) -> float:
    """max |chop| / mean |reference channel| (inf if the reference is all zero)."""
    ref = float(np.nanmean(np.abs(reference)))
    if ref == 0.0:
        return float("inf") if np.nanmax(np.abs(chopped)) > 0 else 0.0
    return float(np.nanmax(np.abs(chopped)) / ref)


def _wavel_plot_range(config: ConfigLike | None) -> tuple[float, float]:
    """(min, max) wavelength (um) shown in the counts-vs-time plots: [plotting]
    counts_vs_time_wavel_min_um / _max_um, else COUNTS_VS_TIME_WAVEL_RANGE_UM."""
    wavel_min, wavel_max = COUNTS_VS_TIME_WAVEL_RANGE_UM
    # ConfigParser or a plain {section: {key: value}} dict
    plotting = config["plotting"] if config is not None and "plotting" in config else {}
    wavel_min = float(plotting.get("counts_vs_time_wavel_min_um", wavel_min))
    wavel_max = float(plotting.get("counts_vs_time_wavel_max_um", wavel_max))
    if not wavel_max > wavel_min > 0:
        raise ValueError(
            f"counts-vs-time wavelength range must satisfy 0 < min < max; got "
            f"{wavel_min} .. {wavel_max} um"
        )
    return float(wavel_min), float(wavel_max)


def _crop_wavelengths(cube: dict, wavel_min: float, wavel_max: float) -> dict:
    """A shallow copy of the cube keeping only the wavelength rows (columns) that
    overlap [wavel_min, wavel_max] um; the whole cube if none do (with a warning)."""
    keep = (cube["wavel_hi"] > wavel_min) & (cube["wavel_lo"] < wavel_max)
    if not np.any(keep):
        logger.warning(
            "No extracted wavelengths in %.2f .. %.2f um (data span %.2f .. %.2f um); "
            "plotting the full range",
            wavel_min,
            wavel_max,
            float(np.min(cube["wavel_lo"])),
            float(np.max(cube["wavel_hi"])),
        )
        return cube
    cropped = dict(cube)
    for key in ("wavel_lo", "wavel_cen", "wavel_hi", "total_adu"):
        cropped[key] = cube[key][keep]
    cropped["components_adu"] = {
        comp: data[keep] for comp, data in cube["components_adu"].items()
    }
    return cropped


def _run_id(cube: dict) -> str:
    """The cube's run ID (from its header, else from its path)."""
    return cube.get("run_id") or run_id_from_path(cube["file_name"]) or "unknown"


def _provenance_line(cube: dict) -> str:
    """'run: run_<stamp>; log: <file>[, <file>]' for plot titles."""
    logs = ", ".join(cube.get("log_files") or ["unknown"])
    return f"run: {_run_id(cube)}; log: {logs}"


def _panels(
    cube: dict, component: str | None
) -> tuple[str, list[tuple[str, np.ndarray, bool]], str | None]:
    """
    The images shown in the counts-vs-time plot (and written to its FITS equivalent).

    Returns (component label, [(panel title, image (n_bins, n_readouts_total) e-,
    symmetric color range?), ...], chop note or None): one panel per channel, plus the
    chopped CH3DK - CH4DK panel when both channels exist.
    """
    if component is None:
        data_adu = cube["total_adu"]
        comp_label = "Total (all components)"
    else:
        data_adu = cube["components_adu"][component]
        comp_label = format_astro_source_label(component)
    data_e = data_adu * cube["gain"]  # (n_bins, n_readouts_total, n_channels)

    channels = list(cube["channels"])
    panels = [(name, data_e[:, :, i], False) for i, name in enumerate(channels)]
    chop_note = None
    if CHOP_PLUS in channels and CHOP_MINUS in channels:
        plus = data_e[:, :, channels.index(CHOP_PLUS)]
        chopped = plus - data_e[:, :, channels.index(CHOP_MINUS)]
        panels.append((f"Chopped ({CHOP_PLUS} - {CHOP_MINUS})", chopped, True))
        ratio = _chop_ratio(chopped, plus)
        chop_note = f"max|chop| / mean|{CHOP_PLUS}| = {ratio:.2e}"
        if ratio < CHOP_RESIDUE_RATIO:
            chop_note += "\n(cancellation residue only: no real chopped signal)"

    return comp_label, panels, chop_note


def plot_counts_vs_time(
    cube: dict,
    out_path: str,
    component: str | None = None,
    x_axis: str = "frame",
    config: ConfigLike | None = None,
) -> None:
    """
    One panel per detector channel plus one for the chopped signal (CH3DK - CH4DK):
    color = extracted counts (e-, ADU x gain), y = wavelength (um, log scale, short
    wavelengths at the top), x = total elapsed time with the frame number along the
    top (x_axis "frame" or "time"), or the rotation angle (x_axis "angle").

    Args:
        cube: output of extracted_cube.read_extracted_cube
        out_path: .png path
        component: a component name from the cube (e.g. a source name), or None for
            the total (all components incl. dark current)
        x_axis: "frame" or "time" (both: elapsed time below, frame number on top),
            or "angle"
        config: for the plot-title context (optional)

    Channels use a log color scale (at most LOG_COLOR_DECADES below the peak; values
    <= 0 blank), since the counts span decades in wavelength; the chopped panel a
    linear range symmetric about zero, and a text box with max|chop| / mean|CH3DK|
    (flagged as cancellation residue when below CHOP_RESIDUE_RATIO). Panels that are
    zero everywhere are labelled "all zero". Darker = more counts (gray_r).

    Only wavelengths in [plotting] counts_vs_time_wavel_min_um ..
    counts_vs_time_wavel_max_um (default COUNTS_VS_TIME_WAVEL_RANGE_UM) are shown, and
    the colour scales and the chop note are computed from that range only.
    """
    wavel_min, wavel_max = _wavel_plot_range(config)
    cube = _crop_wavelengths(cube, wavel_min, wavel_max)
    comp_label, panels, chop_note = _panels(cube, component)

    # "frame" and "time": elapsed time along the bottom, frame number along the top
    frame_axis_on_top = x_axis in ("frame", "time") and float(cube["t_frame_s"]) > 0
    if frame_axis_on_top:
        x_edges, unit_s, x_label = _elapsed_time_edges(cube)
    else:
        x_edges, x_label = _x_edges_and_label(cube, x_axis)
    y_edges = np.append(cube["wavel_lo"], cube["wavel_hi"][-1])
    # the axis spans the requested range (clipped to the data's wavelengths)
    y_lo = max(wavel_min, float(y_edges.min()))
    y_hi = min(wavel_max, float(y_edges.max()))
    y_ticks = np.geomspace(y_lo, y_hi, 5)

    fig, axes = plt.subplots(
        len(panels), 1, figsize=(14, 2.8 * len(panels)), sharex=True, squeeze=False
    )
    for ax, (title, image, symmetric) in zip(axes[:, 0], panels):
        finite = image[np.isfinite(image)]
        all_zero = finite.size == 0 or not np.any(finite != 0)
        positive = finite[finite > 0]
        if symmetric or all_zero or positive.size == 0:
            # chopped panel (signed), or nothing positive to put on a log scale
            vmin, vmax = _color_limits(image, symmetric)
            mesh = ax.pcolormesh(
                x_edges, y_edges, image, cmap="gray_r", vmin=vmin, vmax=vmax,
                shading="flat",
            )
            cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
            cbar.formatter.set_powerlimits((-2, 3))
            cbar.update_ticks()
        else:
            # log scale: the spectrum spans decades in wavelength; at most
            # LOG_COLOR_DECADES below the peak, values <= 0 blank
            mesh = ax.pcolormesh(
                x_edges,
                y_edges,
                np.where(image > 0, image, np.nan),
                cmap="gray_r",
                norm=LogNorm(
                    vmin=max(positive.min(), positive.max() * 10.0**-LOG_COLOR_DECADES),
                    vmax=positive.max(),
                ),
                shading="flat",
            )
            cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
        cbar.set_label(r"Counts (e$^-$)")
        if all_zero:
            ax.text(
                0.5,
                0.5,
                "all zero (component disabled, placeholder, or DC = 0)",
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=11,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.5"},
            )

        # geometric bins look even on a log axis; short wavelengths at the top
        ax.set_yscale("log")
        ax.set_ylim(y_hi, y_lo)
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{t:.1f}" for t in y_ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(r"Wavelength ($\mu$m)")
        ax.set_title(title, fontsize=12, loc="left")
        if symmetric and chop_note is not None and not all_zero:
            ax.text(
                0.99,
                0.04,
                chop_note,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
                bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "0.5"},
            )
    axes[-1, 0].set_xlabel(x_label)
    if frame_axis_on_top:
        # frame i spans [i, i + 1) t_frame: its number sits at the frame's centre
        frames_per_unit = unit_s / float(cube["t_frame_s"])
        top = axes[0, 0].secondary_xaxis(
            "top",
            functions=(
                lambda t: t * frames_per_unit - 0.5,
                lambda f: (f + 0.5) / frames_per_unit,
            ),
        )
        top.xaxis.set_major_locator(MaxNLocator(integer=True))
        top.set_xlabel("Frame number")

    x_name = "time" if frame_axis_on_top else x_axis
    base_title = (
        f"Extracted counts vs. wavelength and {x_name}: {comp_label}; "
        f"QE = {cube['qe']:.2f}, DC = {cube['dc']:g} e-/pix/s, "
        f"{cube['extraction_method']}\n{_provenance_line(cube)}"
    )
    fig.suptitle(
        format_plot_title(base_title, config) if config is not None else base_title,
        fontsize=11,
        family="monospace",
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved counts-vs-%s plot (%s) to %s", x_axis, comp_label, out_path)


def counts_vs_time_file_name(
    cube_file: str, component: str | None, x_axis: str, ext: str = ".png"
) -> str:
    """extracted_cube_qe_<qe>_dc_<dc>.fits ->
    counts_vs_<x_axis>_qe_<qe>_dc_<dc>_<component or total><ext> (same directory)."""
    base = os.path.basename(cube_file)
    stem = base[: -len(".fits")] if base.endswith(".fits") else base
    stem = stem.replace("extracted_cube", f"counts_vs_{x_axis}", 1)
    return os.path.join(
        os.path.dirname(cube_file), f"{stem}_{component or 'total'}{ext}"
    )


def write_counts_vs_time_fits(
    cube: dict,
    out_path: str,
    component: str | None = None,
    x_axis: str = "frame",
) -> None:
    """
    FITS equivalent of plot_counts_vs_time: the same panels, in e- (ADU x gain).

    HDUs:
        PRIMARY      no data; header with QE, DC, GAIN, TFRAME, EXTRACT, COMPONT,
                     XAXIS, SOURCE (the cube file), RUNID (run directory), LOGFILE
                     (log file name(s): LOGFILE, LOGFILE2, ...) and PANEL<i> = panel
                     EXTNAMEs
        <channel>    one image per channel (e.g. CH1BR), shape (n_bins,
                     n_readouts_total) = (NAXIS2 wavelength, NAXIS1 readout), e-
        CHOPPED      CH3DK - CH4DK (if both exist), with CHOPRAT = max|chop| /
                     mean|CH3DK| in its header
        WAVELENGTH   table: lower_edge, center, upper_edge (um), one row per bin
        XEDGES       table: edge (n_readouts_total + 1) along the x axis (frame
                     number, time in s or rotation angle in deg, per XAXIS)
    """
    comp_label, panels, _ = _panels(cube, component)
    x_edges, x_label = _x_edges_and_label(cube, x_axis)
    channels = list(cube["channels"])

    primary = fits.PrimaryHDU()
    header = primary.header
    header["QE"] = (cube["qe"], "quantum efficiency")
    header["DC"] = (cube["dc"], "dark current (e-/pix/s)")
    header["GAIN"] = (cube["gain"], "e-/ADU (applied: data are in e-)")
    header["TFRAME"] = (cube["t_frame_s"], "frame integration time (s)")
    header["NANGLES"] = cube["n_angles"]
    header["NREADANG"] = (cube["n_readouts_per_angle"], "readouts per angle")
    header["EXTRACT"] = cube["extraction_method"]
    header["COMPONT"] = (component or "total", "component (total = all incl. DC)")
    header["XAXIS"] = (x_axis, x_label)
    header["BUNIT"] = "electron"
    header["SOURCE"] = os.path.basename(cube["file_name"])
    header["RUNID"] = (_run_id(cube), "Run (output directory run_<YYYYMMDDHHMMSS>)")
    for i, log_file in enumerate(cube.get("log_files") or ["unknown"]):
        key = "LOGFILE" if i == 0 else f"LOGFILE{i + 1}"
        header[key] = (log_file, "Log file of the run that made the cube")

    hdus: list = [primary]
    for i_panel, (title, image, _symmetric) in enumerate(panels):
        is_chop = i_panel >= len(channels)
        hdu = fits.ImageHDU(
            data=np.asarray(image, dtype=np.float64),
            name="CHOPPED" if is_chop else channels[i_panel],
        )
        hdu.header["BUNIT"] = "electron"
        hdu.header["PANEL"] = title
        if is_chop:
            plus = panels[channels.index(CHOP_PLUS)][1]
            hdu.header["CHOPRAT"] = (
                _chop_ratio(image, plus),
                f"max|chop| / mean|{CHOP_PLUS}|",
            )
        header[f"PANEL{i_panel}"] = hdu.name
        hdus.append(hdu)

    hdus.append(
        fits.BinTableHDU.from_columns(
            [
                fits.Column(name="lower_edge", format="D", unit="um",
                            array=cube["wavel_lo"]),
                fits.Column(name="center", format="D", unit="um",
                            array=cube["wavel_cen"]),
                fits.Column(name="upper_edge", format="D", unit="um",
                            array=cube["wavel_hi"]),
            ],
            name="WAVELENGTH",
        )
    )
    x_unit = {"frame": "", "time": "s", "angle": "deg"}[x_axis]
    hdus.append(
        fits.BinTableHDU.from_columns(
            [fits.Column(name="edge", format="D", unit=x_unit, array=x_edges)],
            name="XEDGES",
        )
    )
    fits.HDUList(hdus).writeto(out_path, overwrite=True)
    logger.info(
        "Wrote counts-vs-%s FITS (%s) to %s", x_axis, comp_label, out_path
    )


def counts_vs_time_products_for_cubes(
    cube_files: Sequence[str],
    x_axis: str = "frame",
    config: ConfigLike | None = None,
    write_fits: bool = True,
    plot: bool = True,
) -> List[str]:
    """
    For each extracted-spectra cube: the total; and, for the first cube only (the
    components other than dark_current do not depend on DC), every component. Each
    as a .fits (if write_fits) and/or a .png (if plot), side by side.

    Returns the written paths.
    """
    # local import keeps viz free of a core import at module load
    # pylint: disable-next=import-outside-toplevel
    from ..core.calculator.extracted_cube import read_extracted_cube

    written = []
    for i_file, cube_file in enumerate(cube_files):
        cube = read_extracted_cube(cube_file)
        components: List[str | None] = [None]
        if i_file == 0:
            components += list(cube["components_adu"])
        for component in components:
            if write_fits:
                out_path = counts_vs_time_file_name(
                    cube_file, component, x_axis, ext=".fits"
                )
                write_counts_vs_time_fits(
                    cube, out_path, component=component, x_axis=x_axis
                )
                written.append(out_path)
            if plot:
                out_path = counts_vs_time_file_name(cube_file, component, x_axis)
                plot_counts_vs_time(
                    cube, out_path, component=component, x_axis=x_axis, config=config
                )
                written.append(out_path)
    return written


def plot_counts_vs_time_for_cubes(
    cube_files: Sequence[str],
    x_axis: str = "frame",
    config: ConfigLike | None = None,
) -> List[str]:
    """The .png plots only (see counts_vs_time_products_for_cubes); returns their
    paths."""
    return counts_vs_time_products_for_cubes(
        cube_files, x_axis=x_axis, config=config, write_fits=False, plot=True
    )


def plot_binned_photoelectron_cube(
    cube: dict,
    out_path: str,
    config: ConfigLike | None = None,
) -> None:
    """
    FYI plot of a binned photoelectron cube (wavelength, time, channel): one 2D panel
    per channel, colour = photoelectrons per bin per frame (log scale), y = wavelength
    (um, log, short wavelengths at the top), x = time (s, frames back to back).

    Args:
        cube: output of extracted_cube.read_binned_photoelectron_cube
        out_path: .png path
        config: for the plot-title context (optional)

    Each panel has its own colour range (at most 6 decades below its peak); bins not
    fully covered by detector columns (NaN) and counts <= 0 are blank.
    """
    from matplotlib.colors import LogNorm

    counts_e = cube["counts_e"]  # (n_bins, n_times, n_channels)
    channels = list(cube["channels"])
    x_edges = np.append(cube["time_start_s"], cube["time_start_s"][-1] + cube["t_frame_s"])
    y_edges = np.append(cube["wavel_lo"], cube["wavel_hi"][-1])
    y_ticks = np.geomspace(y_edges[0], y_edges[-1], 5)

    n_cols = 2
    n_rows = max(int(np.ceil(len(channels) / n_cols)), 1)
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(16, 4.0 * n_rows + 1.0), squeeze=False
    )
    for i_ch, (ax, name) in enumerate(zip(axes.ravel(), channels)):
        image = counts_e[:, :, i_ch]
        positive = image[np.isfinite(image) & (image > 0)]
        norm = (
            LogNorm(vmin=max(positive.min(), positive.max() * 1e-6), vmax=positive.max())
            if positive.size
            else None
        )
        mesh = ax.pcolormesh(
            x_edges,
            y_edges,
            np.where(np.isfinite(image) & (image > 0), image, np.nan),
            cmap="magma",
            norm=norm,
            shading="flat",
        )
        cbar = fig.colorbar(mesh, ax=ax, pad=0.01)
        cbar.set_label(r"e$^-$ / bin / frame")

        # short wavelengths at the top
        ax.set_yscale("log")
        ax.set_ylim(y_edges[-1], y_edges[0])
        ax.set_yticks(y_ticks)
        ax.set_yticklabels([f"{t:.1f}" for t in y_ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(r"Wavelength ($\mu$m)")
        ax.set_xlabel("Time (s; frames back to back)")
        ax.set_title(
            f"{name}: total {np.nansum(image):.4g} e- over {image.shape[1]} frames",
            fontsize=11,
            loc="left",
        )
    for ax in axes.ravel()[len(channels) :]:
        ax.set_visible(False)

    base_title = (
        f"Binned photoelectron cube (wavelength, time, channel): {len(cube['wavel_cen'])} "
        f"bins x {counts_e.shape[1]} frames ({cube['n_angles']} angles x "
        f"{cube['n_readouts_per_angle']} readouts); QE = {cube['qe']:.2f}; "
        f"{cube['extraction_method']}; no noise, no dark current"
    )
    fig.suptitle(
        format_plot_title(base_title, config) if config is not None else base_title,
        fontsize=11,
        family="monospace",
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved plot of the binned photoelectron cube to %s", out_path)
