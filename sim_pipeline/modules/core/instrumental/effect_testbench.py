"""
Test bench for developing detector effects outside the pipeline (used by the stub
notebooks in dev_notebooks/systematics_stubs/).

It feeds an effect the same input the pipeline's expose_plus_detector_effects stage
gives it (a list of DetectorFrames per channel, e-/pix, timing fields set), checks
that the effect respects the I/O contract, and plots what it did.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import copy
import logging
from typing import Dict, List, Sequence

import numpy as np
from astropy.io import fits

from .channels import FITS_CHANNEL_NAMES
from .detector import SYSTEMATICS_KEY

# component name of the dark charge in readout files written before the dark charge
# moved into instrum_systematics; it is folded into systematics_e when read
_LEGACY_DARK_KEY = "dark_current"
from .effects import DetectorEffect, DetectorFrames

logger = logging.getLogger(__name__)

FramesByChannel = Dict[str, List[DetectorFrames]]

# FITS EXTNAME (CH3DK, ...) -> pipeline channel name (output_3_dark, ...)
_CHANNEL_FROM_EXTNAME = {ext: name for name, ext in FITS_CHANNEL_NAMES.items()}


def frames_from_perfect_readout(
    fits_path: str,
    channel: str = "CH3DK",
    angle_index: int = 0,
    full_frame: bool = True,
    dc_index: int = 0,
) -> List[DetectorFrames]:
    """
    Rebuild one channel's per-readout DetectorFrames from a
    ``perfect_astro_sig_readout_*`` FITS file (written by write_detector_readouts).

    The (n_dc, n_comp, n_read, ny, nx) ADU cube's dark-current slice dc_index is
    converted to e- with the GAIN card; the instrum_systematics component becomes
    ``systematics_e`` (a ``dark_current`` component of older files is added to
    it) and the rest ``source_e``. With
    full_frame=True the cutout is put back at Y0/X0 on a FULLNY x FULLNX frame of
    zeros, so effects using full-detector maps work. ``wavel_um`` is not stored in
    the file and is left None.

    Note: the file holds the noiseless per-component frames *after* the
    expectation-changing effects of that run (e.g. additive_stateless_hot_pixels;
    additive_stateless_dark_current too, which runs late in the chain); the
    noise draws are not in it.
    """
    with fits.open(fits_path) as hdul:
        hdu = hdul[channel]
        header = hdu.header
        cube_adu = np.asarray(hdu.data, dtype=float)
        t_frame_s = float(hdul[0].header.get("TFRAME", 0.0))
    if cube_adu.ndim == 5:
        cube_adu = cube_adu[dc_index]
    dc_rate = float(header.get(f"DC{dc_index}", 0.0))
    gain = float(header.get("GAIN", 1.0))
    components = [header[f"COMP{i}"] for i in range(int(header["NCOMP"]))]
    cube_e = cube_adu * gain

    if full_frame:
        y0, x0 = int(header.get("Y0", 0)), int(header.get("X0", 0))
        n_y_full = int(header.get("FULLNY", cube_e.shape[-2]))
        n_x_full = int(header.get("FULLNX", cube_e.shape[-1]))
        full = np.zeros(cube_e.shape[:2] + (n_y_full, n_x_full))
        full[..., y0 : y0 + cube_e.shape[-2], x0 : x0 + cube_e.shape[-1]] = cube_e
        cube_e = full

    n_readouts = cube_e.shape[1]
    channel_name = _CHANNEL_FROM_EXTNAME.get(channel, channel)
    frames_list = []
    for i in range(n_readouts):
        source_e = {
            comp: cube_e[j, i].copy()
            for j, comp in enumerate(components)
            if comp not in (SYSTEMATICS_KEY, _LEGACY_DARK_KEY)
        }

        def component(name):
            if name in components:
                return cube_e[components.index(name), i].copy()
            return np.zeros(cube_e.shape[-2:])

        frames_list.append(
            DetectorFrames(
                source_e=source_e,
                systematics_e=component(SYSTEMATICS_KEY)
                + component(_LEGACY_DARK_KEY),
                channel_name=channel_name,
                t_frame_s=t_frame_s,
                time_s=(angle_index * n_readouts + i) * t_frame_s,
                angle_index=angle_index,
                readout_index=i,
                dc_index=dc_index,
                dc_rate_e_pix_s=dc_rate,
            )
        )
    logger.info(
        "Loaded %d readout(s) of %s (%s) from %s",
        n_readouts,
        channel,
        ", ".join(components),
        fits_path,
    )
    return frames_list


def synthetic_frames(
    n_readouts: int = 20,
    shape: tuple[int, int] = (64, 256),
    t_frame_s: float = 10.0,
    angle_index: int = 0,
    channel_name: str = "output_3_dark",
    wavel_range_um: tuple[float, float] = (4.0, 18.5),
    trace_sigma_pix: float = 2.0,
    star_peak_e: float = 1.0e4,
    planet_peak_e: float = 50.0,
    seed: int = 0,
) -> List[DetectorFrames]:
    """
    Synthetic frames for testing without a pipeline run: a horizontal Gaussian trace
    (dispersion along x, wavelength increasing with x) with a falling "star"
    spectrum and a faint "exoplanet" whose amplitude is modulated over the readouts
    (like the chopped planet signal). ``wavel_um`` is set on the trace (NaN off it).
    """
    rng = np.random.default_rng(seed)
    n_y, n_x = shape
    y = np.arange(n_y)[:, None]
    wavel_um_col = np.linspace(*wavel_range_um, n_x)
    profile = np.exp(-0.5 * ((y - n_y / 2) / trace_sigma_pix) ** 2)
    profile /= profile.max()
    on_trace = profile > 1e-3
    wavel_um = np.where(on_trace, np.broadcast_to(wavel_um_col, shape), np.nan)
    star_spec = star_peak_e * (wavel_um_col / wavel_um_col[0]) ** -2.0
    planet_spec = planet_peak_e * np.ones(n_x)
    phase = rng.uniform(0, 2 * np.pi)

    frames_list = []
    for i in range(n_readouts):
        modulation = np.sin(2 * np.pi * i / max(n_readouts, 1) + phase)
        frames_list.append(
            DetectorFrames(
                source_e={
                    "star": profile * star_spec[None, :],
                    "exoplanet": profile * planet_spec[None, :] * (1 + modulation) / 2,
                },
                systematics_e=np.zeros(shape),
                channel_name=channel_name,
                t_frame_s=t_frame_s,
                time_s=(angle_index * n_readouts + i) * t_frame_s,
                angle_index=angle_index,
                readout_index=i,
                wavel_um=wavel_um,
            )
        )
    return frames_list


def _as_by_channel(
    frames: Sequence[DetectorFrames] | FramesByChannel,
) -> FramesByChannel:
    if isinstance(frames, dict):
        return frames
    frames = list(frames)
    return {frames[0].channel_name if frames else "": frames}


def run_effect(
    effect: DetectorEffect,
    frames: Sequence[DetectorFrames] | FramesByChannel,
    angle_index: int | None = None,
    begin_angle: bool = True,
) -> tuple[FramesByChannel, FramesByChannel]:
    """
    Apply an effect the way expose_plus_detector_effects does: (begin_angle,) then
    for each channel, each readout in order: effect.apply(frames, readout_index).

    frames: a list of DetectorFrames (one channel) or {channel: list}. The input is
    not modified. Returns (before, after) as {channel: list of DetectorFrames}.
    begin_angle=False continues from the effect's current state (e.g. to see
    persistence carry from one angle into the next).
    """
    before = copy.deepcopy(_as_by_channel(frames))
    after = copy.deepcopy(before)
    if angle_index is None:
        first = next((fl[0] for fl in before.values() if fl), None)
        angle_index = first.angle_index if first is not None else 0
    if begin_angle:
        effect.begin_angle(angle_index)
    for frames_list in after.values():
        for frames_one in frames_list:
            result = effect.apply(frames_one, frames_one.readout_index)
            if result is not None:
                raise TypeError(
                    f"{type(effect).__name__}.apply returned {type(result).__name__}; "
                    "it must modify the frames in place and return None"
                )
    return before, after


def _report(name: str, ok: bool, detail: str, report: dict) -> None:
    report[name] = ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))


def check_effect_io(
    effect: DetectorEffect,
    frames: Sequence[DetectorFrames] | FramesByChannel,
    kind: str = "any",
    rtol: float = 1e-10,
) -> dict:
    """
    Check an effect against the pipeline's I/O contract, printing PASS/FAIL lines.

    kind: "additive" (source_e must be untouched), "multiplicative" (every
    component scaled by the same per-pixel factor) or "any".

    Always checks: apply returns None; the same source names, shapes and float
    dtype come out (sources, systematics_e, and measured_e if set); all
    values finite; re-running after begin_angle gives the same result (reproducible
    with the seed); and, for a stateful effect, that its history is kept per
    channel. Returns {check name: passed}.
    """
    report: dict = {}
    by_channel = _as_by_channel(frames)
    try:
        before, after = run_effect(effect, by_channel)
    except Exception as err:  # report rather than raise, for the notebooks
        _report("apply runs and returns None", False, repr(err), report)
        return report
    _report("apply runs and returns None", True, "", report)

    same_layout, finite, detail = True, True, ""
    for channel, frames_after in after.items():
        for f_before, f_after in zip(before[channel], frames_after):
            if set(f_before.source_e) != set(f_after.source_e):
                same_layout, detail = False, f"{channel}: source names changed"
            arrays = list(f_after.source_e.items()) + [
                ("systematics_e", f_after.systematics_e),
            ]
            if f_after.measured_e is not None:
                arrays.append(("measured_e", f_after.measured_e))
            for name, arr in arrays:
                arr = np.asarray(arr)
                ref = (
                    f_before.source_e[name]
                    if name in f_before.source_e
                    else f_before.systematics_e
                )
                if arr.shape != np.shape(ref) or not np.issubdtype(
                    arr.dtype, np.floating
                ):
                    same_layout = False
                    detail = f"{channel} {name}: {arr.shape} {arr.dtype}"
                if not np.all(np.isfinite(arr)):
                    finite = False
    _report("same sources, shapes and float dtype", same_layout, detail, report)
    _report("all values finite", finite, "", report)

    if kind == "additive":
        untouched = all(
            np.array_equal(f_b.source_e[name], f_a.source_e[name])
            for channel in after
            for f_b, f_a in zip(before[channel], after[channel])
            for name in f_b.source_e
        )
        _report("additive: source_e untouched", untouched, "", report)
    elif kind == "multiplicative":
        consistent, detail = True, ""
        for channel in after:
            for f_b, f_a in zip(before[channel], after[channel]):
                pairs = [(f_b.source_e[n], f_a.source_e[n]) for n in f_b.source_e]
                pairs.append((f_b.systematics_e, f_a.systematics_e))
                ratios = []
                for arr_b, arr_a in pairs:
                    with np.errstate(invalid="ignore", divide="ignore"):
                        ratios.append(np.where(arr_b != 0, arr_a / arr_b, np.nan))
                stack = np.stack(ratios)
                spread = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)
                scale = np.nanmax(np.abs(stack), axis=0)
                with np.errstate(invalid="ignore"):
                    bad = spread > rtol * np.maximum(scale, 1.0)
                if np.any(bad):
                    consistent = False
                    detail = (
                        f"{channel} readout {f_b.readout_index}: components scaled "
                        f"differently in {int(bad.sum())} pixel(s)"
                    )
        _report(
            "multiplicative: one factor per pixel for every component",
            consistent,
            detail,
            report,
        )
    elif kind != "any":
        raise ValueError(f"kind must be additive, multiplicative or any; got {kind!r}")

    # same seed + begin_angle -> same output
    _, again = run_effect(effect, by_channel)
    repeatable = all(
        np.array_equal(f1.total_e, f2.total_e)
        and np.array_equal(f1.recorded_e, f2.recorded_e)
        for channel in after
        for f1, f2 in zip(after[channel], again[channel])
    )
    _report(
        "reproducible after begin_angle (same seed)",
        repeatable,
        "" if effect.reset_each_angle else "(reset_each_angle = False: state carries)",
        report,
    )

    if effect.illum_history_length != 0:
        lengths = {
            ch: sum(len(h) for key, h in effect._history.items() if key[0] == ch)
            for ch in after
        }
        expected = {
            ch: (
                len(after[ch])
                if effect.illum_history_length is None
                else min(len(after[ch]), effect.illum_history_length)
            )
            for ch in after
        }
        _report(
            "stateful: history kept per channel",
            lengths == expected or not effect.reset_each_angle,
            f"history lengths {lengths}, expected {expected}",
            report,
        )
    return report


def _total(frames_one: DetectorFrames, component: str = "total") -> np.ndarray:
    if component == "total":
        return frames_one.total_e
    if component == "recorded":
        return frames_one.recorded_e
    if component == "systematics":
        return frames_one.systematics_e
    return frames_one.source_e[component]


def _crop_to(arr: np.ndarray, crop: tuple | None) -> np.ndarray:
    if crop is None:
        return arr
    y0, y1, x0, x1 = crop
    return arr[y0:y1, x0:x1]


def trace_bbox(frames_one: DetectorFrames, pad: int = 3) -> tuple[int, int, int, int]:
    """(y0, y1, x0, x1) box around the illuminated pixels, grown by pad."""
    lit = sum(frames_one.source_e.values()) > 0
    if not np.any(lit):
        return 0, lit.shape[0], 0, lit.shape[1]
    rows = np.flatnonzero(lit.any(axis=1))
    cols = np.flatnonzero(lit.any(axis=0))
    return (
        max(rows[0] - pad, 0),
        min(rows[-1] + 1 + pad, lit.shape[0]),
        max(cols[0] - pad, 0),
        min(cols[-1] + 1 + pad, lit.shape[1]),
    )


def plot_effect_images(
    before: FramesByChannel,
    after: FramesByChannel,
    readout_index: int = 0,
    channel: str | None = None,
    component: str = "total",
    crop: tuple | str | None = "trace",
):
    """Before, after and after - before (e-/pix) for one readout of one channel.
    crop: (y0, y1, x0, x1), "trace" (box around the illuminated pixels) or None."""
    channel = channel or next(iter(after))
    f_b, f_a = before[channel][readout_index], after[channel][readout_index]
    if crop == "trace":
        crop = trace_bbox(f_b)
    img_b = _crop_to(_total(f_b, component), crop)
    img_a = _crop_to(_total(f_a, component), crop)
    diff = img_a - img_b
    extent = None
    if crop is not None:
        y0, y1, x0, x1 = crop
        extent = (x0, x1, y0, y1)

    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    vmax = np.nanmax([np.nanmax(img_b), np.nanmax(img_a)])
    for ax, img, title in (
        (axes[0], img_b, "before"),
        (axes[1], img_a, "after"),
    ):
        im = ax.imshow(img, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=vmax)
        ax.set_title(f"{title} ({component}, e$^-$/pix)")
        fig.colorbar(im, ax=ax)
    lim = np.nanmax(np.abs(diff)) or 1.0
    im = axes[2].imshow(
        diff, origin="lower", aspect="auto", extent=extent, cmap="RdBu_r",
        vmin=-lim, vmax=lim,
    )
    axes[2].set_title("after - before (e$^-$/pix)")
    fig.colorbar(im, ax=axes[2])
    for ax in axes:
        ax.set_ylabel("y [pix]")
    axes[2].set_xlabel("x [pix]")
    fig.suptitle(f"{channel}, readout {readout_index}")
    fig.tight_layout()
    return fig


def plot_pixel_time_series(
    before: FramesByChannel,
    after: FramesByChannel,
    pixels: Sequence[tuple[int, int]],
    channel: str | None = None,
    component: str = "total",
):
    """Charge in each (y, x) pixel vs time (s), before and after the effect, and
    after - before (a small effect is invisible on top of the signal)."""
    channel = channel or next(iter(after))
    times = np.array([f.time_s for f in after[channel]])
    fig, (ax, ax_diff) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for i, (y, x) in enumerate(pixels):
        color = f"C{i}"
        series_b = np.array([_total(f, component)[y, x] for f in before[channel]])
        series_a = np.array([_total(f, component)[y, x] for f in after[channel]])
        ax.plot(times, series_b, color=color, ls="--", label=f"({y}, {x}) before")
        ax.plot(times, series_a, color=color, label=f"({y}, {x}) after")
        ax_diff.plot(times, series_a - series_b, color=color, marker=".")
    ax_diff.axhline(0, color="0.6", lw=0.8)
    ax_diff.set_xlabel("time [s]")
    ax_diff.set_ylabel("after - before [e$^-$/pix]")
    ax.set_ylabel(f"{component} [e$^-$/pix]")
    ax.set_title(f"{channel}: pixel time series (y, x)")
    ax.legend(fontsize="small", ncol=2)
    fig.tight_layout()
    return fig


def plot_column_spectra(
    before: FramesByChannel,
    after: FramesByChannel,
    readout_index: int = 0,
    channel: str | None = None,
):
    """Column sums over the trace rows (a quick spectrum, not the pipeline's
    extraction): total and each component, before (dashed) and after (solid), and
    the fractional change of the total."""
    channel = channel or next(iter(after))
    f_b, f_a = before[channel][readout_index], after[channel][readout_index]
    y0, y1, x0, x1 = trace_bbox(f_b, pad=0)
    cols = np.arange(f_b.systematics_e.shape[1])

    def colsum(arr):
        return np.asarray(arr)[y0:y1].sum(axis=0)

    fig, (ax, ax_frac) = plt.subplots(
        2, 1, figsize=(10, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    names = ["total"] + list(f_b.source_e) + ["systematics"]
    for i, name in enumerate(names):
        color = "k" if name == "total" else f"C{i}"
        sb, sa = colsum(_total(f_b, name)), colsum(_total(f_a, name))
        if not (np.any(sb) or np.any(sa)):
            continue
        ax.plot(cols, sb, color=color, ls="--", lw=1)
        ax.plot(cols, sa, color=color, lw=1, label=name)
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylabel("column sum [e$^-$]")
    ax.set_title(f"{channel}, readout {readout_index}: dashed before, solid after")
    ax.legend(fontsize="small")
    total_b, total_a = colsum(f_b.total_e), colsum(f_a.total_e)
    with np.errstate(invalid="ignore", divide="ignore"):
        ax_frac.plot(cols, np.where(total_b != 0, total_a / total_b - 1, np.nan), "k")
    ax_frac.axhline(0, color="0.6", lw=0.8)
    ax_frac.set_ylabel("after/before - 1")
    ax_frac.set_xlabel("x [pix]")
    ax.set_xlim(x0, x1)
    fig.tight_layout()
    return fig
