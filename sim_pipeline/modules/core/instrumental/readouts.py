"""Write detector readouts to FITS, and extract spectra back out of them."""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, Sequence

import astropy.units as u
import numpy as np
from astropy.io import fits
from scipy.special import ndtr

from ...pipeline_registry import pipeline_stage
from .channels import FITS_CHANNEL_NAMES
from .detector import SYSTEMATICS_KEY
from .sharp_birchall import SharpBirchallExtractor, floor_variance
from .wavel_solution import WavelSolution, column_wavelengths

if TYPE_CHECKING:
    from .channels import OutputChannel
    from .detector import Detector

logger = logging.getLogger(__name__)

# header key / comment marking the per-source readout FITS
PERFECT_KEY = "PERFECT"
PERFECT_COMMENT = (
    "Each source in its own noiseless frame (expectation values): for checking only, "
    "NOT what a detector readout looks like (see the true_readout_* files)."
)
# header key marking a true readout FITS (what the detector records)
TRUE_READOUT_KEY = "TRUERDT"
# header key: were noise draws made (a stochastic effect ran)?
NOISY_KEY = "NOISY"
# true readout FITS: HDU of the expected (noiseless) total, for checking
EXPECTED_HDU_NAME = "EXPECTED"
# header key marking an effect-map FITS (true readout + each effect's 2D map)
EFFECT_MAPS_KEY = "EFFMAPS"
TRUE_READOUT_SLICE = "true_readout"


def _frames_by_dc(output_channel: OutputChannel) -> list:
    """A channel's readout_frames[i_dc][i_readout], checked to be non-empty."""
    frames_by_dc = output_channel.readout_frames
    if not frames_by_dc or not frames_by_dc[0]:
        raise RuntimeError(
            f"{output_channel.name} has no readout frames; run "
            "expose_plus_detector_effects() first"
        )
    return frames_by_dc


def _dc_rates_of_frames(frames_by_dc: list) -> np.ndarray:
    """(n_dc,) dark-current value (e-/pix/s) of each slice of readout frames."""
    return np.array([float(frames[0].dc_rate_e_pix_s) for frames in frames_by_dc])


def _dc_cards(dc_rates: np.ndarray) -> dict:
    """Header cards NDC, DC0, DC1, ... naming the dark-current axis."""
    cards = {"NDC": (len(dc_rates), "Number of dark-current values (first axis)")}
    for i, dc_rate in enumerate(dc_rates):
        cards[f"DC{i}"] = (float(dc_rate), f"Dark current of DC slice {i} [e-/pix/s]")
    return cards


def read_dc_rates_from_header(header: fits.Header) -> np.ndarray | None:
    """The DC0, DC1, ... values of a header written with _dc_cards, or None."""
    if "NDC" not in header:
        return None
    return np.array([float(header[f"DC{i}"]) for i in range(int(header["NDC"]))])


def _readout_cube_adu(output_channel: OutputChannel) -> tuple[list[str], np.ndarray]:
    """Stack a channel's per-component expectation frames into
    (n_dc, n_components, n_readouts, ny, nx) ADU. The components are each source
    and the systematics (which include the expected dark charge).
    """
    frames_by_dc = _frames_by_dc(output_channel)
    gain_e_per_adu = output_channel.detector.gain.to_value(u.electron / u.adu)
    components = list(frames_by_dc[0][0].source_e) + [SYSTEMATICS_KEY]

    def component_e(frames, comp):
        if comp == SYSTEMATICS_KEY:
            return frames.systematics_e
        return frames.source_e[comp]

    cube = np.stack(
        [
            np.stack(
                [
                    np.stack([component_e(frames, comp) for frames in frames_list])
                    for comp in components
                ]
            )
            for frames_list in frames_by_dc
        ]
    )
    return components, cube / gain_e_per_adu


def _recorded_cube_adu(
    output_channel: OutputChannel,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    A channel's recorded frames (the realization if noise was drawn, else the
    expectation) and expected totals, each (n_dc, n_readouts, ny, nx) ADU, and
    whether noise was drawn.
    """
    frames_by_dc = _frames_by_dc(output_channel)
    gain_e_per_adu = output_channel.detector.gain.to_value(u.electron / u.adu)
    recorded = np.stack(
        [np.stack([f.recorded_e for f in frames_list]) for frames_list in frames_by_dc]
    )
    expected = np.stack(
        [np.stack([f.total_e for f in frames_list]) for frames_list in frames_by_dc]
    )
    noisy = any(f.measured_e is not None for fl in frames_by_dc for f in fl)
    return recorded / gain_e_per_adu, expected / gain_e_per_adu, noisy


@pipeline_stage(depends_on=("expose_plus_detector_effects",))
def write_detector_readouts(
    output_channels: dict,
    file_name: str,
    t_frame: u.Quantity,
    header_cards: dict | None = None,
    cutout: bool = True,
) -> str:
    """
    Write one FITS file of per-component (noiseless expectation) detector readouts,
    with one image HDU per output channel.

    Each channel HDU (EXTNAME = CH1BR, CH2BR, CH3DK or CH4DK) holds a cube
    (n_dc, n_components, n_readouts, ny, nx) in ADU: one slice per [detector]
    dark-current value (header NDC, DC0, DC1, ...), and the components each source
    and the detector systematics, dark charge included (COMP0, COMP1, ...). The
    noise draws are not in these frames (see write_true_readouts).

    With ``cutout=True`` only the bounding box of the spectral trace is written,
    grown by the detector's [detector] buffer_footprint (y, x) pixels on each side
    (clipped to the detector) so some unilluminated pixels are visible; Y0/X0 give
    its lower-left pixel on the full frame (FULLNY x FULLNX), BUFFY/BUFFX the buffer.
    """
    primary = fits.PrimaryHDU()
    primary.header["TFRAME"] = (
        t_frame.to_value(u.s),
        "Integration time of one frame [s]",
    )
    primary.header[PERFECT_KEY] = (True, "Per-source noiseless frames, for checking")
    primary.header["COMMENT"] = PERFECT_COMMENT
    for key, val in (header_cards or {}).items():
        primary.header[key] = val

    hdus = [primary]
    for output_channel in output_channels.values():
        components, cube_adu = _readout_cube_adu(output_channel)
        cube_adu, cards = _cutout_and_cards(output_channel, cube_adu, cutout)
        hdu = fits.ImageHDU(data=cube_adu, name=FITS_CHANNEL_NAMES[output_channel.name])
        hdu.header["BUNIT"] = "adu"
        for key, val in cards.items():
            hdu.header[key] = val
        hdu.header[PERFECT_KEY] = (True, "Per-source noiseless frames, for checking")
        hdu.header["COMMENT"] = PERFECT_COMMENT
        for key, val in _dc_cards(
            _dc_rates_of_frames(_frames_by_dc(output_channel))
        ).items():
            hdu.header[key] = val
        hdu.header["NCOMP"] = (len(components), "Number of signal components (axis 4)")
        hdu.header["NREAD"] = (cube_adu.shape[2], "Number of readouts (axis 3)")
        for i, comp in enumerate(components):
            hdu.header[f"COMP{i}"] = comp
        hdus.append(hdu)

    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(file_name, overwrite=True)
    logger.info(
        "Wrote per-source (perfect, noiseless; for checking only) detector readouts "
        "to %s",
        file_name,
    )
    return file_name


def _cutout_and_cards(
    output_channel: OutputChannel, cube_adu: np.ndarray, cutout: bool
) -> tuple[np.ndarray, dict]:
    """Cut a channel's (..., ny, nx) readout cube to the trace's bounding box (plus
    the [detector] buffer_footprint) if cutout, and return the cube and its geometry
    header cards (Y0, X0, FULLNY, FULLNX, BUFFY, BUFFX, GAIN)."""
    n_y_full, n_x_full = cube_adu.shape[-2:]
    y0, x0 = 0, 0
    buffer_y, buffer_x = 0, 0
    if cutout:
        det = output_channel.detector
        buffer_y, buffer_x = det.footprint_buffer_yx
        y0, y1, x0, x1 = det.footprint_bbox(buffer_yx=(buffer_y, buffer_x))
        cube_adu = cube_adu[..., y0:y1, x0:x1]
    cards = {
        "Y0": (y0, "Cutout lower row on the full frame (0-based)"),
        "X0": (x0, "Cutout lower column on the full frame (0-based)"),
        "FULLNY": (n_y_full, "Full-frame rows"),
        "FULLNX": (n_x_full, "Full-frame columns"),
        "BUFFY": (buffer_y, "Cutout rows of buffer around the trace"),
        "BUFFX": (buffer_x, "Cutout columns of buffer around the trace"),
        "GAIN": (
            output_channel.detector.gain.to_value(u.electron / u.adu),
            "Detector gain [e-/ADU]",
        ),
    }
    return cube_adu, cards


def _effect_maps_cube(
    output_channel: OutputChannel,
) -> tuple[list[str], list[str], np.ndarray]:
    """
    A channel's effect maps as (n_effects, n_dc, n_readouts, ny, nx): each effect's
    2D map (frames.effect_maps), in the order applied, multiplicative factors as is
    (dimensionless) and additive changes in ADU. Returns (names, kinds, cube).
    """
    frames_by_dc = _frames_by_dc(output_channel)
    gain_e_per_adu = output_channel.detector.gain.to_value(u.electron / u.adu)
    first = frames_by_dc[0][0]
    names = list(first.effect_maps)
    kinds = [first.effect_kinds.get(name, "additive") for name in names]
    if not names:
        shape = (0, len(frames_by_dc), len(frames_by_dc[0])) + np.shape(first.systematics_e)
        return names, kinds, np.zeros(shape)
    cube = np.stack(
        [
            np.stack(
                [
                    np.stack([f.effect_maps[name] for f in frames_list])
                    for frames_list in frames_by_dc
                ]
            )
            * (1.0 if kind == "multiplicative" else 1.0 / gain_e_per_adu)
            for name, kind in zip(names, kinds)
        ]
    )
    return names, kinds, cube


_EFFECT_MAPS_COMMENTS = (
    "One image extension per slice, named after it: TRUE_READOUT (the recorded "
    "frames), then each detector effect in the order applied (signal chain).",
    "Multiplicative: factor map. Additive: change made to the recorded frame "
    "(ADU), e.g. charge added or noise drawn.",
    "Each extension is (n_dc, n_readouts, ny, nx): numpy axis 0 = DC slice "
    "(NDC, DC0..), axis 1 = readout.",
)


def effect_map_extname(name: str, fits_channel: str | None = None) -> str:
    """EXTNAME of one effect-map slice: the effect name in upper case (e.g.
    SHOT_NOISE, TRUE_READOUT), prefixed with the channel (CH3DK_SHOT_NOISE) in the
    full-frame example file, which holds every channel."""
    extname = name.upper()
    return f"{fits_channel}_{extname}" if fits_channel else extname


def _effect_maps_hdus(
    output_channel: OutputChannel,
    t_frame: u.Quantity,
    recorded_adu: np.ndarray,
    cutout: bool = True,
    prefix_channel: bool = False,
) -> tuple[list[fits.ImageHDU], list[str], list[str]]:
    """
    One channel's true readout and detector-effect maps as image HDUs, one per
    slice: TRUE_READOUT (ADU) first, then each detector effect's 2D map in the order
    applied (EXTNAME = the effect name in upper case; prefixed with the FITS channel
    name, e.g. CH3DK_SHOT_NOISE, if prefix_channel). Each is (n_dc, n_readouts,
    ny, nx), cut out around the trace if cutout. Header of each: EFFECT (the effect
    name as registered, or true_readout), KIND, BUNIT, EFFORDER (0 for the true
    readout, then 1, 2, ... in the order applied), EFFMAPS, CHANNEL, TFRAME, NREAD,
    NDC/DC0.. and the geometry cards. Returns (hdus, effect names, effect kinds).
    """
    names, kinds, maps = _effect_maps_cube(output_channel)
    fits_channel = FITS_CHANNEL_NAMES[output_channel.name]
    dc_cards = _dc_cards(_dc_rates_of_frames(_frames_by_dc(output_channel)))
    slices = [(TRUE_READOUT_SLICE, TRUE_READOUT_SLICE, np.asarray(recorded_adu))]
    slices += [(name, kind, maps[i]) for i, (name, kind) in enumerate(zip(names, kinds))]

    hdus = []
    for order, (name, kind, data) in enumerate(slices):
        data, cards = _cutout_and_cards(output_channel, data, cutout)
        hdu = fits.ImageHDU(
            data=data,
            name=effect_map_extname(name, fits_channel if prefix_channel else None),
        )
        header = hdu.header
        header["EFFECT"] = (name, "Effect name")
        header["KIND"] = (kind, "true_readout/additive/multiplicative")
        header["BUNIT"] = (
            "dimensionless" if kind == "multiplicative" else "adu",
            "Unit of the data",
        )
        header["EFFORDER"] = (order, "0: true readout; 1, 2, ...: order applied")
        header[EFFECT_MAPS_KEY] = (True, "True readout or a detector effect's 2D map")
        header["CHANNEL"] = (fits_channel, "Output channel")
        header["TFRAME"] = (t_frame.to_value(u.s), "Integration time of one frame [s]")
        header["NREAD"] = (data.shape[1], "Number of readouts (numpy axis 1)")
        for key, val in dc_cards.items():
            header[key] = val
        for key, val in cards.items():
            header[key] = val
        hdus.append(hdu)
    return hdus, names, kinds


def _effect_maps_primary(
    t_frame: u.Quantity, header_cards: dict | None, contents: list[str]
) -> fits.PrimaryHDU:
    """Empty PRIMARY of an effect-map file: EFFMAPS, TFRAME, header_cards and a
    list of the extensions (EXT1, EXT2, ... = their EXTNAMEs, in file order)."""
    primary = fits.PrimaryHDU()
    header = primary.header
    header[EFFECT_MAPS_KEY] = (True, "True readout + each detector effect's 2D map")
    header["TFRAME"] = (t_frame.to_value(u.s), "Integration time of one frame [s]")
    for key, val in (header_cards or {}).items():
        header[key] = val
    header["NEXTEND"] = (len(contents), "Number of image extensions")
    for i, extname in enumerate(contents, start=1):
        header[f"EXT{i}"] = (extname, f"Extension {i}")
    for comment in _EFFECT_MAPS_COMMENTS:
        header["COMMENT"] = comment
    return primary


def write_effect_maps(
    output_channel: OutputChannel,
    file_name: str,
    t_frame: u.Quantity,
    recorded_adu: np.ndarray,
    header_cards: dict | None = None,
    cutout: bool = True,
) -> str:
    """
    Write one channel's effect-map FITS: an empty PRIMARY (EFFMAPS, TFRAME, the
    header_cards and EXT1, EXT2, ... listing the extensions), then one image
    extension per slice, named after it (open one in DS9 as file.fits[SHOT_NOISE]):

        TRUE_READOUT    the recorded frames (ADU), the same as the true-readout FITS
        <EFFECT NAME>   what that detector effect did, one extension per effect in
                        the order applied:
                          multiplicative  its factor map (dimensionless)
                          additive        the change it made to the recorded frame,
                                          ADU: the charge or offset it added, or the
                                          noise it drew (shot_noise: the Poisson
                                          realization minus the expected charge)

    Each extension is (n_dc, n_readouts, ny, nx), with EFFECT (the effect's name),
    KIND, BUNIT, EFFORDER, NDC, DC0.., the cutout geometry, CHANNEL, TFRAME and
    NREAD in its header. Read it back with read_effect_maps.

    recorded_adu: (n_dc, n_readouts, ny, nx) the channel's recorded frames (full
    frame; cut out here like the true readout).
    """
    hdus, names, kinds = _effect_maps_hdus(
        output_channel, t_frame, recorded_adu, cutout=cutout
    )
    primary = _effect_maps_primary(t_frame, header_cards, [h.name for h in hdus])
    fits_channel = FITS_CHANNEL_NAMES[output_channel.name]
    primary.header["CHANNEL"] = (fits_channel, "Output channel")
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary] + hdus).writeto(file_name, overwrite=True)
    logger.info(
        "Wrote effect maps (%s: true readout + %s) to %s",
        fits_channel,
        ", ".join(f"{n} ({k})" for n, k in zip(names, kinds)) or "no effects",
        file_name,
    )
    return file_name


@pipeline_stage(depends_on=("expose_plus_detector_effects",))
def write_effect_maps_full_example(
    output_channels: dict,
    file_name: str,
    t_frame: u.Quantity,
    header_cards: dict | None = None,
) -> str:
    """
    Write one full-frame FITS file of every channel's true readout and detector-effect
    maps: an empty PRIMARY (TFRAME, EFFMAPS, header_cards, e.g. ANGLE, QE, and EXT1,
    EXT2, ... listing the extensions), then, for each output channel in turn, one
    image extension per slice, named <CHANNEL>_<SLICE> (e.g. CH3DK_TRUE_READOUT,
    CH3DK_SHOT_NOISE): the same slices as the per-channel true_readout_effects_angle_*
    cutouts (see write_effect_maps), on the full detector.
    """
    hdus = []
    described = []
    for output_channel in output_channels.values():
        recorded_adu, _, _ = _recorded_cube_adu(output_channel)
        channel_hdus, names, kinds = _effect_maps_hdus(
            output_channel, t_frame, recorded_adu, cutout=False, prefix_channel=True
        )
        hdus.extend(channel_hdus)
        described.append(
            f"{FITS_CHANNEL_NAMES[output_channel.name]}: "
            + (", ".join(f"{n} ({k})" for n, k in zip(names, kinds)) or "no effects")
        )
    primary = _effect_maps_primary(t_frame, header_cards, [h.name for h in hdus])
    primary.header["COMMENT"] = (
        "Full frame. Extensions named <CHANNEL>_<SLICE>, e.g. CH3DK_SHOT_NOISE."
    )

    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList([primary] + hdus).writeto(file_name, overwrite=True)
    logger.info(
        "Wrote full-frame effect maps (true readout + %s) to %s",
        "; ".join(described),
        file_name,
    )
    return file_name


def read_effect_maps(
    file_name: str, fits_channel: str | None = None
) -> tuple[tuple[int, int], list[tuple[str, str, str, np.ndarray]]]:
    """
    Read an effect-map FITS written by write_effect_maps (or, with fits_channel,
    e.g. "CH3DK", one channel of write_effect_maps_full_example). Also reads the
    older layout (one PRIMARY cube, (n_slices, n_dc, n_readouts, ny, nx), with
    NSLICE and SLICEi/KINDi/BUNITi cards).

    Returns ((Y0, X0) of the cutout on the full frame, [(name, kind, unit, data)])
    in file order: the true readout first (name true_readout), then each effect in
    the order applied; data is (n_dc, n_readouts, ny, nx) (a missing DC axis is
    added).
    """

    def with_dc_axis(data):
        data = np.asarray(data, dtype=float)
        return data[np.newaxis] if data.ndim == 3 else data

    with fits.open(file_name) as hdul:
        primary = hdul[0].header
        if "NSLICE" in primary:  # older layout: one cube, slices on the first axis
            cube = np.asarray(hdul[0].data, dtype=float)
            slices = [
                (primary[f"SLICE{i}"], primary[f"KIND{i}"],
                 primary.get(f"BUNIT{i}", ""), with_dc_axis(cube[i]))
                for i in range(int(primary["NSLICE"]))
            ]
            return (int(primary.get("Y0", 0)), int(primary.get("X0", 0))), slices

        slices, origin = [], (0, 0)
        for hdu in hdul[1:]:
            header = hdu.header
            if not header.get(EFFECT_MAPS_KEY) or "EFFECT" not in header:
                continue
            if fits_channel is not None and header.get("CHANNEL") != fits_channel:
                continue
            if not slices:
                origin = (int(header.get("Y0", 0)), int(header.get("X0", 0)))
            slices.append(
                (header["EFFECT"], header["KIND"], header.get("BUNIT", ""),
                 with_dc_axis(hdu.data))
            )
    if not slices:
        raise ValueError(
            f"No effect maps in {file_name}"
            + (f" for channel {fits_channel}" if fits_channel else "")
        )
    return origin, slices


def write_true_readouts(
    output_channels: dict,
    file_name_for_channel: Callable[[str], str],
    t_frame: u.Quantity,
    header_cards: dict | None = None,
    cutout: bool = True,
    effects_file_name_for_channel: Callable[[str], str] | None = None,
) -> Dict[str, str]:
    """
    Write the true readout of each channel, one FITS file per channel: the frame the
    detector records in each readout, i.e. every source, the systematics and the
    dark charge, with the noise draws of the enabled detector effects (shot noise,
    read noise, ...), one slice per [detector] dark-current value.

    Args:
        output_channels: {name: OutputChannel} with readout frames
        file_name_for_channel: FITS channel name (e.g. "CH3DK") -> output path
        t_frame: integration time of one frame
        header_cards: extra PRIMARY header cards (e.g. ANGLE, QE)
        cutout: write only the trace's bounding box (+ buffer), as for the per-source
            readouts (same Y0/X0 geometry)

    Each file holds:
        PRIMARY   (n_dc, n_readouts, ny, nx) ADU, the recorded frames; header
                  TRUERDT = True, NOISY (were noise draws made), NDC, DC0.., the
                  cutout geometry (Y0, X0, ...), CHANNEL, TFRAME, NREAD and the
                  header_cards
        EXPECTED  the same, noiseless (the expected total; for checking)

    With effects_file_name_for_channel (FITS channel name -> path), also writes
    each channel's effect maps alongside (write_effect_maps: one named extension
    each for the true readout and every effect's 2D map).

    Returns {channel name: path written} (of the true readouts).
    """
    written = {}
    for output_channel in output_channels.values():
        recorded_adu, expected_adu, noisy = _recorded_cube_adu(output_channel)
        if effects_file_name_for_channel is not None:
            write_effect_maps(
                output_channel,
                effects_file_name_for_channel(FITS_CHANNEL_NAMES[output_channel.name]),
                t_frame,
                recorded_adu,
                header_cards=header_cards,
                cutout=cutout,
            )
        recorded_adu, cards = _cutout_and_cards(output_channel, recorded_adu, cutout)
        expected_adu, _ = _cutout_and_cards(output_channel, expected_adu, cutout)
        fits_channel = FITS_CHANNEL_NAMES[output_channel.name]
        hdu = fits.PrimaryHDU(data=recorded_adu)
        header = hdu.header
        header["BUNIT"] = "adu"
        header[TRUE_READOUT_KEY] = (True, "Recorded frames (true readout)")
        header[NOISY_KEY] = (bool(noisy), "Noise draws made (stochastic effects ran)")
        header["CHANNEL"] = (fits_channel, "Output channel")
        header["TFRAME"] = (t_frame.to_value(u.s), "Integration time of one frame [s]")
        header["NREAD"] = (recorded_adu.shape[1], "Number of readouts (axis 3)")
        for key, val in _dc_cards(
            _dc_rates_of_frames(_frames_by_dc(output_channel))
        ).items():
            header[key] = val
        for key, val in cards.items():
            header[key] = val
        for key, val in (header_cards or {}).items():
            header[key] = val
        header["COMMENT"] = (
            "True readout: every source, the detector systematics and the dark charge, "
            "as the detector records them in each readout."
        )
        header["COMMENT"] = (
            "Noise draws (shot noise, read noise, ...) of the enabled detector effects "
            "included." if noisy else "No noise drawn (noise effects off): expectation."
        )
        header["COMMENT"] = "HDU EXPECTED: the same, noiseless (for checking)."
        expected_hdu = fits.ImageHDU(data=expected_adu, name=EXPECTED_HDU_NAME)
        expected_hdu.header["BUNIT"] = "adu"
        expected_hdu.header["COMMENT"] = "Expected (noiseless) total of each readout"
        file_name = file_name_for_channel(fits_channel)
        Path(file_name).parent.mkdir(parents=True, exist_ok=True)
        fits.HDUList([hdu, expected_hdu]).writeto(file_name, overwrite=True)
        logger.info(
            "Wrote true readout (%s; %s) to %s",
            fits_channel,
            "with noise" if noisy else "noiseless",
            file_name,
        )
        written[output_channel.name] = file_name
    return written


EXTRACTION_METHODS = ("sharp_birchall", "box_sum")


def _weight_variance_adu2(
    recorded_adu: np.ndarray, gain_e_per_adu: float, read_noise_e: float
) -> np.ndarray:
    """
    Per-pixel variance (ADU^2) the extraction weights with, estimated from the
    recorded frame itself (as a pipeline on real data would): Poisson variance of
    the recorded charge (negative values count as zero) plus the detector's read
    noise. A frame with no variance at all (e.g. noiseless and empty) gets uniform
    weights. Bad (NaN) pixels stay NaN, so the extraction masks them out.
    """
    variance = (
        np.clip(recorded_adu, 0.0, None) / gain_e_per_adu
        + (read_noise_e / gain_e_per_adu) ** 2
    )
    if not np.any(np.isfinite(variance) & (variance > 0)):
        return np.where(np.isfinite(variance), 1.0, np.nan)
    return variance


def _model_variance_adu2(
    expected_adu: np.ndarray,
    gain_e_per_adu: float,
    read_noise_e: float,
    shot_noise: bool = True,
) -> np.ndarray:
    """
    Analytic per-pixel variance (ADU^2) of one readout, from the expected
    (noiseless) frame and the noise that was actually drawn: Poisson variance of the
    expected charge (if shot_noise) plus read noise. Used only for the analytic
    error, a check on the noise of the measured spectra.
    """
    shot = (
        np.clip(expected_adu, 0.0, None) / gain_e_per_adu
        if shot_noise
        else np.zeros_like(expected_adu, dtype=float)
    )
    return shot + (read_noise_e / gain_e_per_adu) ** 2


def gaussian_trace_profile(
    n_y: int,
    y0: int,
    center_y: float,
    sigma_y: float,
    on_trace: np.ndarray,
) -> np.ndarray:
    """
    Extended Gaussian profile of the spectral trace on a readout cutout: Gaussian
    across the trace (y), the same at every column along it (x, the dispersion
    direction).

    Each pixel gets the Gaussian integrated over its extent (continuous y: pixel row
    k spans [k, k + 1)), i.e. Phi((k + 1 - center_y) / sigma_y) - Phi((k - center_y) /
    sigma_y), normalized to sum to 1 down each on-trace column, so the extracted flux
    is the column's total.

    Args:
        n_y: cutout rows
        y0: full-detector row of the cutout's first row (FITS header Y0)
        center_y, sigma_y: Gaussian centre (full-detector continuous y) and sigma
            (pix), from [extraction] profile_center_y_pix / profile_sigma_y_pix
        on_trace: (n_x,) bool, columns on the trace (from the wavelength solution);
            other columns get a zero profile

    Returns: (n_y, n_x) profile.
    """
    if sigma_y <= 0:
        raise ValueError(f"profile sigma must be > 0; got {sigma_y}")
    rows = y0 + np.arange(n_y)
    weights = ndtr((rows + 1 - center_y) / sigma_y) - ndtr((rows - center_y) / sigma_y)
    captured = weights.sum()
    if captured <= 0:
        raise ValueError(
            f"Extraction profile centre y = {center_y} (sigma {sigma_y}) lies outside "
            f"the readout cutout rows {y0}..{y0 + n_y - 1}; check [extraction] "
            "profile_center_y_pix"
        )
    if captured < 0.999:
        logger.warning(
            "The cutout rows %d..%d hold only %.4f of the extraction profile "
            "(centre %s, sigma %s); the profile is renormalized to the cutout",
            y0,
            y0 + n_y - 1,
            captured,
            center_y,
            sigma_y,
        )
    weights = weights / captured
    return np.where(np.asarray(on_trace, dtype=bool)[np.newaxis, :], weights[:, None], 0.0)


def write_extraction_profile_fits(
    profile_info: dict,
    file_name: str,
    x_col_pix: np.ndarray | None = None,
    npix_eff: np.ndarray | None = None,
) -> str:
    """
    FYI: write the extraction profile of one readout cutout to FITS.

    HDUs:
        PRIMARY   (n_y, n_x) profile on the cutout (sums to 1 down each on-trace
                  column; 0 off the trace); header Y0, X0 (cutout lower-left pixel on
                  the full frame), CENTERY, SIGMAY (Gaussian centre / sigma, pix),
                  METHOD
        CROSSSEC  table: ROW (full-frame row), WEIGHT (profile across the trace, the
                  same in every on-trace column)
        COLUMNS   table (if given): X_COL_PIX (extracted column centres), NPIX_EFF
    """
    profile = np.asarray(profile_info["profile"], dtype=float)
    y0, x0 = int(profile_info["y0"]), int(profile_info["x0"])
    primary = fits.PrimaryHDU(data=profile)
    header = primary.header
    header["Y0"] = (y0, "Cutout lower row on the full frame (0-based)")
    header["X0"] = (x0, "Cutout lower column on the full frame (0-based)")
    header["CENTERY"] = (profile_info["center_y"], "[pix] Gaussian centre, full-frame y")
    header["SIGMAY"] = (profile_info["sigma_y"], "[pix] Gaussian sigma across trace")
    header["METHOD"] = (str(profile_info.get("method", "")), "Extraction method")
    header["COMMENT"] = (
        "Extended Gaussian: pixel-integrated in y, constant along x; normalized to 1 "
        "down each on-trace column. Continuous y: row k spans [k, k+1)."
    )

    on_trace = profile.sum(axis=0) > 0
    cross_section = (
        profile[:, np.flatnonzero(on_trace)[0]] if on_trace.any() else profile[:, 0]
    )
    hdus = [
        primary,
        fits.BinTableHDU.from_columns(
            [
                fits.Column(name="ROW", format="J", array=y0 + np.arange(profile.shape[0])),
                fits.Column(name="WEIGHT", format="D", array=cross_section),
            ],
            name="CROSSSEC",
        ),
    ]
    if x_col_pix is not None and npix_eff is not None:
        hdus.append(
            fits.BinTableHDU.from_columns(
                [
                    fits.Column(
                        name="X_COL_PIX", format="D", unit="pix", array=x_col_pix
                    ),
                    fits.Column(name="NPIX_EFF", format="D", unit="pix", array=npix_eff),
                ],
                name="COLUMNS",
            )
        )
    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(file_name, overwrite=True)
    logger.info("Wrote extraction profile (FITS) to %s", file_name)
    return file_name


def _box_rows(
    n_y: int, y0: int, center_y: float, box_half_height: float
) -> np.ndarray:
    """(n_y,) bool: the cutout rows whose centres lie within box_half_height of the
    profile centre (the box-sum aperture)."""
    row_centres = y0 + np.arange(n_y) + 0.5
    in_box = np.abs(row_centres - center_y) <= box_half_height
    if not in_box.any():
        raise ValueError(
            f"Box-sum aperture (centre y = {center_y}, half-height {box_half_height}) "
            f"contains none of the cutout rows {y0}..{y0 + n_y - 1}"
        )
    return in_box


def _linear_weights(extractor: SharpBirchallExtractor) -> np.ndarray:
    """
    (ny, nx) weights w of a single-trace Sharp & Birchall extraction, flux_k =
    sum_j w_jk D_jk: w = (P / V) / sum_j (P^2 / V), with P the profile and V the
    (floored) weight variance. Masked (bad) pixels get weight 0; columns with no
    good pixel on the profile are all NaN.
    """
    phi = extractor.phi[0]
    c = extractor.c_matrix[0, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        weights = phi * extractor.S_inv_squared / c[np.newaxis, :]
    weights = np.where(np.isfinite(weights), weights, 0.0)
    weights[:, extractor.masked_out[0]] = np.nan
    return weights


def _nansum_or_nan(values: np.ndarray, axis: int) -> np.ndarray:
    """Sum ignoring NaNs; NaN where every value along the axis is NaN."""
    total = np.nansum(values, axis=axis)
    return np.where(np.all(np.isnan(values), axis=axis), np.nan, total)


def _extract_one_dc(
    det: Detector,
    components_adu: np.ndarray,
    recorded_adu: np.ndarray,
    expected_adu: np.ndarray,
    profile: np.ndarray,
    on_trace: np.ndarray,
    y0: int,
    settings: dict,
) -> dict:
    """
    Extract one dark-current slice of one channel's readouts, per on-trace column.

    Args:
        components_adu: (n_comp, n_read, ny, nx) per-component expectation frames
        recorded_adu: (n_read, ny, nx) the recorded frames (what is measured)
        expected_adu: (n_read, ny, nx) their noiseless expectation
        profile: (ny, nx) extraction profile; on_trace: (nx,) bool

    The weights come from the recorded frame (_weight_variance_adu2); the same
    weights extract the per-component frames, so those spectra sum to the extraction
    of the expected total. Errors:
        error_adu           what the extraction reports from the recorded frame
                            (Sharp & Birchall: sqrt(diag C^-1); box sum: the weight
                            variance summed over the box)
        error_analytic_adu  the noise actually drawn, propagated analytically
                            through the same weights from the expected frame
                            (_model_variance_adu2; settings["noise_model"])

    Returns {"flux_components": (n_comp, n_read, n_cols), "flux_recorded",
    "flux_expected", "error_adu", "error_analytic_adu": (n_read, n_cols), "vark_adu2":
    (n_read, n_cols) or None (box sum)}.
    """
    gain = det.gain.to_value(u.electron / u.adu)
    noise = settings["noise_model"]
    weight_read_noise_e = settings["weight_read_noise_e"]
    n_comp, n_read = components_adu.shape[:2]
    n_cols = int(np.count_nonzero(on_trace))
    flux_comp = np.zeros((n_comp, n_read, n_cols))
    flux_rec = np.zeros((n_read, n_cols))
    flux_exp = np.zeros((n_read, n_cols))
    error = np.zeros((n_read, n_cols))
    error_analytic = np.zeros((n_read, n_cols))
    vark = None if settings["method"] == "box_sum" else np.zeros((n_read, n_cols))
    in_box = (
        _box_rows(profile.shape[0], y0, settings["profile_center_y"],
                  settings["box_half_height"])
        if settings["method"] == "box_sum"
        else None
    )
    for r in range(n_read):
        weight_var = _weight_variance_adu2(recorded_adu[r], gain, weight_read_noise_e)
        model_var = _model_variance_adu2(
            expected_adu[r], gain, noise["read_noise_e"], noise["shot_noise"]
        )
        if settings["method"] == "box_sum":
            frames = np.concatenate(
                [components_adu[:, r], recorded_adu[r][None], expected_adu[r][None]]
            )
            # bad (NaN) pixels are left out of the sums, not filled; a column with
            # no good pixel in the box is NaN. (A box sum does not correct for the
            # missing pixels: such columns are biased low.)
            sums = _nansum_or_nan(frames[:, in_box, :], axis=-2)[:, on_trace]
            flux_comp[:, r] = sums[:n_comp]
            flux_rec[r], flux_exp[r] = sums[n_comp], sums[n_comp + 1]
            good = np.isfinite(recorded_adu[r][in_box])
            error[r] = np.sqrt(
                _nansum_or_nan(np.where(good, weight_var[in_box], np.nan), axis=0)
            )[on_trace]
            error_analytic[r] = np.sqrt(
                _nansum_or_nan(np.where(good, model_var[in_box], np.nan), axis=0)
            )[on_trace]
            continue
        extractor = SharpBirchallExtractor(
            profile[np.newaxis],
            floor_variance(weight_var),
            weight_read_noise_e / gain,
            min_good_profile_fraction=settings["min_good_profile_fraction"],
        )
        frames = np.concatenate(
            [components_adu[:, r], recorded_adu[r][None], expected_adu[r][None]]
        )
        col_flux, col_var, col_vark = extractor.extract(frames)
        # single trace: spectrum index 0; keep the on-trace columns
        flux_comp[:, r] = col_flux[:n_comp, 0][:, on_trace]
        flux_rec[r] = col_flux[n_comp, 0, on_trace]
        flux_exp[r] = col_flux[n_comp + 1, 0, on_trace]
        error[r] = np.sqrt(col_var[0, on_trace])
        vark[r] = col_vark[0, on_trace]
        weights = _linear_weights(extractor)
        # masked pixels (weight 0) are left out; fully masked columns stay NaN
        contrib = np.where(weights == 0, 0.0, weights**2 * model_var)
        error_analytic[r] = np.sqrt(np.sum(contrib, axis=0)[on_trace])
    return {
        "flux_components": flux_comp,
        "flux_recorded": flux_rec,
        "flux_expected": flux_exp,
        "error_adu": error,
        "error_analytic_adu": error_analytic,
        "vark_adu2": vark,
    }


def _check_noise_against_analytic(
    channel_name: str,
    flux_recorded: np.ndarray,
    flux_expected: np.ndarray,
    error_analytic: np.ndarray,
    noisy: bool,
) -> None:
    """Log how the measured spectrum's scatter about its expectation compares with
    the analytic error (rms of the normalized residuals: ~1 if they agree), or warn
    if a noiseless readout's spectrum differs from its expectation."""
    residual = flux_recorded - flux_expected
    if not np.any(np.isfinite(residual)):
        return
    if not noisy:
        scale = max(float(np.nanmax(np.abs(flux_expected))), 1e-30)
        if np.nanmax(np.abs(residual)) > 1e-9 * scale:
            logger.warning(
                "%s: spectrum extracted from the (noiseless) true readout differs from "
                "the sum of the per-source spectra by up to %.3g ADU",
                channel_name,
                float(np.nanmax(np.abs(residual))),
            )
        return
    good = np.isfinite(residual) & (error_analytic > 0)
    if not np.any(good):
        return
    rms = float(np.sqrt(np.mean((residual[good] / error_analytic[good]) ** 2)))
    logger.info(
        "%s: measured spectrum vs its noiseless expectation: rms of (measured - "
        "expected) / analytic error = %.3f over %d samples (~1 if the noise "
        "draws match the analytic noise model)",
        channel_name,
        rms,
        int(good.sum()),
    )


@pipeline_stage(depends_on=("write_detector_readouts",))
def extract_spectra_from_readouts(
    output_channels: dict,
    file_name: str,
    *,
    wavel_solution: WavelSolution,
    profile_center_y: float,
    profile_sigma_y: float,
    box_half_height: float = 1.0,
    method: str = "sharp_birchall",
    min_good_profile_fraction: float = 0.0,
    t_frame: u.Quantity | None = None,
    dc_rates: Sequence[float] | np.ndarray | None = None,
    true_readout_files: Dict[str, str] | None = None,
    noise_model: dict | None = None,
) -> Dict[str, Dict[str, u.Quantity]]:
    """
    Read the per-source readout FITS file (cutout or full frame; each source in its
    own noiseless frame, one slice per dark-current value) back in and extract each
    readout of each channel into counts vs. detector column (ADU per frame), per
    dark-current value, per source. If true_readout_files ({channel name: path} of
    write_true_readouts) are given, also extract each channel's true readout (the
    recorded, noisy frames): one spectrum per channel.

    The extraction uses only the readouts, the wavelength solution and the profile
    parameters: the columns on the trace are those the wavelength solution gives a
    wavelength (WAVEL_COL, interpolated to the cutout columns), and the trace's
    cross-dispersion profile is an extended Gaussian (gaussian_trace_profile). It does
    not know where the wavelength bins are (no footprint, no bin edges); the spectra
    are sampled once per detector column.

    method:
        "sharp_birchall"  Sharp & Birchall (2010) optimal extraction of each column
                          with the Gaussian profile (see ``sharp_birchall.py``),
                          weighted with a variance image estimated from the recorded
                          frame; 1-sigma errors (diag C^-1) and the Eqn 19 vark.
        "box_sum"         sum of the rows within box_half_height of the profile
                          centre, per column.

    Bad (NaN) pixels are left out, never filled. min_good_profile_fraction (Sharp &
    Birchall only): a column whose good pixels carry less than this fraction of its
    profile is NaN instead of being fit from the profile's wings.

    noise_model: {"shot_noise": bool, "read_noise_e": float}, the noise actually
        drawn (for the analytic error); default shot noise and the detector's
        [detector] read noise. t_frame and dc_rates are not needed (the dark charge
        and the dark-current axis are in the frames); dc_rates, if given, is checked
        against the files' DC values.

    Stores on each channel:
        subsidiary_spectra_adu[component] Quantity (n_dc, n_readouts, n_cols), ADU:
                                          each component extracted from its own
                                          noiseless frame (diagnostic), with the
                                          weights of the recorded frame
        extracted_error_adu               Quantity (n_dc, n_readouts, n_cols), ADU: the
                                          1-sigma the extraction reports
        extracted_error_analytic_adu      Quantity, same shape: the analytic 1-sigma
                                          of the noise drawn (check)
        extracted_vark_adu2               Quantity (n_dc, n_readouts, n_cols), ADU^2,
                                          or None (box sum)
        extracted_x_col_pix               (n_cols,) detector x of each column's centre
        extracted_npix_eff                (n_cols,) effective pixels per column: the
                                          extracted value of a uniform 1 ADU/pix frame
                                          with equal-variance weights (1 / sum(P^2)
                                          for Sharp & Birchall; rows summed for
                                          box_sum)
        extraction_profile                {"profile": (n_y, n_x), "y0", "x0",
                                          "center_y", "sigma_y", "method"} (the
                                          profile on this channel's cutout)
        sim_truth_adu[component]          Quantity (n_dc, n_readouts, n_cols), ADU:
                                          each component's per-column sum straight
                                          down its noiseless frame (simulator truth,
                                          no extraction)
        extracted_readout_adu             Quantity (n_dc, n_readouts, n_cols), ADU: the
                                          spectrum extracted from the channel's true
                                          readout (true_readout_files), or None if not
                                          given

    Returns the subsidiary spectra: {channel name: {component name: Quantity (n_dc,
    n_readouts, n_cols)}}
    """
    if method not in EXTRACTION_METHODS:
        raise ValueError(
            f"Unknown extraction method {method!r}; choose from {EXTRACTION_METHODS}"
        )

    extracted = {}
    with fits.open(file_name) as hdul:
        for output_channel in output_channels.values():
            det = output_channel.detector
            hdu = hdul[FITS_CHANNEL_NAMES[output_channel.name]]
            components = [hdu.header[f"COMP{i}"] for i in range(hdu.header["NCOMP"])]
            data_adu = np.asarray(hdu.data, dtype=float)  # (n_dc, n_comp, n_read, ny, nx)
            if data_adu.ndim == 4:  # one dark-current value, no DC axis
                data_adu = data_adu[np.newaxis]
            y0, x0 = int(hdu.header["Y0"]), int(hdu.header["X0"])
            file_dc = read_dc_rates_from_header(hdu.header)
            if (
                dc_rates is not None
                and file_dc is not None
                and not np.allclose(np.atleast_1d(dc_rates), file_dc)
            ):
                raise ValueError(
                    f"{file_name} {hdu.name}: dark-current values {file_dc} differ "
                    f"from the requested {np.atleast_1d(dc_rates)}"
                )
            settings = _extraction_settings(
                det,
                wavel_solution=wavel_solution,
                profile_center_y=profile_center_y,
                profile_sigma_y=profile_sigma_y,
                box_half_height=box_half_height,
                method=method,
                noise_model=noise_model,
                min_good_profile_fraction=min_good_profile_fraction,
            )

            # the recorded frames (true readout), else the expected total
            output_channel.extracted_readout_adu = None
            expected_adu = data_adu.sum(axis=1)  # (n_dc, n_read, ny, nx)
            recorded_adu = expected_adu
            noisy = False
            true_file = (true_readout_files or {}).get(output_channel.name)
            if true_file is not None:
                with fits.open(true_file) as true_hdul:
                    true_header = true_hdul[0].header
                    recorded_adu = np.asarray(true_hdul[0].data, dtype=float)
                    if EXPECTED_HDU_NAME in true_hdul:
                        expected_adu = np.asarray(
                            true_hdul[EXPECTED_HDU_NAME].data, dtype=float
                        )
                    noisy = bool(true_header.get(NOISY_KEY, False))
                if recorded_adu.ndim == 3:
                    recorded_adu = recorded_adu[np.newaxis]
                if expected_adu.ndim == 3:
                    expected_adu = expected_adu[np.newaxis]
                if (int(true_header["Y0"]), int(true_header["X0"])) != (y0, x0):
                    raise ValueError(
                        f"{true_file} has a different cutout (Y0, X0) than {file_name}"
                    )
                if recorded_adu.shape[:2] != data_adu.shape[:1] + data_adu.shape[2:3]:
                    raise ValueError(
                        f"{true_file}: (n_dc, n_readouts) = {recorded_adu.shape[:2]} "
                        f"does not match {file_name} "
                        f"{data_adu.shape[:1] + data_adu.shape[2:3]}"
                    )

            result = _extract_channel(
                output_channel, data_adu, recorded_adu, expected_adu, y0, x0, settings
            )
            on_trace = result["on_trace"]
            output_channel.extracted_error_adu = result["error_adu"] * u.adu
            output_channel.extracted_error_analytic_adu = (
                result["error_analytic_adu"] * u.adu
            )
            output_channel.extracted_vark_adu2 = (
                None if result["vark_adu2"] is None else result["vark_adu2"] * u.adu**2
            )
            output_channel.extracted_x_col_pix = result["x_col_pix"]
            output_channel.extracted_npix_eff = result["npix_eff"]
            output_channel.extraction_profile = result["profile_info"]
            # simulator truth: each component's ADU per column, summed straight down
            # the cutout (no extraction), (n_dc, n_readouts, n_cols)
            output_channel.sim_truth_adu = {
                comp: data_adu[:, i][..., on_trace].sum(axis=-2) * u.adu
                for i, comp in enumerate(components)
            }

            spectra = {
                comp: np.ascontiguousarray(result["flux_components"][:, i]) * u.adu
                for i, comp in enumerate(components)
            }
            output_channel.subsidiary_spectra_adu = spectra
            extracted[output_channel.name] = spectra

            if true_file is not None:
                # the true readout: what the pipeline actually measures
                output_channel.extracted_readout_adu = result["flux_recorded"] * u.adu
                _check_noise_against_analytic(
                    output_channel.name,
                    result["flux_recorded"],
                    result["flux_expected"],
                    result["error_analytic_adu"],
                    noisy,
                )
    logger.info(
        "Extracted spectra (%s, per detector column; Gaussian profile centre y = %s, "
        "sigma = %s pix) from detector readouts in %s%s",
        method,
        profile_center_y,
        profile_sigma_y,
        file_name,
        " and the true readouts" if true_readout_files else "",
    )
    return extracted


def _extraction_settings(
    det: Detector,
    *,
    wavel_solution: WavelSolution,
    profile_center_y: float,
    profile_sigma_y: float,
    box_half_height: float,
    method: str,
    noise_model: dict | None,
    min_good_profile_fraction: float = 0.0,
) -> dict:
    """Settings of _extract_channel: the profile/method parameters, the read noise
    the weights assume (the detector's first [detector] read_noise value) and the
    noise model of the analytic error."""
    read_noise_values = np.atleast_1d(det.read_noise_e_rms.to_value(u.electron / u.pix))
    weight_read_noise_e = float(read_noise_values[0]) if read_noise_values.size else 0.0
    if noise_model is None:
        noise_model = {"shot_noise": True, "read_noise_e": weight_read_noise_e}
    return {
        "wavel_solution": wavel_solution,
        "profile_center_y": profile_center_y,
        "profile_sigma_y": profile_sigma_y,
        "box_half_height": box_half_height,
        "method": method,
        "min_good_profile_fraction": float(min_good_profile_fraction),
        "weight_read_noise_e": weight_read_noise_e,
        "noise_model": {
            "shot_noise": bool(noise_model.get("shot_noise", True)),
            "read_noise_e": float(noise_model.get("read_noise_e", 0.0)),
        },
    }


def _extract_channel(
    output_channel: OutputChannel,
    components_adu: np.ndarray,
    recorded_adu: np.ndarray,
    expected_adu: np.ndarray,
    y0: int,
    x0: int,
    settings: dict,
) -> dict:
    """
    Extract one channel's readout cutout (lower-left pixel y0, x0) per detector
    column on the trace, for every dark-current slice.

    Args:
        components_adu: (n_dc, n_comp, n_read, ny, nx) per-component expectations
        recorded_adu, expected_adu: (n_dc, n_read, ny, nx) recorded frames and their
            noiseless expectation

    Returns {"flux_components": (n_dc, n_comp, n_read, n_cols), "flux_recorded",
    "flux_expected", "error_adu", "error_analytic_adu": (n_dc, n_read, n_cols),
    "vark_adu2": same or None (box sum), "npix_eff", "x_col_pix", "on_trace",
    "profile_info"}.
    """
    n_y, n_x = components_adu.shape[-2:]
    wavel_solution = settings["wavel_solution"]
    center_y = settings["profile_center_y"]

    # columns on the trace: those the wavelength solution gives a wavelength
    columns = column_wavelengths(wavel_solution, x0, n_x)
    on_trace = columns["on_trace"]
    if not on_trace.any():
        raise ValueError(
            f"No column of the {output_channel.name} readout cutout (x = {x0}.."
            f"{x0 + n_x - 1}) has a wavelength in {wavel_solution.source}"
        )
    profile = gaussian_trace_profile(
        n_y, y0, center_y, settings["profile_sigma_y"], on_trace
    )

    per_dc = [
        _extract_one_dc(
            output_channel.detector,
            components_adu[i_dc],
            recorded_adu[i_dc],
            expected_adu[i_dc],
            profile,
            on_trace,
            y0,
            settings,
        )
        for i_dc in range(components_adu.shape[0])
    ]
    stacked = {
        key: (
            None
            if per_dc[0][key] is None
            else np.stack([result[key] for result in per_dc])
        )
        for key in per_dc[0]
    }
    if settings["method"] == "box_sum":
        in_box = _box_rows(n_y, y0, center_y, settings["box_half_height"])
        npix_eff = np.full(int(on_trace.sum()), float(in_box.sum()))
    else:
        # uniform 1 ADU/pix frame, equal-variance weights: sum(P) / sum(P^2)
        npix_eff = 1.0 / np.sum(profile[:, on_trace] ** 2, axis=0)

    return {
        **stacked,
        "npix_eff": npix_eff,
        "x_col_pix": columns["x_col_pix"][on_trace],
        "on_trace": on_trace,
        "profile_info": {
            "profile": profile,
            "y0": y0,
            "x0": x0,
            "center_y": float(center_y),
            "sigma_y": float(settings["profile_sigma_y"]),
            "method": settings["method"],
        },
    }
