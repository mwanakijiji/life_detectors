"""Write detector readouts to FITS, and extract spectra back out of them."""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Sequence

import astropy.units as u
import numpy as np
from astropy.io import fits
from scipy.special import ndtr

from ...pipeline_registry import pipeline_stage
from .channels import FITS_CHANNEL_NAMES
from .detector import SYSTEMATICS_KEY
from .sharp_birchall import SharpBirchallExtractor
from .wavel_solution import WavelSolution, column_wavelengths

if TYPE_CHECKING:
    from .channels import OutputChannel
    from .detector import Detector

logger = logging.getLogger(__name__)


def _readout_cube_adu(output_channel: OutputChannel) -> tuple[list[str], np.ndarray]:
    """Stack a channel's readout frames into
    (n_components, n_readouts, n_pix, n_pix) ADU.
    """
    frames_list = output_channel.readout_frames
    if not frames_list:
        raise RuntimeError(
            f"{output_channel.name} has no readout frames; run "
            "expose_plus_detector_effects() first"
        )
    gain_e_per_adu = output_channel.detector.gain.to_value(u.electron / u.adu)
    components = list(frames_list[0].source_e) + [SYSTEMATICS_KEY]
    cube = np.stack(
        [
            np.stack(
                [
                    (
                        frames.systematics_e
                        if comp == SYSTEMATICS_KEY
                        else frames.source_e[comp]
                    )
                    for frames in frames_list
                ]
            )
            for comp in components
        ]
    )
    return components, cube / gain_e_per_adu


@pipeline_stage(depends_on=("expose_plus_detector_effects",))
def write_detector_readouts(
    output_channels: dict,
    file_name: str,
    t_frame: u.Quantity,
    header_cards: dict | None = None,
    cutout: bool = True,
) -> str:
    """
    Write one FITS file of detector readouts, with one image HDU per output channel.

    Each channel HDU (EXTNAME = CH1BR, CH2BR, CH3DK or CH4DK) holds a cube
    (n_components, n_readouts, ny, nx) in ADU. The components are each source
    and the detector systematics, named in the header as COMP0, COMP1, ...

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
    for key, val in (header_cards or {}).items():
        primary.header[key] = val

    hdus = [primary]
    for output_channel in output_channels.values():
        components, cube_adu = _readout_cube_adu(output_channel)
        n_y_full, n_x_full = cube_adu.shape[-2:]
        y0, x0 = 0, 0
        buffer_y, buffer_x = 0, 0
        if cutout:
            det = output_channel.detector
            buffer_y, buffer_x = det.footprint_buffer_yx
            y0, y1, x0, x1 = det.footprint_bbox(buffer_yx=(buffer_y, buffer_x))
            cube_adu = cube_adu[..., y0:y1, x0:x1]
        hdu = fits.ImageHDU(data=cube_adu, name=FITS_CHANNEL_NAMES[output_channel.name])
        hdu.header["BUNIT"] = "adu"
        hdu.header["Y0"] = (y0, "Cutout lower row on the full frame (0-based)")
        hdu.header["X0"] = (x0, "Cutout lower column on the full frame (0-based)")
        hdu.header["FULLNY"] = (n_y_full, "Full-frame rows")
        hdu.header["FULLNX"] = (n_x_full, "Full-frame columns")
        hdu.header["BUFFY"] = (buffer_y, "Cutout rows of buffer around the trace")
        hdu.header["BUFFX"] = (buffer_x, "Cutout columns of buffer around the trace")
        hdu.header["GAIN"] = (
            output_channel.detector.gain.to_value(u.electron / u.adu),
            "Detector gain [e-/ADU]",
        )
        hdu.header["NCOMP"] = (len(components), "Number of signal components (axis 4)")
        hdu.header["NREAD"] = (cube_adu.shape[1], "Number of readouts (axis 3)")
        for i, comp in enumerate(components):
            hdu.header[f"COMP{i}"] = comp
        hdus.append(hdu)

    Path(file_name).parent.mkdir(parents=True, exist_ok=True)
    fits.HDUList(hdus).writeto(file_name, overwrite=True)
    logger.info("Wrote detector readouts to %s", file_name)
    return file_name


EXTRACTION_METHODS = ("sharp_birchall", "box_sum")


def _model_variance_adu2(
    total_adu: np.ndarray,
    gain_e_per_adu: float,
    dc_rate_e_pix_s: float,
    t_frame_s: float,
    read_noise_e: float,
) -> np.ndarray:
    """
    Per-pixel variance (ADU^2) of one readout: shot noise on the expected charge,
    plus dark charge, plus read noise.

    ## ## TODO: the readout frames are noiseless expectation values, so this is a
    model, not a measurement. Once frames include noise, replace it (e.g. with a
    variance estimated from the noisy frames).
    """
    charge_e = (
        np.clip(total_adu * gain_e_per_adu, 0.0, None) + dc_rate_e_pix_s * t_frame_s
    )
    return charge_e / gain_e_per_adu**2 + (read_noise_e / gain_e_per_adu) ** 2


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


def _box_sum_spectra(
    data_adu: np.ndarray,
    y0: int,
    center_y: float,
    box_half_height: float,
    on_trace: np.ndarray,
) -> tuple[np.ndarray, int]:
    """
    Sum, per on-trace column, the rows whose centres lie within box_half_height of
    the profile centre. Returns ((n_comp, n_read, n_cols_on_trace) ADU, number of
    rows summed).
    """
    n_y = data_adu.shape[-2]
    row_centres = y0 + np.arange(n_y) + 0.5
    in_box = np.abs(row_centres - center_y) <= box_half_height
    if not in_box.any():
        raise ValueError(
            f"Box-sum aperture (centre y = {center_y}, half-height {box_half_height}) "
            f"contains none of the cutout rows {y0}..{y0 + n_y - 1}"
        )
    box = data_adu[..., in_box, :].sum(axis=-2)  # (n_comp, n_read, n_x)
    return box[..., on_trace], int(in_box.sum())


def _sharp_birchall_spectra(
    det: Detector,
    data_adu: np.ndarray,
    profile: np.ndarray,
    on_trace: np.ndarray,
    dc_rates: np.ndarray,
    t_frame_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sharp & Birchall extraction of each on-trace column with the given (n_y, n_x)
    profile. Returns flux (n_dc, n_comp, n_read, n_cols), error and vark (n_dc,
    n_read, n_cols), on the on-trace columns only.
    """
    n_comp, n_read = data_adu.shape[:2]
    profile = profile[np.newaxis]  # (1, n_y, n_x): a single trace
    gain = det.gain.to_value(u.electron / u.adu)
    read_noise_values = np.atleast_1d(det.read_noise_e_rms.to_value(u.electron / u.pix))
    if read_noise_values.size > 1:
        logger.warning(
            "Several read-noise values configured (%s); Sharp & Birchall extraction "
            "uses the first, %s e-",
            read_noise_values,
            read_noise_values[0],
        )
    read_noise_e = float(read_noise_values[0]) if read_noise_values.size else 0.0

    n_cols = int(np.count_nonzero(on_trace))
    flux = np.zeros((len(dc_rates), n_comp, n_read, n_cols))
    var_flux = np.zeros((len(dc_rates), n_read, n_cols))
    vark = np.zeros((len(dc_rates), n_read, n_cols))
    for i_dc, dc_rate in enumerate(dc_rates):
        for r in range(n_read):
            frames_adu = data_adu[:, r]  # (n_comp, ny, nx)
            variance = _model_variance_adu2(
                frames_adu.sum(axis=0), gain, float(dc_rate), t_frame_s, read_noise_e
            )
            extractor = SharpBirchallExtractor(profile, variance, read_noise_e / gain)
            col_flux, col_var, col_vark = extractor.extract(frames_adu)
            # single trace: spectrum index 0; keep the on-trace columns
            flux[i_dc, :, r] = col_flux[:, 0, on_trace]
            var_flux[i_dc, r] = col_var[0, on_trace]
            vark[i_dc, r] = col_vark[0, on_trace]
    return flux, np.sqrt(var_flux), vark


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
    t_frame: u.Quantity | None = None,
    dc_rates: Sequence[float] | np.ndarray | None = None,
) -> Dict[str, Dict[str, u.Quantity]]:
    """
    Read the readout FITS file (cutout or full frame) back in and extract each
    readout of each channel into counts vs. detector column (ADU per frame), once
    per dark-current value.

    The extraction uses only the readouts, the wavelength solution and the profile
    parameters: the columns on the trace are those the wavelength solution gives a
    wavelength (WAVEL_COL, interpolated to the cutout columns), and the trace's
    cross-dispersion profile is an extended Gaussian (gaussian_trace_profile). It does
    not know where the wavelength bins are (no footprint, no bin edges); the spectra
    are sampled once per detector column.

    method:
        "sharp_birchall"  Sharp & Birchall (2010) optimal extraction of each column
                          with the Gaussian profile (see ``sharp_birchall.py``). Also
                          gives 1-sigma errors (diag C^-1) and the Eqn 19 vark, from
                          a modelled variance image for each DC value.
        "box_sum"         sum of the rows within box_half_height of the profile
                          centre, per column; no errors, DC-independent.

    Stores on each channel:
        extracted_spectra_adu[component]  Quantity (n_dc, n_readouts, n_cols), ADU
        extracted_error_adu               Quantity (n_dc, n_readouts, n_cols), ADU, or
                                          None
        extracted_vark_adu2               Quantity (n_dc, n_readouts, n_cols), ADU^2,
                                          or None
        extracted_x_col_pix               (n_cols,) detector x of each column's centre
        extracted_npix_eff                (n_cols,) effective pixels per column: the
                                          extracted value of a uniform 1 ADU/pix frame
                                          (equal-variance weights: 1 / sum(P^2) for
                                          Sharp & Birchall; rows summed for box_sum),
                                          used for the dark-current pedestal
        extraction_profile                {"profile": (n_y, n_x), "y0", "x0",
                                          "center_y", "sigma_y", "method"} (the
                                          profile on this channel's cutout)

    Returns: {channel name: {component name: Quantity (n_dc, n_readouts, n_cols)}}
    """
    if method not in EXTRACTION_METHODS:
        raise ValueError(
            f"Unknown extraction method {method!r}; choose from {EXTRACTION_METHODS}"
        )
    dc_rates = np.atleast_1d(
        np.asarray([0.0] if dc_rates is None else dc_rates, dtype=float)
    )
    if method == "sharp_birchall":
        if t_frame is None:
            raise ValueError(
                "Sharp & Birchall extraction needs t_frame for the variance model"
            )
        logger.warning(
            "Sharp & Birchall variances are modelled from noiseless readout frames "
            "(shot noise of the expected charge + dark charge + read noise); update "
            "_model_variance_adu2 in readouts.py once frames include real noise"
        )

    extracted = {}
    with fits.open(file_name) as hdul:
        for output_channel in output_channels.values():
            hdu = hdul[FITS_CHANNEL_NAMES[output_channel.name]]
            components = [hdu.header[f"COMP{i}"] for i in range(hdu.header["NCOMP"])]
            data_adu = np.asarray(hdu.data, dtype=float)  # (n_comp, n_read, ny, nx)
            det = output_channel.detector
            y0, x0 = int(hdu.header["Y0"]), int(hdu.header["X0"])
            n_y, n_x = data_adu.shape[-2:]

            # columns on the trace: those the wavelength solution gives a wavelength
            columns = column_wavelengths(wavel_solution, x0, n_x)
            on_trace = columns["on_trace"]
            if not on_trace.any():
                raise ValueError(
                    f"No column of the {output_channel.name} readout cutout (x = {x0}.."
                    f"{x0 + n_x - 1}) has a wavelength in {wavel_solution.source}"
                )
            profile = gaussian_trace_profile(
                n_y, y0, profile_center_y, profile_sigma_y, on_trace
            )

            if method == "box_sum":
                box, n_rows = _box_sum_spectra(
                    data_adu, y0, profile_center_y, box_half_height, on_trace
                )  # (n_comp, n_read, n_cols)
                flux = np.broadcast_to(box, (len(dc_rates),) + box.shape)
                npix_eff = np.full(box.shape[-1], float(n_rows))
                output_channel.extracted_error_adu = None
                output_channel.extracted_vark_adu2 = None
            else:
                flux, error, vark = _sharp_birchall_spectra(
                    det, data_adu, profile, on_trace, dc_rates, t_frame.to_value(u.s)
                )
                # uniform 1 ADU/pix frame, equal-variance weights: sum(P) / sum(P^2)
                npix_eff = 1.0 / np.sum(profile[:, on_trace] ** 2, axis=0)
                output_channel.extracted_error_adu = error * u.adu
                output_channel.extracted_vark_adu2 = vark * u.adu**2

            output_channel.extracted_x_col_pix = columns["x_col_pix"][on_trace]
            output_channel.extracted_npix_eff = npix_eff
            output_channel.extraction_profile = {
                "profile": profile,
                "y0": y0,
                "x0": x0,
                "center_y": float(profile_center_y),
                "sigma_y": float(profile_sigma_y),
                "method": method,
            }

            spectra = {
                comp: np.ascontiguousarray(flux[:, i]) * u.adu
                for i, comp in enumerate(components)
            }
            output_channel.extracted_spectra_adu = spectra
            extracted[output_channel.name] = spectra
    logger.info(
        "Extracted spectra (%s, per detector column; Gaussian profile centre y = %s, "
        "sigma = %s pix) from detector readouts in %s",
        method,
        profile_center_y,
        profile_sigma_y,
        file_name,
    )
    return extracted
