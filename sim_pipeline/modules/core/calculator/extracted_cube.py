"""Assemble per-angle extracted spectra into (wavelength = detector column, readout,
channel) cubes."""

from __future__ import annotations

import matplotlib.pyplot as plt
import glob
import logging
import os
from typing import List

import h5py
import numpy as np
from astropy.io import fits
from astropy.table import Table

from ...pipeline_registry import pipeline_stage
from ...utils.helpers.hdf5_io import (
    BIN_WAVEL_CEN_KEY,
    BIN_WAVEL_HI_KEY,
    BIN_WAVEL_LO_KEY,
    DETECTOR_EFFECTS_ATTR,
    ELECTRONS_KEY,
    ERROR_ANALYTIC_KEY,
    ERROR_TOTAL_KEY,
    EXTRACTED_BINNED_ERROR_ANALYTIC_KEY,
    EXTRACTED_BINNED_ERROR_KEY,
    EXTRACTED_BINNED_KEY,
    EXTRACTED_KEY,
    X_END_KEY,
    X_START_KEY,
    _extracted_group_name,
)
from ...utils.helpers.keys import (
    canonical_dc_rate,
    canonical_qe,
    format_binned_photoelectron_cube_name,
    format_extracted_cube_name,
    hdf5_path_matches_qe,
    parse_angle_from_hdf5_path,
)
from ...utils.helpers.output_dirs import run_id_from_path
from ...utils.loader import current_log_files
from ..instrumental.channels import FITS_CHANNEL_NAMES
from ..instrumental.detector import DARK_CURRENT_KEY  # noqa: F401  (re-exported)

logger = logging.getLogger(__name__)

ERROR_HDU_NAME = "ERROR"
ERROR_ANALYTIC_HDU_NAME = "ERROR_ANALYTIC"
EXPECTED_HDU_NAME = "EXPECTED"
# provenance header keys: the run (output tree) and the log file(s) written while
# the cube was made (LOGFILE, LOGFILE2, ...; names only, in <logs dir> and copied to
# the run directory at the end of the run)
RUN_ID_KEY = "RUNID"
LOG_FILE_KEY = "LOGFILE"


def provenance_cards(path: str) -> list:
    """Header cards naming the run that path belongs to and the current log file(s)."""
    cards = [
        (
            RUN_ID_KEY,
            run_id_from_path(path) or "unknown",
            "Run (output directory run_<YYYYMMDDHHMMSS>)",
        )
    ]
    log_files = current_log_files() or ["unknown"]
    for i, log_file in enumerate(log_files):
        key = LOG_FILE_KEY if i == 0 else f"{LOG_FILE_KEY}{i + 1}"
        cards.append((key, os.path.basename(log_file), "Log file of this run"))
    return cards


def read_provenance(header: fits.Header, file_name: str) -> dict:
    """{"run_id", "log_files"} from a header written with provenance_cards (for older
    files: the run ID from the file's path, and no log files)."""
    log_files = [
        str(header[key])
        for key in [LOG_FILE_KEY] + [f"{LOG_FILE_KEY}{i}" for i in range(2, 100)]
        if key in header
    ]
    return {
        "run_id": str(header.get(RUN_ID_KEY) or run_id_from_path(file_name) or "unknown"),
        "log_files": log_files,
    }


@pipeline_stage(depends_on=("record_info_at_angle_and_qe",))
def assemble_extracted_spectra_cubes(
    read_dir: str, qe: float, save_dir: str
) -> List[str]:
    """
    Build one FITS cube file per (QE, DC) from the extracted spectra stored in the
    angle HDF5 files, reading one angle file at a time.

    Readout axis: angle_index * n_readouts_per_angle + readout_index, angles sorted.

    Each file ``extracted_cube_qe_{qe}_dc_{dc}.fits`` holds:
        PRIMARY      the measured counts: each channel's spectrum extracted from its
                     true readout (recorded, noisy frames), numpy shape (n_cols,
                     n_readouts_total, n_channels), ADU
        <component>  one image HDU per component (each source, instrum_systematics,
                     dark_current), same shape: each extracted from its own noiseless
                     frame (expectations, for checking)
        EXPECTED     the sum of the components: the noiseless expectation of PRIMARY
        ERROR        1-sigma the extraction reports for PRIMARY, same shape, ADU
        ERROR_ANALYTIC  analytic 1-sigma of the noise drawn (a check), same shape
        WAVELENGTH   table, one row per detector column (the wavelength axis):
                     x_col_pix (pix), center, width, lower_edge, upper_edge (um), npix
        BINS         table: the wavelength solution's bins, wavel_lo, wavel_cen,
                     wavel_hi (um), x_start_pix, x_end_pix (pix), for resampling the
                     per-column spectra into bins downstream
        READOUTS     table: angle_deg, angle_index, readout_index

    The DC values are the ``dc_rates`` stored in the angle files (one extracted
    slice per DC, each with its own noise draws). The dark_current component is the
    dark charge extracted from its own 2D frame (the dark_current detector effect),
    like the other components. (Angle files without the measured spectrum fall back
    to PRIMARY = EXPECTED.)

    Returns: the written file paths.
    """
    group_name = _extracted_group_name(qe)
    hdf5_files = [
        f
        for f in glob.glob(os.path.join(read_dir, "angle_*.hdf5"))
        if hdf5_path_matches_qe(f, qe)
    ]
    hdf5_files = sorted(hdf5_files, key=parse_angle_from_hdf5_path)
    if not hdf5_files:
        logger.warning(
            "No angle HDF5 files for QE %s in %s; no cubes written", qe, read_dir
        )
        return []

    # geometry and layout from the first file
    with h5py.File(hdf5_files[0], "r") as handle:
        group = handle[group_name]
        channels = [k for k in group if isinstance(group[k], h5py.Group)]
        # "__" datasets (errors, vark) are not signal components
        components = [k for k in group[channels[0]].keys() if not k.startswith("__")]
        has_error = ERROR_TOTAL_KEY in group[channels[0]]
        has_error_an = ERROR_ANALYTIC_KEY in group[channels[0]]
        has_measured = EXTRACTED_KEY in group[channels[0]]
        detector_effects = str(group.attrs.get(DETECTOR_EFFECTS_ATTR, ""))
        dc_rates = np.asarray(group["dc_rates"])
        extraction_method = str(group.attrs.get("extraction_method", "unknown"))
        n_read = int(group.attrs["n_readouts"])
        t_frame_s = float(group.attrs["t_frame_s"])
        gain = float(group.attrs["gain_e_per_adu"])
        if not has_measured:
            logger.warning(
                "%s has no measured spectrum (%s); the cubes' PRIMARY is the noiseless "
                "sum of the components",
                hdf5_files[0],
                EXTRACTED_KEY,
            )
        # per-column geometry of the spectra's wavelength axis
        x_col_pix = np.asarray(group["x_col_pix"])
        npix = np.asarray(group["npix"])
        center = np.asarray(group["center"])
        width = np.asarray(group["width"])
        lower_edge = np.asarray(group["lower_edge"])
        upper_edge = np.asarray(group["upper_edge"])
        # the wavelength solution's bins (carried along for resampling downstream)
        bins_table = {
            "wavel_lo": np.asarray(group[BIN_WAVEL_LO_KEY]),
            "wavel_cen": np.asarray(group[BIN_WAVEL_CEN_KEY]),
            "wavel_hi": np.asarray(group[BIN_WAVEL_HI_KEY]),
        }
        if X_START_KEY in group and X_END_KEY in group:
            bins_table["x_start_pix"] = np.asarray(group[X_START_KEY])
            bins_table["x_end_pix"] = np.asarray(group[X_END_KEY])
    n_cols = len(center)  # samples along the wavelength axis: detector columns
    n_total = len(hdf5_files) * n_read

    # (n_dc, n_cols, n_readouts_total, n_channels) per component
    cube_shape = (len(dc_rates), n_cols, n_total, len(channels))
    cubes = {comp: np.zeros(cube_shape) for comp in components}
    measured = np.zeros(cube_shape) if has_measured else None
    error = np.zeros(cube_shape) if has_error else None
    error_an = np.zeros(cube_shape) if has_error_an else None
    angle_deg = np.zeros(n_total)
    angle_index = np.zeros(n_total, dtype=int)
    readout_index = np.zeros(n_total, dtype=int)

    for i_angle, hdf5_file in enumerate(hdf5_files):
        sl = slice(i_angle * n_read, (i_angle + 1) * n_read)
        with h5py.File(hdf5_file, "r") as handle:
            group = handle[group_name]
            if int(group.attrs["n_readouts"]) != n_read:
                raise ValueError(
                    f"{hdf5_file} has {group.attrs['n_readouts']} readouts per angle, "
                    f"expected {n_read}"
                )
            for i_ch, ch_name in enumerate(channels):
                for comp in components:
                    # stored (n_dc, n_readouts, n_cols) -> cube (n_dc, n_cols,
                    # n_readouts)
                    cubes[comp][:, :, sl, i_ch] = np.swapaxes(
                        np.asarray(group[ch_name][comp]), 1, 2
                    )
                for key, target in (
                    (EXTRACTED_KEY, measured),
                    (ERROR_TOTAL_KEY, error),
                    (ERROR_ANALYTIC_KEY, error_an),
                ):
                    if target is not None:
                        target[:, :, sl, i_ch] = np.swapaxes(
                            np.asarray(group[ch_name][key]), 1, 2
                        )
            angle_deg[sl] = float(group.attrs["angle_deg"])
        angle_index[sl] = i_angle
        readout_index[sl] = np.arange(n_read)

    wavelength_hdu = fits.BinTableHDU(
        Table(
            {
                "x_col_pix": x_col_pix,
                "center": center,
                "width": width,
                "lower_edge": lower_edge,
                "upper_edge": upper_edge,
                "npix": npix,
            },
            units={
                "x_col_pix": "pix",
                "center": "um",
                "width": "um",
                "lower_edge": "um",
                "upper_edge": "um",
                "npix": "pix",
            },
        ),
        name="WAVELENGTH",
    )
    wavelength_hdu.header["COMMENT"] = (
        "One row per extracted detector column (the cube's wavelength axis)"
    )
    bins_hdu = fits.BinTableHDU(
        Table(
            bins_table,
            units={
                key: ("pix" if key.startswith("x_") else "um") for key in bins_table
            },
        ),
        name="BINS",
    )
    bins_hdu.header["COMMENT"] = (
        "Wavelength-solution bins, for resampling the per-column spectra into bins "
        "(not used by the extraction)"
    )
    readouts_hdu = fits.BinTableHDU(
        Table(
            {
                "angle_deg": angle_deg,
                "angle_index": angle_index,
                "readout_index": readout_index,
            },
            units={"angle_deg": "deg"},
        ),
        name="READOUTS",
    )

    written = []
    for i_dc, dc_rate in enumerate(dc_rates):
        dc_rate = canonical_dc_rate(dc_rate)
        components_dc = {comp: cube[i_dc] for comp, cube in cubes.items()}
        expected = sum(components_dc.values())
        total = measured[i_dc] if measured is not None else expected

        primary = fits.PrimaryHDU(data=np.ascontiguousarray(total))
        header = primary.header
        header["BUNIT"] = "adu"
        header["MEASURED"] = (
            measured is not None,
            "PRIMARY is the measured (true-readout) spectrum",
        )
        header["DETEFFS"] = (
            detector_effects or "none",
            "Detector effects that ran (signal-chain order)",
        )
        header["QE"] = (canonical_qe(qe), "Quantum efficiency")
        header["DC"] = (dc_rate, "Dark current [e-/pix/s]")
        header["TFRAME"] = (t_frame_s, "Integration time of one frame [s]")
        header["GAIN"] = (gain, "Detector gain [e-/ADU]")
        header["EXTRACT"] = (extraction_method, "Spectral extraction method")
        header["NREADANG"] = (n_read, "Readouts per angle")
        header["NANGLES"] = (len(hdf5_files), "Number of angles")
        header["AXISWAVE"] = (3, "FITS axis: detector column = wavelength (numpy 0)")
        header["AXISREAD"] = (2, "FITS axis: readout (numpy axis 1)")
        header["AXISCHAN"] = (1, "FITS axis: channel (numpy axis 2)")
        for i_ch, ch_name in enumerate(channels):
            header[f"CHAN{i_ch}"] = FITS_CHANNEL_NAMES[ch_name]
        for i_comp, comp in enumerate(components_dc):
            header[f"COMP{i_comp}"] = comp
        for key, value, comment in provenance_cards(save_dir):
            header[key] = (value, comment)

        hdus = [primary]
        for comp, data in components_dc.items():
            hdu = fits.ImageHDU(data=np.ascontiguousarray(data), name=comp.upper())
            hdu.header["BUNIT"] = "adu"
            hdu.header["COMPNAME"] = comp
            hdus.append(hdu)
        hdu = fits.ImageHDU(data=np.ascontiguousarray(expected), name=EXPECTED_HDU_NAME)
        hdu.header["BUNIT"] = "adu"
        hdu.header["COMMENT"] = "Sum of the components: noiseless expectation of PRIMARY"
        hdus.append(hdu)
        for target, name, comment in (
            (error, ERROR_HDU_NAME, "1-sigma the extraction reports for PRIMARY"),
            (error_an, ERROR_ANALYTIC_HDU_NAME,
             "Analytic 1-sigma of the noise drawn (a check on PRIMARY's scatter)"),
        ):
            if target is None:
                continue
            hdu = fits.ImageHDU(data=np.ascontiguousarray(target[i_dc]), name=name)
            hdu.header["BUNIT"] = "adu"
            hdu.header["COMMENT"] = comment
            hdus.append(hdu)
        hdus += [wavelength_hdu.copy(), bins_hdu.copy(), readouts_hdu.copy()]

        file_name = os.path.join(save_dir, format_extracted_cube_name(qe, dc_rate))
        fits.HDUList(hdus).writeto(file_name, overwrite=True)
        written.append(file_name)
        logger.info(
            "Wrote extracted-spectra cube %s, shape (wavelength, readout, channel) = "
            "%s",
            file_name,
            total.shape,
        )
    return written


def _optional_hdu(hdul: fits.HDUList, name: str) -> np.ndarray | None:
    return np.asarray(hdul[name].data, dtype=float) if name in hdul else None


def read_extracted_cube(file_name: str) -> dict:
    """
    Read an ``extracted_cube_qe_*_dc_*.fits`` file back into arrays.

    Returns a dict with:
        total_adu            (n_cols, n_readouts_total, n_channels) ADU: the measured
                             spectra (PRIMARY)
        components_adu       {component name: same shape, ADU} (expectations)
        expected_adu         same shape: their sum, or None (no EXPECTED HDU)
        error_adu            same shape, or None (no ERROR HDU)
        error_analytic_adu   same shape, or None (no ERROR_ANALYTIC HDU)
        channels             FITS channel names in axis-2 order (e.g. "CH1BR")
        wavel_lo, wavel_cen, wavel_hi   (n_cols,) um at each column's lower edge,
                             centre and upper edge
        x_col_pix            (n_cols,) detector x of each column's centre
        npix                 (n_cols,) effective pixels per column
        bins                 the wavelength solution's bins (for resampling):
                             {"wavel_lo", "wavel_cen", "wavel_hi": (n_bins,) um, and
                             "x_start_pix", "x_end_pix": (n_bins,) pix if recorded}
        angle_deg, angle_index, readout_index   (n_readouts_total,)
        gain (e-/ADU), t_frame_s, qe, dc (e-/pix/s), n_angles, n_readouts_per_angle,
        extraction_method, file_name
        run_id               run directory name (RUNID), log_files  log file names
    """
    with fits.open(file_name) as hdul:
        header = hdul[0].header
        n_comp = sum(1 for key in header if key.startswith("COMP"))
        component_names = [header[f"COMP{i}"] for i in range(n_comp)]
        n_chan = sum(1 for key in header if key.startswith("CHAN"))
        channels = [header[f"CHAN{i}"] for i in range(n_chan)]
        wavelength = hdul["WAVELENGTH"].data
        readouts = hdul["READOUTS"].data
        bins = hdul["BINS"].data
        bins_dict = {
            name.lower(): np.asarray(bins[name], dtype=float)
            for name in bins.columns.names
        }
        return {
            "total_adu": np.asarray(hdul[0].data, dtype=float),
            "components_adu": {
                comp: np.asarray(hdul[comp.upper()].data, dtype=float)
                for comp in component_names
            },
            "expected_adu": _optional_hdu(hdul, EXPECTED_HDU_NAME),
            "error_adu": _optional_hdu(hdul, ERROR_HDU_NAME),
            "error_analytic_adu": _optional_hdu(hdul, ERROR_ANALYTIC_HDU_NAME),
            "channels": channels,
            "wavel_lo": np.asarray(wavelength["lower_edge"], dtype=float),
            "wavel_cen": np.asarray(wavelength["center"], dtype=float),
            "wavel_hi": np.asarray(wavelength["upper_edge"], dtype=float),
            "x_col_pix": np.asarray(wavelength["x_col_pix"], dtype=float),
            "npix": np.asarray(wavelength["npix"], dtype=float),
            "bins": bins_dict,
            "angle_deg": np.asarray(readouts["angle_deg"], dtype=float),
            "angle_index": np.asarray(readouts["angle_index"], dtype=int),
            "readout_index": np.asarray(readouts["readout_index"], dtype=int),
            "gain": float(header["GAIN"]),
            "t_frame_s": float(header["TFRAME"]),
            "qe": float(header["QE"]),
            "dc": float(header["DC"]),
            "n_angles": int(header["NANGLES"]),
            "n_readouts_per_angle": int(header["NREADANG"]),
            "extraction_method": str(header.get("EXTRACT", "unknown")),
            "file_name": str(file_name),
            **read_provenance(header, file_name),
        }


@pipeline_stage(depends_on=("record_info_at_angle_and_qe",))
def assemble_binned_photoelectron_cubes(
    read_dir: str, qe: float, save_dir: str
) -> List[str]:
    """
    Build one FITS cube of photoelectron counts, (wavelength, time, channel), per
    (QE, DC) from the BINNED extracted spectra in the angle HDF5 files (each channel's
    true-readout spectrum rebinned into the wavelength solution's bins, in electrons:
    <channel>/__electrons/__extracted_binned_adu), reading one angle file at a time.

    Time axis: one sample per readout, angles sorted, frames back to back (no dead
    time), so readout i spans [i * t_frame, (i + 1) * t_frame).

    Each file ``binned_photoelectron_cube_qe_{qe}_dc_{dc}.fits`` holds:
        PRIMARY      photoelectrons per bin per frame, numpy shape (n_bins, n_times,
                     n_channels), e-; NaN in bins not fully covered by detector columns
        ERROR        1-sigma the extraction reports for PRIMARY, same shape, e-
        ERROR_ANALYTIC  analytic 1-sigma of the noise drawn (a check), same shape, e-
        WAVELENGTH   table, one row per bin: lower_edge, center, upper_edge (um), and
                     x_start_pix, x_end_pix (pix) if recorded
        TIME         table, one row per readout: time_start_s, time_mid_s (s),
                     angle_deg, angle_index, readout_index

    The counts are the measured ones, from the true readout (all astrophysical and
    instrumental contributions, the dark charge and the noise draws of this DC
    value's realization).

    Returns: the written file paths.
    """
    group_name = _extracted_group_name(qe)
    hdf5_files = [
        f
        for f in glob.glob(os.path.join(read_dir, "angle_*.hdf5"))
        if hdf5_path_matches_qe(f, qe)
    ]
    hdf5_files = sorted(hdf5_files, key=parse_angle_from_hdf5_path)
    if not hdf5_files:
        logger.warning(
            "No angle HDF5 files for QE %s in %s; no binned photoelectron cubes written",
            qe,
            read_dir,
        )
        return []

    # layout and bins from the first file
    with h5py.File(hdf5_files[0], "r") as handle:
        group = handle[group_name]
        channels = [k for k in group if isinstance(group[k], h5py.Group)]
        e_group = group[channels[0]][ELECTRONS_KEY]
        if EXTRACTED_BINNED_KEY not in e_group:
            raise KeyError(
                f"{hdf5_files[0]}: no binned extracted spectrum "
                f"({channels[0]}/{ELECTRONS_KEY}/{EXTRACTED_BINNED_KEY})"
            )
        has_error = EXTRACTED_BINNED_ERROR_KEY in e_group
        has_error_an = EXTRACTED_BINNED_ERROR_ANALYTIC_KEY in e_group
        dc_rates = np.asarray(group["dc_rates"])
        extraction_method = str(group.attrs.get("extraction_method", "unknown"))
        n_read = int(group.attrs["n_readouts"])
        t_frame_s = float(group.attrs["t_frame_s"])
        bins_table = {
            "lower_edge": np.asarray(group[BIN_WAVEL_LO_KEY]),
            "center": np.asarray(group[BIN_WAVEL_CEN_KEY]),
            "upper_edge": np.asarray(group[BIN_WAVEL_HI_KEY]),
        }
        if X_START_KEY in group and X_END_KEY in group:
            bins_table["x_start_pix"] = np.asarray(group[X_START_KEY])
            bins_table["x_end_pix"] = np.asarray(group[X_END_KEY])
    n_bins = len(bins_table["center"])
    n_times = len(hdf5_files) * n_read

    # (n_dc, n_bins, n_times, n_channels)
    cube_shape = (len(dc_rates), n_bins, n_times, len(channels))
    counts_e = np.zeros(cube_shape)
    error_e = np.zeros(cube_shape) if has_error else None
    error_an_e = np.zeros(cube_shape) if has_error_an else None
    angle_deg = np.zeros(n_times)
    angle_index = np.zeros(n_times, dtype=int)
    readout_index = np.zeros(n_times, dtype=int)

    for i_angle, hdf5_file in enumerate(hdf5_files):
        sl = slice(i_angle * n_read, (i_angle + 1) * n_read)
        with h5py.File(hdf5_file, "r") as handle:
            group = handle[group_name]
            if int(group.attrs["n_readouts"]) != n_read:
                raise ValueError(
                    f"{hdf5_file} has {group.attrs['n_readouts']} readouts per angle, "
                    f"expected {n_read}"
                )
            for i_ch, ch_name in enumerate(channels):
                e_group = group[ch_name][ELECTRONS_KEY]
                # stored (n_dc, n_readouts, n_bins) -> cube (n_dc, n_bins, n_readouts)
                counts_e[:, :, sl, i_ch] = np.swapaxes(
                    np.asarray(e_group[EXTRACTED_BINNED_KEY]), 1, 2
                )
                if has_error:
                    error_e[:, :, sl, i_ch] = np.swapaxes(
                        np.asarray(e_group[EXTRACTED_BINNED_ERROR_KEY]), 1, 2
                    )
                if has_error_an:
                    error_an_e[:, :, sl, i_ch] = np.swapaxes(
                        np.asarray(e_group[EXTRACTED_BINNED_ERROR_ANALYTIC_KEY]), 1, 2
                    )
            angle_deg[sl] = float(group.attrs["angle_deg"])
        angle_index[sl] = i_angle
        readout_index[sl] = np.arange(n_read)

    # frames back to back
    time_start_s = np.arange(n_times) * t_frame_s
    time_mid_s = time_start_s + 0.5 * t_frame_s

    wavelength_hdu = fits.BinTableHDU(
        Table(
            bins_table,
            units={key: ("pix" if key.startswith("x_") else "um") for key in bins_table},
        ),
        name="WAVELENGTH",
    )
    wavelength_hdu.header["COMMENT"] = (
        "One row per wavelength bin (the cube's wavelength axis)"
    )
    time_hdu = fits.BinTableHDU(
        Table(
            {
                "time_start_s": time_start_s,
                "time_mid_s": time_mid_s,
                "angle_deg": angle_deg,
                "angle_index": angle_index,
                "readout_index": readout_index,
            },
            units={"time_start_s": "s", "time_mid_s": "s", "angle_deg": "deg"},
        ),
        name="TIME",
    )
    time_hdu.header["COMMENT"] = (
        "One row per readout (the cube's time axis); frames back to back, no dead time"
    )

    written = []
    for i_dc, dc_rate in enumerate(dc_rates):
        dc_rate = canonical_dc_rate(dc_rate)
        primary = fits.PrimaryHDU(data=np.ascontiguousarray(counts_e[i_dc]))
        header = primary.header
        header["BUNIT"] = "electron"
        header["QE"] = (canonical_qe(qe), "Quantum efficiency")
        header["DC"] = (dc_rate, "Dark current [e-/pix/s]")
        header["TFRAME"] = (t_frame_s, "Integration time of one frame [s]")
        header["EXTRACT"] = (extraction_method, "Spectral extraction method")
        header["NREADANG"] = (n_read, "Readouts per angle")
        header["NANGLES"] = (len(hdf5_files), "Number of angles")
        header["NBINS"] = (n_bins, "Number of wavelength bins")
        header["AXISWAVE"] = (3, "FITS axis: wavelength bin (numpy axis 0)")
        header["AXISTIME"] = (2, "FITS axis: time = readout (numpy axis 1)")
        header["AXISCHAN"] = (1, "FITS axis: channel (numpy axis 2)")
        for i_ch, ch_name in enumerate(channels):
            header[f"CHAN{i_ch}"] = FITS_CHANNEL_NAMES[ch_name]
        header["COMMENT"] = (
            "Photoelectrons per wavelength bin per frame: each channel's spectrum "
            "extracted from its true readout (recorded frames, with the noise draws "
            "and dark charge), rebinned into the wavelength solution's bins"
        )
        for key, value, comment in provenance_cards(save_dir):
            header[key] = (value, comment)

        hdus = [primary]
        for target, name, comment in (
            (error_e, ERROR_HDU_NAME, "1-sigma the extraction reports for PRIMARY"),
            (error_an_e, ERROR_ANALYTIC_HDU_NAME,
             "Analytic 1-sigma of the noise drawn (a check on PRIMARY's scatter)"),
        ):
            if target is None:
                continue
            hdu = fits.ImageHDU(data=np.ascontiguousarray(target[i_dc]), name=name)
            hdu.header["BUNIT"] = "electron"
            hdu.header["COMMENT"] = comment
            hdus.append(hdu)
        hdus += [wavelength_hdu.copy(), time_hdu.copy()]

        file_name = os.path.join(
            save_dir, format_binned_photoelectron_cube_name(qe, dc_rate)
        )
        fits.HDUList(hdus).writeto(file_name, overwrite=True)
        written.append(file_name)
        logger.info(
            "Wrote binned photoelectron cube %s, shape (wavelength, time, channel) = "
            "%s",
            file_name,
            counts_e[i_dc].shape,
        )
    return written


def read_binned_photoelectron_cube(file_name: str) -> dict:
    """
    Read a ``binned_photoelectron_cube_qe_*_dc_*.fits`` file back into arrays.

    Returns a dict with:
        counts_e             (n_bins, n_times, n_channels) photoelectrons per frame
        error_e              same shape, or None (no ERROR HDU)
        error_analytic_e     same shape, or None (no ERROR_ANALYTIC HDU)
        channels             FITS channel names in axis-2 order (e.g. "CH1BR")
        wavel_lo, wavel_cen, wavel_hi   (n_bins,) um
        time_start_s, time_mid_s, angle_deg, angle_index, readout_index  (n_times,)
        t_frame_s, qe, dc (e-/pix/s), n_angles, n_readouts_per_angle,
        extraction_method, file_name
        run_id               run directory name (RUNID), log_files  log file names
    """
    with fits.open(file_name) as hdul:
        header = hdul[0].header
        n_chan = sum(1 for key in header if key.startswith("CHAN"))
        wavelength = hdul["WAVELENGTH"].data
        times = hdul["TIME"].data
        return {
            "counts_e": np.asarray(hdul[0].data, dtype=float),
            "error_e": _optional_hdu(hdul, ERROR_HDU_NAME),
            "error_analytic_e": _optional_hdu(hdul, ERROR_ANALYTIC_HDU_NAME),
            "channels": [header[f"CHAN{i}"] for i in range(n_chan)],
            "wavel_lo": np.asarray(wavelength["lower_edge"], dtype=float),
            "wavel_cen": np.asarray(wavelength["center"], dtype=float),
            "wavel_hi": np.asarray(wavelength["upper_edge"], dtype=float),
            "time_start_s": np.asarray(times["time_start_s"], dtype=float),
            "time_mid_s": np.asarray(times["time_mid_s"], dtype=float),
            "angle_deg": np.asarray(times["angle_deg"], dtype=float),
            "angle_index": np.asarray(times["angle_index"], dtype=int),
            "readout_index": np.asarray(times["readout_index"], dtype=int),
            "t_frame_s": float(header["TFRAME"]),
            "qe": float(header["QE"]),
            "dc": float(header["DC"]),
            "n_angles": int(header["NANGLES"]),
            "n_readouts_per_angle": int(header["NREADANG"]),
            "extraction_method": str(header.get("EXTRACT", "unknown")),
            "file_name": str(file_name),
            **read_provenance(header, file_name),
        }
