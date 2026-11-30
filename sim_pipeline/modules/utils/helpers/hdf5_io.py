"""HDF5 recording helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import astropy.units as u
import h5py
import numpy as np

from ...core.instrumental.effects import dc_rates_for_detector
from ...core.instrumental.wavel_solution import wavel_at_x
from ...pipeline_registry import pipeline_stage
from .keys import (
    canonical_angle_deg,
    canonical_qe,
    format_angle_qe_hdf5_name,
)

if TYPE_CHECKING:
    from ...core.instrumental.wavel_solution import WavelSolution

logger = logging.getLogger(__name__)


# per-channel datasets that are not signal components (leading "__")
ERROR_TOTAL_KEY = "__error_total"
ERROR_ANALYTIC_KEY = "__error_analytic"
VARK_TOTAL_KEY = "__vark_total"
# per-channel subgroup holding the same spectra in electrons (leading "__", so readers
# that list a channel's components skip it)
ELECTRONS_KEY = "__electrons"
# per-channel datasets of the channel's one physical extracted spectrum (the true
# readout's): per detector column, and rebinned into the wavelength bins
EXTRACTED_KEY = "__extracted_adu"
EXTRACTED_BINNED_KEY = "__extracted_binned_adu"
EXTRACTED_BINNED_ERROR_KEY = "__extracted_binned_error_adu"
EXTRACTED_BINNED_ERROR_ANALYTIC_KEY = "__extracted_binned_error_analytic_adu"
# group attribute: the detector effects that ran (signal-chain order)
DETECTOR_EFFECTS_ATTR = "detector_effects"
# group-level datasets / attribute recording the wavelength solution
X_START_KEY = "x_start_pix"
X_END_KEY = "x_end_pix"
WAVEL_PER_COLUMN_KEY = "wavel_per_column"
WAVEL_SOLUTION_FILE_ATTR = "wavel_solution_file"
BIN_WAVEL_LO_KEY = "bin_wavel_lo"
BIN_WAVEL_CEN_KEY = "bin_wavel_cen"
BIN_WAVEL_HI_KEY = "bin_wavel_hi"
# sampling of the extracted spectra (group attribute)
SAMPLING_ATTR = "sampling"
SAMPLING_COLUMN = "detector_column"


def _extracted_group_name(qe: float) -> str:
    # leading "__" so readers that walk dc_*_qe_* groups (snr_from_hdf5) skip it
    return f"__extracted_qe_{canonical_qe(qe):04.2f}"


def _to_value(quantity: u.Quantity | np.ndarray, unit: str) -> np.ndarray:
    return np.asarray(
        quantity.to_value(unit) if hasattr(quantity, "to_value") else quantity
    )


def _write_wavel_solution(
    group: h5py.Group, wavel_solution: WavelSolution | None
) -> None:
    """Record the wavelength solution used for these spectra in the extracted group,
    including its wavelength bins (not used by the per-column extraction; kept for
    resampling into bins downstream)."""
    if wavel_solution is None:
        group.attrs[WAVEL_SOLUTION_FILE_ATTR] = "(none given)"
        return
    group.attrs[WAVEL_SOLUTION_FILE_ATTR] = str(wavel_solution.source)
    for key, values, what in (
        (BIN_WAVEL_LO_KEY, wavel_solution.wavel_lo, "lower edge"),
        (BIN_WAVEL_CEN_KEY, wavel_solution.wavel_cen, "centre"),
        (BIN_WAVEL_HI_KEY, wavel_solution.wavel_hi, "upper edge"),
    ):
        dset = group.create_dataset(key, data=_to_value(values, "um"))
        dset.attrs["unit"] = "um"
        dset.attrs["description"] = (
            f"Wavelength-solution bins: {what} of each bin (for resampling the "
            "per-column spectra into bins; not used by the extraction)"
        )
    if wavel_solution.x_lo is not None and wavel_solution.x_hi is not None:
        for key, values, what in (
            (X_START_KEY, wavel_solution.x_lo, "start"),
            (X_END_KEY, wavel_solution.x_hi, "end"),
        ):
            dset = group.create_dataset(key, data=_to_value(values, "pix"))
            dset.attrs["unit"] = "pix"
            dset.attrs["description"] = (
                f"Detector x at the {what} of each wavelength bin (continuous; "
                "pixel column k spans [k, k+1))"
            )
    if wavel_solution.wavel_col is not None:
        dset = group.create_dataset(
            WAVEL_PER_COLUMN_KEY, data=_to_value(wavel_solution.wavel_col, "um")
        )
        dset.attrs["unit"] = "um"
        dset.attrs["description"] = (
            "Wavelength at the centre (x = k + 0.5) of each detector column k; NaN "
            "off the trace"
        )


def _write_extracted_spectra(
    file_name_hdf5: str,
    *,
    angle_deg: float,
    qe: float,
    output_channels: dict,
    t_frame: u.Quantity,
    subsidiary_spectra_adu: dict,
    extracted_errors_adu: dict | None,
    extraction_method: str,
    wavel_solution: WavelSolution | None = None,
    extracted_spectra_adu: dict | None = None,
    detector_effect_names: list | None = None,
) -> None:
    """Write per-readout extracted spectra (and errors), the per-column geometry and
    the wavelength solution (incl. its bins) to an angle HDF5 file, in ADU and (in
    each channel's __electrons subgroup) in electrons.
    """
    if wavel_solution is None:
        raise ValueError(
            "The per-column spectra need the wavelength solution (wavel_solution) to "
            "record each column's wavelength"
        )
    ref_channel = output_channels["output_3_dark"]
    det = ref_channel.detector
    dc_rates = dc_rates_for_detector(det)
    x_col_pix = np.asarray(ref_channel.extracted_x_col_pix, dtype=float)
    for name in subsidiary_spectra_adu:
        other = output_channels[name].extracted_x_col_pix
        if other is None or not np.array_equal(np.asarray(other), x_col_pix):
            raise ValueError(
                f"{name} was extracted on different detector columns than "
                f"{ref_channel.name}; the angle file needs one column axis"
            )
    wavel_lo = wavel_at_x(wavel_solution, x_col_pix - 0.5)
    wavel_hi = wavel_at_x(wavel_solution, x_col_pix + 0.5)
    with h5py.File(file_name_hdf5, "w") as handle:
        group = handle.create_group(_extracted_group_name(qe))
        group.attrs["angle_deg"] = float(angle_deg)
        group.attrs["qe"] = float(qe)
        group.attrs["t_frame_s"] = float(t_frame.to_value(u.s))
        group.attrs["gain_e_per_adu"] = float(det.gain.to_value(u.electron / u.adu))
        group.attrs["extraction_method"] = str(extraction_method)
        group.attrs[SAMPLING_ATTR] = SAMPLING_COLUMN
        group.attrs[DETECTOR_EFFECTS_ATTR] = ", ".join(detector_effect_names or [])
        group.create_dataset("dc_rates", data=dc_rates)
        # per-column geometry (the spectra's last axis)
        for key, values, unit, description in (
            ("x_col_pix", x_col_pix, "pix", "Detector x of each column's centre"),
            ("center", wavel_at_x(wavel_solution, x_col_pix), "um",
             "Wavelength at each column's centre (interpolated, wavelength solution)"),
            ("lower_edge", wavel_lo, "um", "Wavelength at each column's lower x edge"),
            ("upper_edge", wavel_hi, "um", "Wavelength at each column's upper x edge"),
            ("width", wavel_hi - wavel_lo, "um", "Wavelength span of each column"),
            ("npix", np.asarray(ref_channel.extracted_npix_eff, dtype=float), "pix",
             "Effective pixels per column (equal-variance weights)"),
        ):
            dset = group.create_dataset(key, data=values)
            dset.attrs["unit"] = unit
            dset.attrs["description"] = description
        _write_wavel_solution(group, wavel_solution)
        n_readouts = None
        for ch_name, spectra in subsidiary_spectra_adu.items():
            ch_group = group.create_group(ch_name)
            e_group = ch_group.create_group(ELECTRONS_KEY)
            # this channel's own gain (e-/ADU), to convert ADU -> electrons
            gain = float(
                output_channels[ch_name].detector.gain.to_value(u.electron / u.adu)
            )
            e_group.attrs["gain_e_per_adu"] = gain
            for component, spectrum in spectra.items():
                values = np.asarray(
                    spectrum.to_value("adu")
                )  # (n_dc, n_readouts, n_bins)
                if values.shape[0] != len(dc_rates):
                    raise ValueError(
                        f"{ch_name}/{component}: {values.shape[0]} DC slices, "
                        f"expected {len(dc_rates)}"
                    )
                n_readouts = values.shape[1]
                dset = ch_group.create_dataset(component, data=values)
                dset.attrs["unit"] = "adu"
                dset = e_group.create_dataset(component, data=values * gain)
                dset.attrs["unit"] = "electron"
            errors = (extracted_errors_adu or {}).get(ch_name)
            if errors is not None:
                for key, value, description in (
                    (ERROR_TOTAL_KEY, errors.get("error"),
                     "1-sigma the extraction reports for the measured spectrum "
                     "(variance estimated from the recorded frame)"),
                    (ERROR_ANALYTIC_KEY, errors.get("error_analytic"),
                     "Analytic 1-sigma of the noise drawn (expected frame through the "
                     "extraction weights); a check on the measured noise"),
                ):
                    if value is None:
                        continue
                    error_adu = np.asarray(u.Quantity(value, u.adu).to_value(u.adu))
                    dset = ch_group.create_dataset(key, data=error_adu)
                    dset.attrs["unit"] = "adu"
                    dset.attrs["description"] = description
                    dset = e_group.create_dataset(key, data=error_adu * gain)
                    dset.attrs["unit"] = "electron"
                    dset.attrs["description"] = description
                if errors.get("vark") is not None:
                    vark_adu2 = np.asarray(errors["vark"].to_value("adu2"))
                    dset = ch_group.create_dataset(VARK_TOTAL_KEY, data=vark_adu2)
                    dset.attrs["unit"] = "adu2"
                    dset = e_group.create_dataset(
                        VARK_TOTAL_KEY, data=vark_adu2 * gain**2
                    )
                    dset.attrs["unit"] = "electron2"
            extracted = (extracted_spectra_adu or {}).get(ch_name)
            if extracted is not None:
                _write_channel_extracted(ch_group, e_group, extracted, gain)
        group.attrs["n_readouts"] = int(n_readouts or 0)


def _write_channel_extracted(
    ch_group: h5py.Group, e_group: h5py.Group, extracted: dict, gain: float
) -> None:
    """Write one channel's extracted spectrum (per column and binned; see
    InstrumentDepTerms.extract_spectra_from_readouts) in ADU, and in electrons."""
    per_column, binned = extracted["per_column"], extracted["binned"]
    for key, spectrum, description in (
        (EXTRACTED_KEY, per_column["adu"],
         "Extracted spectrum of the true readout (recorded, noisy frames), ADU per "
         "detector column (wavelengths: center / lower_edge / upper_edge)"),
        (EXTRACTED_BINNED_KEY, binned["adu"],
         "Extracted spectrum rebinned into the wavelength bins, ADU per bin "
         "(wavelengths: bin_wavel_lo / bin_wavel_cen / bin_wavel_hi); NaN where a "
         "bin is not fully covered by columns"),
        (EXTRACTED_BINNED_ERROR_KEY, binned.get("error_adu"),
         "1-sigma on the binned extracted spectrum, ADU (column correlations "
         "neglected)"),
        (EXTRACTED_BINNED_ERROR_ANALYTIC_KEY, binned.get("error_analytic_adu"),
         "Analytic 1-sigma of the noise drawn, binned, ADU (a check; column "
         "correlations neglected)"),
    ):
        if spectrum is None:
            continue
        values = np.asarray(u.Quantity(spectrum, u.adu).to_value(u.adu))
        dset = ch_group.create_dataset(key, data=values)
        dset.attrs["unit"] = "adu"
        dset.attrs["description"] = description
        dset = e_group.create_dataset(key, data=values * gain)
        dset.attrs["unit"] = "electron"
        dset.attrs["description"] = description


@pipeline_stage(depends_on=("extract_spectra_from_readouts",))
def record_info_at_angle_and_qe(
    *,
    angle_deg: float,
    qe: float,
    output_channels: dict,
    save_dir: str,
    t_frame: u.Quantity,
    subsidiary_spectra_adu: dict,
    extracted_errors_adu: dict | None = None,
    extraction_method: str = "sharp_birchall",
    wavel_solution: WavelSolution | None = None,
    extracted_spectra_adu: dict | None = None,
    detector_effect_names: list | None = None,
) -> None:
    """
    Save one HDF5 file for this rotation angle and QE (any existing file is replaced)

    File structure::

        angle_{angle}_qe_{qe}.hdf5
          __extracted_qe_{qe}/
            dc_rates                    dark-current values (e-/pix/s), one per DC slice

            per-column geometry: one entry per extracted detector column (n_cols,)
            x_col_pix                   detector x of each column's centre (pix)
            center                      wavelength (um) at each column's centre
            lower_edge, upper_edge      wavelength (um) at each column's x edges
            width                       upper_edge - lower_edge (um)
            npix                        effective pixels per column (equal-variance
                                        weights)

            wavelength solution (bins kept for resampling downstream; not used by the
            per-column extraction):
            bin_wavel_lo, bin_wavel_cen, bin_wavel_hi
                                        (n_bins,) um, the solution's wavelength bins
            x_start_pix, x_end_pix      (n_bins,) detector x of each bin's start / end
                                        (continuous; column k spans k..k+1)
            wavel_per_column            (n_pix_x,) wavelength (um) at the centre of each
                                        detector column (x = k + 0.5); NaN off trace
                                        (these three only if the wavelength solution
                                        gives them)

            {channel}/{component}       (n_dc, n_readouts, n_cols) ADU per frame, per
                                        component (subsidiary spectra; each source,
                                        instrum_systematics and dark_current extracted
                                        from its own noiseless frame)
            {channel}/__error_total     (n_dc, n_readouts, n_cols) 1-sigma the
                                        extraction reports for the measured spectrum,
                                        ADU
            {channel}/__error_analytic  (n_dc, n_readouts, n_cols) analytic 1-sigma of
                                        the noise drawn (check), ADU
            {channel}/__vark_total      (n_dc, n_readouts, n_cols) Sharp & Birchall Eqn
                                        19 vark, ADU^2 (Sharp & Birchall only)
            {channel}/__extracted_adu   (n_dc, n_readouts, n_cols) the channel's one
                                        physical spectrum (extracted from the true
                                        readout: recorded, noisy), ADU per column
            {channel}/__extracted_binned_adu
                                        (n_dc, n_readouts, n_bins) the same, rebinned
                                        (flux-conserving) into the bins bin_wavel_*,
                                        ADU per bin; NaN for bins not fully covered
            {channel}/__extracted_binned_error_adu,
            {channel}/__extracted_binned_error_analytic_adu
                                        (n_dc, n_readouts, n_bins) its 1-sigma, and the
                                        analytic 1-sigma (check)
                                        (the __extracted* datasets only if
                                        extracted_spectra_adu is given)
            {channel}/__electrons/{component}
                                        (n_dc, n_readouts, n_cols) electrons per frame
                                        (= ADU per frame x the channel's gain)
            {channel}/__electrons/__error_total, __vark_total, __extracted*
                                        the same, in e- and e-^2
            {channel}/__electrons attrs: gain_e_per_adu
            attrs: angle_deg, qe, t_frame_s, gain_e_per_adu, n_readouts,
                extraction_method, sampling ("detector_column"), detector_effects
                (the effects that ran, in signal-chain order),
                wavel_solution_file (path of the wavelength-
                solution FITS used, "channel bin edges" if none was found, or
                "(none given)")
    """

    file_name_hdf5 = f"{save_dir}{format_angle_qe_hdf5_name(angle_deg, qe)}"
    angle_deg = canonical_angle_deg(angle_deg)
    qe = canonical_qe(qe)
    Path(file_name_hdf5).parent.mkdir(parents=True, exist_ok=True)

    _write_extracted_spectra(
        file_name_hdf5,
        angle_deg=angle_deg,
        qe=qe,
        output_channels=output_channels,
        t_frame=t_frame,
        subsidiary_spectra_adu=subsidiary_spectra_adu,
        extracted_errors_adu=extracted_errors_adu,
        extraction_method=extraction_method,
        wavel_solution=wavel_solution,
        extracted_spectra_adu=extracted_spectra_adu,
        detector_effect_names=detector_effect_names,
    )
    logger.info(
        "Recorded angle %s: extracted spectra in %s:%s",
        angle_deg,
        file_name_hdf5,
        _extracted_group_name(qe),
    )
