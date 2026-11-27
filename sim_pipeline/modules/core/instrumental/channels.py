"""Per-output-channel state (signals, detector, readouts, extracted spectra)."""

import matplotlib.pyplot as plt
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .detector import Detector

# short channel names used in FITS files (EXTNAMEs and CHANi header values)
FITS_CHANNEL_NAMES = {
    "output_1_bright": "CH1BR",
    "output_2_bright": "CH2BR",
    "output_3_dark": "CH3DK",
    "output_4_dark": "CH4DK",
}


@dataclass
class OutputChannel:
    """
    Holds signals as detected in each output channel
    name: name of the output channel
    snr: signal-to-noise ratio of the signal in the channel
    """

    name: str
    detector: Optional[Detector] = None
    astroph_signal: dict = field(
        default_factory=dict
    )  # astrophysical signals for this channel
    readout_frames: list = field(
        default_factory=list
    )  # DetectorFrames for each readout at this angle (written to FITS)
    subsidiary_spectra_adu: dict = field(
        default_factory=dict
        # per-component (per-source) ADU, shape (n_dc, n_readouts, n_cols) (one sample
        # per detector column on the trace), each extracted from its own noiseless
        # per-source frame of the FITS readouts (diagnostic; not what is measured)
    )
    # the channel's one physical extracted spectrum (from the true readout), in two
    # forms: {"per_column": {...}, "binned": {...}} (see
    # InstrumentDepTerms.extract_spectra_from_readouts)
    extracted_spectra_adu: dict = field(default_factory=dict)
    extracted_error_adu: Optional[np.ndarray] = (
        # 1-sigma on the extracted total, (n_dc, n_readouts, n_cols); None for box sum
        None
    )
    extracted_vark_adu2: Optional[np.ndarray] = (
        # Sharp & Birchall Eqn 19 vark, (n_dc, n_readouts, n_cols); None for box sum
        None
    )
    # detector x of the centre of each extracted column, (n_cols,) pix
    extracted_x_col_pix: Optional[np.ndarray] = None
    # effective pixels per extracted column (dark-current pedestal), (n_cols,)
    extracted_npix_eff: Optional[np.ndarray] = None
    # the extraction profile on this channel's cutout (see readouts.py)
    extraction_profile: Optional[dict] = None
    # simulator truth: {source: (n_readouts, n_cols) ADU per column, summed straight
    # down that source's noiseless per-source frame (no extraction)}
    sim_truth_adu: dict = field(default_factory=dict)
    # spectrum extracted from the true readout (all ADU contributions summed),
    # (n_dc, n_readouts, n_cols) ADU, or None
    extracted_readout_adu: Optional[np.ndarray] = None
    snr: Optional[float] = None
    spec_R: float | None = None  # spectral R
    angle_deg: float | None = None  # rotation angle of transmission screen
    bin_edges: np.ndarray | None = None  # wavelength bins
    bin_centers: np.ndarray | None = None  # wavelength bins
    bin_widths: np.ndarray | None = None  # wavelength bins
