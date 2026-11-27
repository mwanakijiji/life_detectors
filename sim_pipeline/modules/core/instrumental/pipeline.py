"""InstrumentDepTerms: instrument-side state and the per-angle pipeline stages."""

import matplotlib.pyplot as plt
import logging
import os
from typing import Dict, List

import astropy.units as u
import numpy as np

from ...utils.helpers.output_dirs import FYI, INTERMEDIATE, output_dir
from ...utils.types import ConfigLike
from ...viz.extraction import plot_extracted_spectra, plot_extraction_profile
from . import aperture, dispersion, effects, readouts, transmission
from .aperture import (
    BACKGROUND_REGISTRY,
    InstrumentBackground,
    _enabled_background_names,
)
from .channels import OutputChannel
from .readouts import write_extraction_profile_fits
from .effects import DetectorEffect, _config_get, build_detector_effects
from .wavel_solution import (
    WavelSolution,
    apply_wavel_solution,
    read_wavel_solution,
    wavel_solution_file_from_config,
)

logger = logging.getLogger(__name__)


class InstrumentDepTerms:
    # Provides the effects of the instrument (including astro flux passed through the
    # telescope aperture).
    # Holds the pipeline state; each stage method delegates to a module-level function.

    """Holds the instrument-side pipeline state (config, sources, output channels,
    detector effects, backgrounds); each stage method delegates to a module-level
    function so the stages can be tested and registered on their own.
    """

    def __init__(
        self,
        config: ConfigLike,
        sources_astroph: dict,
        sources_to_include: List[str],
    ) -> None:
        """
        Args:
            config: Configuration dictionary
            sources: Dictionary of sources of flux; {'wavel': <Quantity um>,
                'pre_screen_astro_flux_ph_sec_m2_um': <Quantity ph / (s um m2)>}
            sources_to_include: List of sources to actuallyinclude in the S/N
                calculation (and plots of incident fluxes)
        """

        self.config = config
        # all sources of astrophysical flux, as are incident on the instrument
        self.sources_astroph = sources_astroph
        self.sources_to_include = sources_to_include

        # initialize dict to carry propagated astrophysical terms (i.e., intensity
        # levels on the detector, after instrument effects)
        self.prop_dict = {}

        # set by the readout/extraction stages at each angle
        self.readouts_file_name: str | None = None
        self.extraction_method: str | None = None
        self.extracted_spectra_adu: dict = {}
        self.extracted_errors_adu: dict = {}
        # extracted spectra on the wavelength solution (see apply_wavel_solution)
        self.extracted_spectra_wavel: dict = {}

        # set once (before the angle loop) by define_dispersion
        self.dispersion_law: dispersion.DispersionLaw | None = None
        # read on the first extraction, then reused at every angle
        self.wavel_solution: WavelSolution | None = None

        # Optional detector systematics, applied in order to each readout's 2D frames
        self.detector_effects: List[DetectorEffect] = build_detector_effects(config)

        # Instrument optical backgrounds (post-aperture → detector)
        self.instrument_backgrounds: List[InstrumentBackground] = []
        self.background_source_names: List[str] = []
        for bg_name in _enabled_background_names(config):
            if bg_name not in BACKGROUND_REGISTRY:
                raise ValueError(
                    f"Instrument background {bg_name!r} not found in registry"
                )
            bg = BACKGROUND_REGISTRY[bg_name]()
            self.instrument_backgrounds.append(bg)
            self.background_source_names.append(bg.name)

        # initialize output channels
        self.output_channels: Dict[str, OutputChannel] = {
            name: OutputChannel(name=name)
            for name in [
                "output_1_bright",
                "output_2_bright",
                "output_3_dark",
                "output_4_dark",
            ]
        }

        # for each output channel, set the detection wavelength bins (same for all
        # channels for now)
        R = float(
            self.config["detector"]["spec_res"]
        )  # spectral resolution (lambda/del_lambda)
        # bins are spaced geometrically in wavelength space, with recurrence relation
        # lambda_i = lambda_{0} * (1 + 1/R)**i, keeping the bins that fit fully in
        # [lmin, lmax] (shared with the wavelength-solution file, so they agree)
        bin_edges = dispersion.wavel_bin_edges_from_config(self.config)
        bin_centers = np.sqrt(bin_edges[:-1] * bin_edges[1:])
        # wavelength bin widths (in wavelength units, not pixels)
        bin_widths = bin_edges[1:] - bin_edges[:-1]  # removed units for plotting
        for output_channel in self.output_channels.values():
            output_channel.spec_R = R
            output_channel.bin_edges = bin_edges
            output_channel.bin_centers = bin_centers
            output_channel.bin_widths = bin_widths

    def define_dispersion(self, plot: bool = False) -> None:
        """Stage (once, before the angle loop): build the dispersion law, write the
        wavelength solution, and set each channel's detector footprint; see
        dispersion.define_dispersion_on_detectors.
        """
        self.dispersion_law = dispersion.define_dispersion_on_detectors(
            self.config, self.output_channels, plot=plot
        )

    def generate_instrument_transmission(
        self,
        wavel_m: float = 11e-6,
        override_stellar_mask: bool = False,
        normalize: bool = True,
        plot: bool = False,
        angle_deg: float = 0,
    ) -> np.ndarray:
        """Transmission screens for each output, shape (6, n_pix, n_pix); see
        transmission.generate_instrument_transmission.
        """
        return transmission.generate_instrument_transmission(
            self.config,
            wavel_m=wavel_m,
            override_stellar_mask=override_stellar_mask,
            normalize=normalize,
            plot=plot,
            angle_deg=angle_deg,
        )

    def pass_through_transmission_screens(
        self,
        fyi_angle: float,
        source_dict_pre_screen: dict,
        transmission_screens: np.ndarray,
        plot: bool = False,
        keep_sky_cubes: bool = True,
    ) -> np.ndarray:
        """Apply the transmission screens to the sky scene (updates sources_astroph
        in place); see transmission.pass_through_transmission_screens (with
        keep_sky_cubes=False the post-screen cubes are stored sky-summed, shape
        (n_wavel, 1, 1)).
        """
        return transmission.pass_through_transmission_screens(
            self.config,
            self.sources_astroph,
            self.sources_to_include,
            fyi_angle=fyi_angle,
            source_dict_pre_screen=source_dict_pre_screen,
            transmission_screens=transmission_screens,
            plot=plot,
            keep_sky_cubes=keep_sky_cubes,
        )

    def pass_through_aperture(self, plot: bool = False) -> None:
        """Stage: pass the screened sources through the telescope aperture."""
        aperture.pass_through_aperture(
            self.config,
            self.sources_astroph,
            self.sources_to_include,
            self.prop_dict,
            plot=plot,
        )

    def pass_from_aperture_to_detector(self, plot: bool = False) -> None:
        """Stage: add instrument backgrounds to the post-aperture beam."""
        aperture.pass_from_aperture_to_detector(
            self.config,
            self.prop_dict,
            self.output_channels,
            self.instrument_backgrounds,
            plot=plot,
        )

    def disperse_astro_signals(self, plot: bool = False) -> None:
        """Stage: disperse the post-aperture signals onto each channel's detector
        (needs define_dispersion to have run)."""
        dispersion.disperse_astro_signals(
            self.config,
            self.prop_dict,
            self.output_channels,
            source_names=list(self.sources_astroph.keys()),
            sources_to_include=self.sources_to_include,
            background_source_names=self.background_source_names,
            plot=plot,
        )

    def expose_plus_detector_effects(self) -> None:
        """Stage: expose each readout and apply the enabled detector effects."""
        effects.expose_plus_detector_effects(
            self.output_channels,
            self.detector_effects,
            t_frame=float(self.config["observation"]["t_int_frame"]) * u.second,
            n_readouts=int(self.config["observation"]["N_int_per_angle"]),
        )

    def write_detector_readouts(
        self, file_name: str, header_cards: dict | None = None, cutout: bool = True
    ) -> str:
        """Stage: write the readout frames to FITS (cutout
        by default); returns the path.
        """
        written = readouts.write_detector_readouts(
            self.output_channels,
            file_name,
            t_frame=float(self.config["observation"]["t_int_frame"]) * u.second,
            header_cards=header_cards,
            cutout=cutout,
        )
        # extraction reads the cutout file; a full-frame write is only an example
        if cutout:
            self.readouts_file_name = written
        return written

    def load_wavel_solution(self) -> WavelSolution:
        """
        Read the wavelength solution once ([extraction] file_name_wavel_solution_read,
        else file_name_wavel_solution_write) and cache it on self.wavel_solution.

        Falls back (with a warning) to the channels' own bin edges if no file is
        configured or the file does not exist; the bins' detector x positions and the
        per-column wavelengths then come from the dispersion law, if
        define_dispersion has run.
        """
        if self.wavel_solution is not None:
            return self.wavel_solution

        file_name = wavel_solution_file_from_config(self.config)
        ref_channel = next(iter(self.output_channels.values()))
        if file_name is not None and os.path.exists(file_name):
            solution = read_wavel_solution(file_name)
            if ref_channel.bin_centers is not None and (
                len(ref_channel.bin_centers) != solution.n_bins
                or not u.allclose(ref_channel.bin_centers, solution.wavel_cen)
            ):
                logger.warning(
                    "Wavelength solution %s (%d bins) differs from the channels' "
                    "wavelength bins (%d); using the file",
                    file_name,
                    solution.n_bins,
                    len(ref_channel.bin_centers),
                )
        else:
            logger.warning(
                "Wavelength solution file %s not found; using the channels' "
                "wavelength bins instead",
                file_name if file_name is not None else "(not configured)",
            )
            x_edges = None
            wavel_col = None
            if self.dispersion_law is not None:
                law = self.dispersion_law
                x_edges = law.starting_pixel[1] + law.pix_per_wavel_bin * np.arange(
                    len(ref_channel.bin_edges)
                )
                if ref_channel.detector is not None:
                    # wavelength at each detector column centre (x = k + 0.5)
                    column_centers = np.arange(ref_channel.detector.n_pix_x) + 0.5
                    wavel_col = (
                        law.wavel_at_x(column_centers, ref_channel.bin_edges) * u.um
                    )
            solution = WavelSolution.from_bin_edges(
                ref_channel.bin_edges,
                source="channel bin edges",
                x_edges=x_edges,
                wavel_col=wavel_col,
            )
        self.wavel_solution = solution
        return solution

    def extract_spectra_from_readouts(self, plot: bool = False) -> None:
        """
        Stage: extract spectra from the readout FITS with the configured method, then
        put them on the wavelength solution (self.extracted_spectra_wavel; see
        wavel_solution.apply_wavel_solution).

        With plot=True, writes fyi_plots/extracted_spectra_angle_<angle>.png (one
        panel per channel; first readout and first dark-current value; wavelength on
        the bottom axis, detector pixel column on the top axis).
        """
        method = str(
            _config_get(self.config, "extraction", "method", "sharp_birchall")
        ).strip()
        ref_detector = next(iter(self.output_channels.values())).detector
        dc_rates = ref_detector.dark_current_rate_e_pix_sec.to_value(
            u.electron / (u.pix * u.second)
        )
        # extraction profile (extended Gaussian across the trace)
        profile_center_y = _config_get(
            self.config, "extraction", "profile_center_y_pix"
        )
        profile_sigma_y = _config_get(self.config, "extraction", "profile_sigma_y_pix")
        if profile_center_y is None or profile_sigma_y is None:
            raise KeyError(
                "[extraction] profile_center_y_pix and profile_sigma_y_pix must be set "
                "(the Gaussian extraction profile across the trace)"
            )
        box_half_height = float(
            _config_get(self.config, "extraction", "box_half_height_pix", 1.0)
        )
        # the per-column wavelengths are needed to know which columns are on the trace
        solution = self.load_wavel_solution()
        self.extracted_spectra_adu = readouts.extract_spectra_from_readouts(
            self.output_channels,
            self.readouts_file_name,
            wavel_solution=solution,
            profile_center_y=float(profile_center_y),
            profile_sigma_y=float(profile_sigma_y),
            box_half_height=box_half_height,
            method=method,
            t_frame=float(self.config["observation"]["t_int_frame"]) * u.second,
            dc_rates=dc_rates,
        )
        self.extraction_method = method
        self.extracted_errors_adu = {
            name: {
                "error": ch.extracted_error_adu,
                "vark": ch.extracted_vark_adu2,
            }
            for name, ch in self.output_channels.items()
            if ch.extracted_error_adu is not None
        }

        # attach the wavelength solution to the extracted spectra (per column)
        self.extracted_spectra_wavel = apply_wavel_solution(
            self.extracted_spectra_adu,
            solution,
            self.extracted_errors_adu,
            x_col_pix={
                name: ch.extracted_x_col_pix for name, ch in self.output_channels.items()
            },
        )

        if plot:  # pragma: no cover
            angle_deg = next(iter(self.output_channels.values())).angle_deg
            angle_tag = f"_angle_{angle_deg:06.2f}" if angle_deg is not None else ""
            # the extraction profile (the same at every angle): FITS + plot, once
            ref_channel = next(iter(self.output_channels.values()))
            profile_fits = output_dir(self.config, INTERMEDIATE) + "extraction_profile.fits"
            if not os.path.exists(profile_fits):
                write_extraction_profile_fits(
                    ref_channel.extraction_profile,
                    profile_fits,
                    x_col_pix=ref_channel.extracted_x_col_pix,
                    npix_eff=ref_channel.extracted_npix_eff,
                )
                plot_extraction_profile(
                    ref_channel.extraction_profile,
                    output_dir(self.config, FYI) + "extraction_profile.png",
                )
            plot_extracted_spectra(
                self.extracted_spectra_wavel,
                self.config,
                output_dir(self.config, FYI) + f"extracted_spectra{angle_tag}.png",
                dc_rates=dc_rates,
                angle_deg=angle_deg,
                extraction_method=method,
            )
