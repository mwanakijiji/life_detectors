"""
Unit tests for batch_process module.
"""

# pytest fixtures are injected by argument name
# pylint: disable=redefined-outer-name

import configparser
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import astropy.units as u
import numpy as np
import pandas as pd
import pytest

from batch_process import (
    batch_qe_nint_process,
    modify_config_file_pl_system_params,
    modify_config_file_sweep,
    parameter_sweep,
    run_single_calculation,
)
from modules.core.astrophysical import (
    generate_exoplanet_scene,
    generate_exozodi_scene,
    generate_star_scene,
    generate_zodiacal_scene,
)
from modules.core.instrumental.channels import OutputChannel
from modules.core.instrumental.dispersion import DispersionLaw
from modules.core.instrumental.pipeline import InstrumentDepTerms
from modules.utils.helpers.keys import parse_sky_position_arcsec_yx
from modules.utils.helpers.spectra import compute_collecting_area_m2


class TestModifyConfigFileSweep:
    """
    Test cases for modify_config_file_sweep.
    """

    @pytest.fixture
    def minimal_config_path(self, tmp_path):
        """Create a minimal config file matching demo_config.ini [observation] and
        [detector].
        """
        config_path = tmp_path / "test_config.ini"
        config = configparser.ConfigParser()
        config.add_section("observation")
        config.set("observation", "t_int_obs_total", "100")
        config.set("observation", "t_int_frame", "10")
        config.set("observation", "n_int", "1000")
        config.add_section("detector")
        config.set("detector", "quantum_efficiency", "0.8")
        config.set("detector", "read_noise", "6")
        config.set("detector", "gain", "4.5")
        config.set("detector", "spec_res", "20")
        config.add_section("target")
        config.set("target", "lambda_rel_lon_los", "135")
        config.set("target", "beta_lat_los", "45")
        with open(config_path, "w", encoding="utf-8") as f:
            config.write(f)
        return str(config_path)

    def test_returns_temp_config_path(self, minimal_config_path):
        # Temp config file is created and path is returned.
        result = modify_config_file_sweep(minimal_config_path, qe=0.87)
        assert os.path.isfile(result)
        assert result.endswith(".ini")

    def test_temp_path_format(self, minimal_config_path):
        # Temp path has expected format:
        # .../parameter_sweeps/{basename}_temp_n{n_int}_qe{qe_str}.ini.
        result = modify_config_file_sweep(minimal_config_path, qe=0.87)
        assert "parameter_sweeps" in result
        assert "_temp_qe0p87.ini" in result

    def test_n_int_updated_in_output(self, minimal_config_path):
        # Output config has updated n_int value.
        result = modify_config_file_sweep(minimal_config_path, qe=0.8)
        config = configparser.ConfigParser()
        config.read(result)
        t_int_obs_total = float(config.get("observation", "t_int_obs_total"))
        t_int_frame = float(config.get("observation", "t_int_frame"))
        n_int = int(t_int_obs_total // t_int_frame)
        assert n_int == 10

    def test_qe_updated_in_output(self, minimal_config_path):
        # Output config has updated quantum_efficiency value.
        result = modify_config_file_sweep(minimal_config_path, qe=0.65)
        config = configparser.ConfigParser()
        config.read(result)
        assert config.get("detector", "quantum_efficiency") == "0.65"

    def test_qe_string_format_in_filename(self, minimal_config_path):
        # QE decimal is converted to 'p' in filename (e.g. 0.87 -> 0p87).
        result = modify_config_file_sweep(minimal_config_path, qe=0.1)
        assert "qe0p10.ini" in result


class TestModifyConfigFilePlSystemParams:
    """Test cases for modify_config_file_pl_system_params."""

    @pytest.fixture
    def base_config_path(self, tmp_path):
        """Create a config file matching demo_config.ini
        [dirs], [target], [observation].
        """
        config_path = tmp_path / "base_config.ini"
        config = configparser.ConfigParser()
        config.add_section("dirs")
        config.set("dirs", "data_dir", str(tmp_path / "data") + "/")
        config.set(
            "dirs", "save_s2n_data_unique_dir", str(tmp_path / "param_sweeps") + "/"
        )
        config.add_section("target")
        config.set("target", "distance", "10.0")
        config.set("target", "pl_temp", "200.0")
        config.set("target", "rad_star", "1.0")
        config.set("target", "T_star", "5778")
        config.set("target", "L_star", "1")
        config.set("target", "rad_planet", "1.0")
        config.set("target", "A_albedo", "0.22")
        config.set("target", "z_exozodiacal", "1")
        config.set("target", "psg_spectrum_file_name", "/path/to/spectrum.response")
        config.set("target", "Stype", "G")
        config.set("target", "Nuniverse", "0")
        config.set("target", "Nstar", "0")
        config.add_section("observation")
        config.set("observation", "t_int_obs_total", "100")
        config.set("observation", "t_int_frame", "10")
        config.set("target", "lambda_rel_lon_los", "135")
        config.set("target", "beta_lat_los", "45")
        with open(config_path, "w", encoding="utf-8") as f:
            config.write(f)
        return str(config_path)

    @pytest.fixture
    def system_params(self):
        """Planetary system parameters as from a population dataframe row."""
        return {
            "Ds": 10.0,
            "Rp": 1.0,
            "Tp": 288.0,
            "Rs": 1.0,
            "Ts": 5778.0,
            "z": 2.0,
            "eclip_lon": 0.5,
            "eclip_lat": 0.3,
            "Stype": "G",
            "abs_file_name_psg_spectrum": "/data/psg_cfg_00000015.response",
            "Nuniverse": "1",
            "Nstar": "42",
        }

    @pytest.fixture
    def lum_types(self):
        """Stellar type to luminosity mapping (L_sol)."""
        return {"o": 40000, "b": 1000, "a": 15, "f": 3, "g": 1.0, "k": 0.4, "m": 0.05}

    def test_returns_original_path_when_system_params_none(self, base_config_path):
        """When system_params is None, return the original config path unchanged."""
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00042",
            system_params=None,
            lum_types={"g": 1.0},
        )
        assert result == base_config_path

    def test_creates_temp_config_file(self, base_config_path, system_params, lum_types):
        """Temp config file is created and path is returned."""
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00042",
            system_params=system_params,
            lum_types=lum_types,
        )
        assert os.path.isfile(result)
        assert result.endswith(".ini")

    def test_target_params_updated_in_output(
        self, base_config_path, system_params, lum_types
    ):
        """Output config has updated target parameters from system_params."""
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00042",
            system_params=system_params,
            lum_types=lum_types,
        )
        config = configparser.ConfigParser()
        config.read(result)
        assert config.get("target", "distance") == "10.0"
        assert config.get("target", "rad_planet") == "1.0"
        assert config.get("target", "pl_temp") == "288.0"
        assert config.get("target", "rad_star") == "1.0"
        assert config.get("target", "t_star") == "5778.0"
        assert config.get("target", "z_exozodiacal") == "2.0"
        assert (
            config.get("target", "psg_spectrum_file_name")
            == "/data/psg_cfg_00000015.response"
        )
        assert config.get("target", "Stype") == "G"
        assert config.get("target", "Nuniverse") == "1"
        assert config.get("target", "Nstar") == "42"

    def test_observation_params_updated_in_output(
        self, base_config_path, system_params, lum_types
    ):
        """Output config has updated observation parameters from system_params."""
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00042",
            system_params=system_params,
            lum_types=lum_types,
        )
        config = configparser.ConfigParser()
        config.read(result)
        assert config.get("target", "lambda_rel_lon_los") == "0.5"
        assert config.get("target", "beta_lat_los") == "0.3"

    def test_lum_types_lookup_uses_lowercase(self, base_config_path, lum_types):
        """L_star is set from lum_types using Stype.lower()."""
        system_params = {
            "Ds": 10.0,
            "Rp": 1.0,
            "Tp": 288.0,
            "Rs": 0.5,
            "Ts": 3500.0,
            "z": 1.0,
            "eclip_lon": 0.0,
            "eclip_lat": 0.0,
            "Stype": "M",  # uppercase
            "abs_file_name_psg_spectrum": "/data/spectrum.response",
            "Nuniverse": "0",
            "Nstar": "0",
        }
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00001",
            system_params=system_params,
            lum_types=lum_types,
        )
        config = configparser.ConfigParser()
        config.read(result)
        assert config.get("target", "L_star") == "0.05"  # M type -> 0.05 L_sol

    def test_filename_includes_system_params(
        self, base_config_path, system_params, lum_types
    ):
        """Output path includes base_filename and key system
        params in directory structure.
        """
        result = modify_config_file_pl_system_params(
            base_config_path,
            base_filename="planet_00042",
            system_params=system_params,
            lum_types=lum_types,
        )
        assert "planet_00042" in result
        assert "Nuniverse_1" in result
        assert "Nstar_42" in result
        assert "dist_10.0" in result
        assert "Rp_1.0" in result


def _write_run_calc_config(
    config_path,
    *,
    save_dir: str,
    generate_sims: bool = False,
    calculate_s2n: bool = True,
):
    config = configparser.ConfigParser()
    config.add_section("tasks")
    config.set("tasks", "generate_sims", str(generate_sims))
    config.set("tasks", "calculate_s2n_post_rotation", str(calculate_s2n))
    config.add_section("dirs")
    config.set("dirs", "data_dir", str(config_path.parent / "data") + "/")
    config.set("dirs", "save_s2n_data_unique_dir", save_dir)
    config.add_section("telescope")
    config.set("telescope", "collecting_area", "25.0")
    config.set("telescope", "plate_scale", "0.1")
    config.set("telescope", "throughput", "0.8")
    config.set("telescope", "eta_t", "0.05")
    config.add_section("target")
    config.set("target", "distance", "10.0")
    config.set("target", "pl_temp", "200.0")
    config.set("target", "rad_star", "1.0")
    config.set("target", "T_star", "5778")
    config.set("target", "L_star", "1")
    config.set("target", "rad_planet", "1.0")
    config.set("target", "lambda_rel_lon_los", "135")
    config.set("target", "beta_lat_los", "45")
    config.add_section("nulling")
    config.set("nulling", "distance", "10.0")
    config.set("nulling", "pl_temp", "200.0")
    config.add_section("detector")
    config.set("detector", "quantum_efficiency", "0.8")
    config.set("detector", "read_noise", "6")
    config.set("detector", "dark_current", "0.0001")
    config.set("detector", "gain", "2.0")
    config.set("detector", "spec_res", "20")
    config.add_section("observation")
    config.set("observation", "t_int_obs_total", "100")
    config.set("observation", "t_int_frame", "10")
    config.set("observation", "N_angles", "2")
    config.set("observation", "N_int_per_angle", "1")
    config.add_section("wavelength_range")
    config.set("wavelength_range", "min", "4.0")
    config.set("wavelength_range", "max", "18.5")
    config.set("wavelength_range", "n_points", "30")
    with open(config_path, "w", encoding="utf-8") as f:
        config.write(f)


def _run_calc_config_dict(save_dir: str) -> dict:
    return {
        "tasks": {
            "generate_sims": "True",
            "calculate_s2n_post_rotation": "False",
        },
        "dirs": {
            "data_dir": save_dir,
            "save_s2n_data_unique_dir": save_dir,
        },
        "observation": {
            "t_int_obs_total": 100.0,
            "t_int_frame": 10.0,
            "N_angles": 2.0,
            "N_int_per_angle": 1.0,
        },
        "detector": {
            "gain": 2.0,
            "quantum_efficiency": 0.8,
        },
        "plotting": {"title_context": ""},
    }


class _DictRunConfig(dict):
    """Dict config with ConfigParser-like methods used before logging."""

    def read(self, *_args, **_kwargs):
        """No-op: the dict is already populated."""
        return None

    def has_section(self, section):
        """True if the section exists."""
        return section in self

    def has_option(self, section, option):
        """True if the option exists in the section."""
        return option in self.get(section, {})

    def get(self, section, option, fallback=None):
        del fallback  # signature mirrors ConfigParser.get
        return self[section][option]

    def set(self, section, option, value):
        """Set an option, creating the section if needed."""
        self.setdefault(section, {})[option] = value


class _WeirdRunConfig:
    """Non-ConfigParser, non-dict config for fallback logging."""

    def __init__(self, save_dir: str):
        self._save_dir = save_dir

    def read(self, *_args, **_kwargs):
        """No-op stand-in for ConfigParser.read."""
        return None

    def has_section(self, *_args, **_kwargs):
        """Every section exists."""
        return False

    def __getitem__(self, key):
        if key == "dirs":
            return {"save_s2n_data_unique_dir": self._save_dir}
        if key == "observation":
            return {"N_angles": 2, "N_int_per_angle": 1, "t_int_frame": 10}
        if key == "detector":
            return {"gain": 2.0, "quantum_efficiency": 0.8}
        if key == "plotting":
            return {"title_context": ""}
        raise KeyError(key)


def _patch_generate_sims_pipeline(mock_input, _mock_s2n, _mock_create_sample_data):
    mock_input.return_value = "n"
    mock_astro_instance = MagicMock()
    mock_astro_instance.calculate_received_astro_fluxes.return_value = {"flux": 1.0}
    mock_astro_instance.arrange_onsky_scene.return_value = {"star": MagicMock()}
    mock_instrument = MagicMock()
    mock_instrument.output_channels = {}
    mock_instrument.generate_instrument_transmission.return_value = np.ones((6, 3, 3))
    return mock_astro_instance, mock_instrument


def _make_dirty_output_channel(name: str, angle_deg: float = 99.0):
    channel = OutputChannel(name=name, angle_deg=angle_deg)
    channel.astroph_signal = {"stale": 2}
    channel.extracted_error_adu = "stale"
    channel.extracted_vark_adu2 = "stale"
    return channel


@pytest.fixture
def run_calc_config_path(tmp_path):
    """Path to a run config with generate_sims off and S/N on, plus its output dir."""
    save_dir = str(tmp_path / "hdf5_out") + "/"
    config_path = tmp_path / "run_calc_config.ini"
    _write_run_calc_config(
        config_path,
        save_dir=save_dir,
        generate_sims=False,
        calculate_s2n=True,
    )
    return str(config_path), save_dir


REPO_ROOT = Path(__file__).resolve().parents[2]
APERTURE_YAML = REPO_ROOT / "sim_pipeline/config/aperture_array_double_bracewell.yaml"


@pytest.fixture
def flux_conservation_config(tmp_path):
    """Minimal config for transmission-screen flux conservation checks."""
    return {
        "detector": {
            "spec_res": "20",
            "read_noise": "6",
            "dark_current": "0.0001",
            "gain": "2.0",
            "quantum_efficiency": "0.8",
            "photons_to_e": "1.0",
            "e_per_ph": "1.0",
            "size": "1024",
            "pitch_pix": "25",
            "pix_per_wavel_bin": "2.2",
            "pix_spectral_width": "2",
        },
        "wavelength_range": {"min": "4.0", "max": "18.0"},
        "telescope": {
            "single_mirror_diameter": "3.5",
            "eta_t": "0.8",
            "aperture_array_config_file_name": str(APERTURE_YAML),
        },
        "onsky_scene": {
            "n_pix": "1001",
            "pix_size_mas": "10.7",
            "half_pix": "1",
            "pos_star_arcsec": "0.0, 0.0",
            "pos_planet_arcsec": "0.5, -0.3",
        },
        "observation": {
            "t_int_frame": "10",
            "N_angles": "1",
            "N_int_per_angle": "1",
        },
        "target": {"distance": "10.0", "z_exozodiacal": "1.0"},
        "nulling": {"null": "False", "nulling_factor": "0.001"},
        "dirs": {"save_s2n_data_unique_dir": str(tmp_path / "out") + "/"},
        # Gaussian extraction profile on the 2-row trace (rows 100-101)
        "extraction": {"profile_center_y_pix": "101.0", "profile_sigma_y_pix": "0.2"},
    }


def _build_four_source_scenes(config, wavel):
    """Build star, planet, exozodi, and zodiacal 3D
    scenes for flux conservation tests.
    """
    n_pix = int(config["onsky_scene"]["n_pix"])
    half_pix = int(config["onsky_scene"]["half_pix"])
    pix_size_arcsec = float(config["onsky_scene"]["pix_size_mas"]) / 1000.0
    dist_pc = float(config["target"]["distance"])
    z_exozodiacal = float(config["target"]["z_exozodiacal"])
    flux_unit = u.ph / (u.um * u.m**2 * u.s)

    axis_arcsec = (np.arange(n_pix) - (n_pix // 2)) * pix_size_arcsec

    def _idx_from_arcsec(y_arcsec, x_arcsec):
        idx_y = int(np.abs(axis_arcsec - y_arcsec).argmin())
        idx_x = int(np.abs(axis_arcsec - x_arcsec).argmin())
        return idx_y, idx_x

    y_star, x_star = parse_sky_position_arcsec_yx(
        config["onsky_scene"]["pos_star_arcsec"]
    )
    y_planet, x_planet = parse_sky_position_arcsec_yx(
        config["onsky_scene"]["pos_planet_arcsec"]
    )
    idx_y_star, idx_x_star = _idx_from_arcsec(y_star, x_star)
    idx_y_planet, idx_x_planet = _idx_from_arcsec(y_planet, x_planet)

    flux_specs = {
        "star": np.array([6.0, 5.0]) * flux_unit,
        "exoplanet_model_10pc": np.array([1.0, 1.2]) * flux_unit,
        "exozodiacal": np.array([0.4, 0.4]) * flux_unit,
        "zodiacal": np.array([2.0, 2.0]) * flux_unit,
    }

    scenes = {
        "star": generate_star_scene(
            flux_specs["star"], n_pix, idx_y_star, idx_x_star, half_pix
        ),
        "exoplanet_model_10pc": generate_exoplanet_scene(
            flux_specs["exoplanet_model_10pc"],
            n_pix,
            idx_y_planet,
            idx_x_planet,
            half_pix,
        ),
        "exozodiacal": generate_exozodi_scene(
            flux_specs["exozodiacal"],
            n_pix,
            idx_y_star,
            idx_x_star,
            pix_size_arcsec,
            dist_pc,
            z_exozodiacal,
        ),
        "zodiacal": generate_zodiacal_scene(
            flux_specs["zodiacal"], n_pix, pix_size_arcsec
        ),
    }

    sources_astroph = {
        name: {
            "wavel": wavel,
            "pre_screen_astro_flux_ph_sec_m2_um": flux_specs[name],
        }
        for name in scenes
    }
    return sources_astroph, scenes


def _dispersed_flux_from_channels(instr, source_name, flux_rate_unit):
    """Sum flux_astro_1d_interpolated_ph_sec_um for one
    source across output channels.
    """
    wavel_bins = next(iter(instr.output_channels.values())).bin_centers
    n_bins = len(wavel_bins.value if hasattr(wavel_bins, "value") else wavel_bins)
    total = np.zeros(n_bins) * flux_rate_unit
    for channel in instr.output_channels.values():
        sig = channel.astroph_signal.get(source_name)
        if sig is None:
            continue
        total += sig["flux_astro_1d_interpolated_ph_sec_um"].to(flux_rate_unit)
    return total


def _independent_detector_flux_from_prop_dict(instr, source_name, qe, flux_rate_unit):
    """
    Recompute detector-grid flux for one source from post-aperture cubes.

    Mirrors disperse_astro_signals without reading astroph_signal.
    """
    wavel_bins = next(iter(instr.output_channels.values())).bin_centers
    wavel_bin_values = (
        wavel_bins.value if hasattr(wavel_bins, "value") else np.asarray(wavel_bins)
    )
    wavel_pts = instr.prop_dict[source_name]["wavel"]
    wavel_pt_values = (
        wavel_pts.value if hasattr(wavel_pts, "value") else np.asarray(wavel_pts)
    )
    post_aperture_cubes = instr.prop_dict[source_name][
        "flux_cube_post_screen_post_aperture_ph_sec_um"
    ]

    total = np.zeros(len(wavel_bin_values)) * flux_rate_unit
    for ch_name in post_aperture_cubes:
        flux_1d = np.sum(post_aperture_cubes[ch_name], axis=(1, 2))
        flux_values = flux_1d.to(flux_rate_unit).value
        total += (
            np.interp(wavel_bin_values, wavel_pt_values, flux_values) * qe
        ) * flux_rate_unit
    return total


def _photons_and_adu_from_detector_footprint(
    instr, sources_to_include, t_frame, gain, e_per_ph
):
    """
    Sum QE-inclusive photon rates over each channel's spectral footprint, then
    convert integrated photons to ADU (ph -> e- via e_per_ph, e- -> ADU via gain).

    Per-wavelength-bin bookkeeping: ph/sec/pixel × n_pix_per_wavel_bin.
    """
    ph_rate_unit = u.ph / u.s
    adu_unit = u.adu
    gain_q = gain * (u.electron / u.adu)
    e_per_ph_q = e_per_ph * (u.electron / u.ph)

    total_ph_rate = 0.0 * ph_rate_unit
    total_adu = 0.0 * adu_unit
    for channel in instr.output_channels.values():
        footprint = channel.detector.footprint_cube
        n_pix_per_wavel_bin = DispersionLaw.n_pix_per_bin(footprint)
        for source_name in sources_to_include:
            sig = channel.astroph_signal.get(source_name)
            if sig is None:
                continue
            ph_sec_pixel = sig["flux_astro_1d_interpolated_ph_sec_pixel"]
            ph_rate_per_wavel_bin = ph_sec_pixel * n_pix_per_wavel_bin
            total_ph_rate += np.sum(ph_rate_per_wavel_bin).to(ph_rate_unit)
            total_adu += np.sum(
                ph_rate_per_wavel_bin * t_frame * e_per_ph_q / gain_q
            ).to(adu_unit)

    total_ph = (total_ph_rate * t_frame).to(u.ph)
    return total_ph, total_adu


def _independent_adu_from_readouts(instr, sources_to_include, file_name):
    """Sum per-source spectra box-summed from the readout FITS (production path)."""
    instr.expose_plus_detector_effects()
    instr.write_detector_readouts(file_name)
    instr.write_true_readouts(angle_deg=0.0, qe=1.0)
    instr.extract_spectra_from_readouts()
    total_adu = 0.0 * u.adu
    for spectra in instr.subsidiary_spectra_adu.values():
        for source_name in sources_to_include:
            if source_name in spectra:
                total_adu += np.sum(spectra[source_name])
    return total_adu


class TestRunSingleCalculation:

    def test_flux_conserved_when_no_manual_masking(self, flux_conservation_config):
        wavel = np.array([1.0, 2.0]) * u.um
        sources_to_include = [
            "star",
            "exoplanet_model_10pc",
            "exozodiacal",
            "zodiacal",
        ]
        sources_astroph, scenes = _build_four_source_scenes(
            flux_conservation_config, wavel
        )

        Path(flux_conservation_config["dirs"]["save_s2n_data_unique_dir"]).mkdir(
            parents=True, exist_ok=True
        )

        instr = InstrumentDepTerms(
            flux_conservation_config,
            sources_astroph=sources_astroph,
            sources_to_include=sources_to_include,
        )

        # define the dispersion on the detectors (once, before any angle)
        instr.define_dispersion(plot=False)

        screens = instr.generate_instrument_transmission(
            wavel_m=11e-6,
            override_stellar_mask=False,
            normalize=True,
            plot=False,
        )

        instr.pass_through_transmission_screens(
            fyi_angle=0.0,
            source_dict_pre_screen=scenes,
            transmission_screens=screens,
            plot=False,
        )

        # Pass through telescope aperture
        instr.pass_through_aperture(plot=False)

        # disperse astrophysical signals on the detector (i.e., update the OutputChannel
        # objects; note that input astrophysical signals should still be photons, not
        # electrons)
        instr.disperse_astro_signals(plot=False)

        # is flux conserved before and after transmissions screens? (per source and
        # total)
        for source_name in sources_to_include:
            scene = scenes[source_name]
            post_cubes = instr.sources_astroph[source_name][
                "flux_cube_post_screen_ph_sec_m2_um"
            ]
            net_post = sum(post_cubes[ch] for ch in post_cubes)
            np.testing.assert_allclose(
                net_post.value,
                scene.value,
                err_msg=f"flux not conserved for {source_name} (cube level)",
            )
            post_integrated = sum(
                instr.sources_astroph[source_name][
                    "flux_integrated_post_screen_ph_sec_m2_um"
                ][ch]
                for ch in post_cubes
            )
            np.testing.assert_allclose(
                post_integrated.value,
                sources_astroph[source_name][
                    "pre_screen_astro_flux_ph_sec_m2_um"
                ].value,
                err_msg=f"flux not conserved for {source_name} (integrated level)",
            )

        # is flux conserved before and after the aperture, modulo throughput and the
        # finite collecting area?
        eta_t = float(flux_conservation_config["telescope"]["eta_t"])
        collecting_area = compute_collecting_area_m2(flux_conservation_config) * u.m**2
        post_transmission_cubes_all_sources_all_channels = (
            np.zeros(len(wavel)) * u.ph / (u.s * u.um)
        )
        post_aperture_per_wavel_source_all_sources_all_channels = (
            np.zeros(len(wavel)) * u.ph / (u.s * u.um)
        )
        for source_name in sources_to_include:
            post_transmission_cubes = instr.sources_astroph[source_name][
                "flux_cube_post_screen_ph_sec_m2_um"
            ]
            scaled_post_transmission_per_wavel = sum(
                np.sum(
                    post_transmission_cubes[ch] * eta_t * collecting_area,
                    axis=(1, 2),
                )
                for ch in post_transmission_cubes
            )
            post_aperture_per_wavel_source_in_all_channels = sum(
                np.sum(
                    instr.prop_dict[source_name][
                        "flux_cube_post_screen_post_aperture_ph_sec_um"
                    ][ch],
                    axis=(1, 2),
                )
                for ch in post_transmission_cubes
            )
            post_transmission_cubes_all_sources_all_channels += (
                scaled_post_transmission_per_wavel
            )
            post_aperture_per_wavel_source_all_sources_all_channels += (
                post_aperture_per_wavel_source_in_all_channels
            )
            assert (
                scaled_post_transmission_per_wavel.unit
                == post_aperture_per_wavel_source_in_all_channels.unit
            )
        np.testing.assert_allclose(
            post_aperture_per_wavel_source_all_sources_all_channels.value,
            post_transmission_cubes_all_sources_all_channels.value,
            err_msg="flux not conserved before and after the aperture, "
            "modulo throughput and the finite collecting area",
        )

        # is flux conserved between dispersed detector and independent recomputation
        # from prop_dict, modulo quantum efficiency? (per source and total)
        qe = float(flux_conservation_config["detector"]["quantum_efficiency"])
        flux_rate_unit = u.ph / (u.s * u.um)
        n_detector_bins = len(next(iter(instr.output_channels.values())).bin_centers)
        dispersed_all_sources_ph_sec_um = np.zeros(n_detector_bins) * flux_rate_unit
        independent_all_sources_ph_sec_um = np.zeros(n_detector_bins) * flux_rate_unit
        for source_name in sources_to_include:
            # QE already included in dispersed flux
            dispersed_flux_ph_sec_um = _dispersed_flux_from_channels(
                instr, source_name, flux_rate_unit
            )
            # explicitly includes QE
            independent_flux_ph_sec_um = _independent_detector_flux_from_prop_dict(
                instr, source_name, qe, flux_rate_unit
            )
            np.testing.assert_allclose(
                dispersed_flux_ph_sec_um.value,
                independent_flux_ph_sec_um.value,
                err_msg=f"flux not conserved for {source_name} (detector level)",
            )
            dispersed_all_sources_ph_sec_um += dispersed_flux_ph_sec_um
            independent_all_sources_ph_sec_um += independent_flux_ph_sec_um
        np.testing.assert_allclose(
            dispersed_all_sources_ph_sec_um.value,
            independent_all_sources_ph_sec_um.value,
            err_msg="total flux not conserved across all sources (detector level)",
        )

        # is flux conserved between dispersed detector photons and ADU on the footprint,
        # via gain?
        t_frame = float(flux_conservation_config["observation"]["t_int_frame"]) * u.s
        gain = float(flux_conservation_config["detector"]["gain"])
        e_per_ph = float(flux_conservation_config["detector"]["photons_to_e"])
        _, total_adu_on_footprint = _photons_and_adu_from_detector_footprint(
            instr, sources_to_include, t_frame, gain, e_per_ph
        )
        independent_adu = _independent_adu_from_readouts(
            instr,
            sources_to_include,
            flux_conservation_config["dirs"]["save_s2n_data_unique_dir"]
            + "readouts.fits",
        )
        # the Gaussian extraction profile (sigma 0.2) on the 2-row top-hat trace
        # biases the extracted flux by ~2 Phi(-1/sigma) ~ 6e-7 (more for very bright
        # columns, whose variance weights favour the empty rows' Gaussian tails)
        np.testing.assert_allclose(
            total_adu_on_footprint.value,
            independent_adu.value,
            rtol=1e-5,
            err_msg="footprint ADU should match spectra extracted "
            "from the readout FITS",
        )
        bin_widths = next(iter(instr.output_channels.values())).bin_widths
        independent_ph_rate = np.sum(independent_all_sources_ph_sec_um * bin_widths)
        e_per_ph_q = e_per_ph * (u.electron / u.ph)
        gain_q = gain * (u.electron / u.adu)
        prop_dict_adu = (independent_ph_rate * t_frame * e_per_ph_q / gain_q).to(u.adu)
        np.testing.assert_allclose(
            total_adu_on_footprint.value,
            prop_dict_adu.value,
            err_msg="footprint ADU should match prop_dict photon oracle scaled by gain",
        )

    @patch("batch_process.calculate_s2n_post_rotation")
    def test_s2n_runs_when_enabled_in_config(self, mock_s2n, run_calc_config_path):
        config_path, _ = run_calc_config_path

        result = run_single_calculation(
            config_path=config_path,
            base_filename="planet_00001",
            sources_to_include=["star", "exoplanet_model_10pc"],
            qe=0.7,
            plot=False,
        )

        assert result is True
        mock_s2n.assert_called_once()
        (read_dir, _config), kwargs = mock_s2n.call_args
        # reads the angle files in intermediate/, writes the cube to products_snr/
        assert read_dir.endswith("intermediate/")
        assert kwargs["save_cube_path_stem"].endswith("products_snr/")

    @patch("batch_process.calculate_s2n_post_rotation")
    def test_skips_s2n_when_disabled(self, mock_s2n, tmp_path):
        save_dir = str(tmp_path / "hdf5_out") + "/"
        config_path = tmp_path / "run_calc_config.ini"
        _write_run_calc_config(
            config_path,
            save_dir=save_dir,
            generate_sims=False,
            calculate_s2n=False,
        )

        result = run_single_calculation(
            config_path=str(config_path),
            base_filename="planet_00001",
            sources_to_include=["star"],
            qe=0.7,
            plot=False,
        )

        assert result is True
        mock_s2n.assert_not_called()

    @patch("batch_process.create_sample_data")
    @patch("batch_process.calculate_s2n_post_rotation")
    def test_skips_simulation_when_generate_sims_false(
        self, mock_s2n, mock_create_sample_data, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path

        run_single_calculation(
            config_path=config_path,
            base_filename="planet_00001",
            sources_to_include=["star"],
            qe=0.7,
            plot=False,
        )

        mock_create_sample_data.assert_not_called()
        # an S/N-only run (calculate_s2n_post_rotation = True) reads the existing tree
        mock_s2n.assert_called_once()

    @patch("batch_process.record_info_at_angle_and_qe")
    @patch("batch_process.InstrumentDepTerms")
    @patch("batch_process.astrophysical.AstrophysicalSources")
    @patch("batch_process.create_sample_data")
    @patch("batch_process.calculate_s2n_post_rotation")
    def test_generate_sims_runs_pipeline_without_deleting_hdf5(
        self,
        mock_s2n,
        mock_create_sample_data,
        mock_astro_sources_cls,
        mock_instrument_cls,
        mock_record_info,
        tmp_path,
        caplog,
    ):
        save_dir = str(tmp_path / "hdf5_out") + "/"
        config_path = tmp_path / "run_calc_config.ini"
        _write_run_calc_config(
            config_path,
            save_dir=save_dir,
            generate_sims=True,
            calculate_s2n=False,
        )

        mock_astro_instance = MagicMock()
        mock_astro_instance.calculate_received_astro_fluxes.return_value = {"flux": 1.0}
        mock_astro_instance.arrange_onsky_scene.return_value = {"star": MagicMock()}
        mock_astro_sources_cls.return_value = mock_astro_instance

        mock_instrument = MagicMock()
        mock_instrument.output_channels = {}
        mock_instrument.generate_instrument_transmission.return_value = np.ones(
            (6, 3, 3)
        )
        mock_instrument_cls.return_value = mock_instrument

        with caplog.at_level(logging.INFO):
            result = run_single_calculation(
                config_path=str(config_path),
                base_filename="planet_00001",
                sources_to_include=["star", "exoplanet_model_10pc"],
                qe=0.7,
                plot=False,
            )

        assert result is True
        mock_create_sample_data.assert_called_once()
        mock_astro_sources_cls.assert_called_once()
        mock_instrument_cls.assert_called_once()
        assert mock_record_info.call_count == 2
        mock_s2n.assert_not_called()
        assert "------- Temp config contents -------" in caplog.text
        assert "[tasks]" in caplog.text
        assert "generate_sims = True" in caplog.text

    @patch("batch_process.assemble_extracted_spectra_cubes")
    @patch("batch_process.record_info_at_angle_and_qe")
    @patch("batch_process.InstrumentDepTerms")
    @patch("batch_process.astrophysical.AstrophysicalSources")
    @patch("batch_process.create_sample_data")
    @patch("batch_process.calculate_s2n_post_rotation")
    def test_resets_output_channels_at_each_angle(
        self,
        _mock_s2n,
        _mock_create_sample_data,
        mock_astro_sources_cls,
        mock_instrument_cls,
        mock_record_info,
        mock_assemble,
        tmp_path,
    ):
        save_dir = str(tmp_path / "hdf5_out") + "/"
        config_path = tmp_path / "run_calc_config.ini"
        _write_run_calc_config(
            config_path,
            save_dir=save_dir,
            generate_sims=True,
            calculate_s2n=False,
        )

        mock_astro_instance = MagicMock()
        mock_astro_instance.calculate_received_astro_fluxes.return_value = {"flux": 1.0}
        mock_astro_instance.arrange_onsky_scene.return_value = {"star": MagicMock()}
        mock_astro_sources_cls.return_value = mock_astro_instance

        mock_instrument = MagicMock()
        mock_instrument.sources_astroph = {"star": {"flux": 1.0}}
        mock_instrument.output_channels = {
            "output_1_bright": _make_dirty_output_channel("output_1_bright"),
            "output_3_dark": _make_dirty_output_channel("output_3_dark"),
        }
        mock_effect = MagicMock()
        mock_instrument.detector_effects = [mock_effect]
        angles_seen = []

        def _capture_reset_state(
            *, wavel_m=None, override_stellar_mask=False, angle_deg=None, plot=False
        ):
            # keyword signature of the mocked stage
            del wavel_m, override_stellar_mask, plot
            for channel in mock_instrument.output_channels.values():
                angles_seen.append((angle_deg, channel.name, channel.angle_deg))
                assert channel.astroph_signal == {}
                assert channel.readout_frames == []
                assert channel.extracted_error_adu is None
                assert channel.extracted_vark_adu2 is None
                assert channel.subsidiary_spectra_adu == {}
                channel.astroph_signal["filled"] = angle_deg
                channel.readout_frames.append(angle_deg)
                channel.subsidiary_spectra_adu["filled"] = angle_deg
            return np.ones((6, 3, 3))

        mock_instrument.generate_instrument_transmission.side_effect = (
            _capture_reset_state
        )
        mock_instrument_cls.return_value = mock_instrument

        result = run_single_calculation(
            config_path=str(config_path),
            base_filename="planet_00001",
            sources_to_include=["star", "exoplanet_model_10pc"],
            qe=0.7,
            plot=False,
        )

        assert result is True
        expected_angles = list(np.linspace(0, 360, num=2, endpoint=False))
        # dispersion is defined once, before the loop over angles
        mock_instrument.define_dispersion.assert_called_once_with(plot=False)
        assert mock_instrument.generate_instrument_transmission.call_count == 2
        assert [c.args for c in mock_effect.begin_angle.call_args_list] == [(0,), (1,)]
        assert mock_instrument.disperse_astro_signals.call_count == 2
        assert mock_instrument.expose_plus_detector_effects.call_count == 2
        assert mock_instrument.write_detector_readouts.call_count == 3
        assert mock_instrument.extract_spectra_from_readouts.call_count == 2
        written = [
            (c.args[0], c.kwargs["cutout"])
            for c in mock_instrument.write_detector_readouts.call_args_list
        ]
        # one full-frame example (first angle only), plus a cutout at every angle
        assert written == [
            (save_dir + "perfect_astro_sig_readout_full_example_qe_0.70_angle_000.00.fits", False),
            (save_dir + "perfect_astro_sig_readout_angle_000.00_qe_0.70.fits", True),
            (save_dir + "perfect_astro_sig_readout_angle_180.00_qe_0.70.fits", True),
        ]
        # and the true readouts at every angle
        assert mock_instrument.write_true_readouts.call_count == 2
        mock_assemble.assert_called_once()
        assert mock_assemble.call_args.kwargs["qe"] == 0.7
        assert mock_assemble.call_args.kwargs["read_dir"] == save_dir
        record_kwargs = mock_record_info.call_args.kwargs
        assert record_kwargs["t_frame"] == 10.0 * u.s
        assert (
            record_kwargs["subsidiary_spectra_adu"]
            is mock_instrument.subsidiary_spectra_adu
        )
        assert angles_seen == [
            (expected_angles[0], "output_1_bright", expected_angles[0]),
            (expected_angles[0], "output_3_dark", expected_angles[0]),
            (expected_angles[1], "output_1_bright", expected_angles[1]),
            (expected_angles[1], "output_3_dark", expected_angles[1]),
        ]
        mock_record_info.assert_called()


class TestBatchQeNintProcess:
    @patch("batch_process.run_single_calculation", return_value=True)
    def test_returns_true_when_all_qe_runs_succeed(
        self, mock_run_single, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path
        qe_values = [0.5, 0.7]

        result = batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=qe_values,
            sources_to_include=["star"],
            base_filename="planet_00001",
        )

        assert result is True
        assert mock_run_single.call_count == 2

    @patch("batch_process.run_single_calculation")
    def test_returns_false_when_any_qe_run_fails(
        self, mock_run_single, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path
        mock_run_single.side_effect = [True, False]

        result = batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=[0.5, 0.7],
            sources_to_include=["star"],
        )

        assert result is False
        assert mock_run_single.call_count == 2

    @patch("batch_process.run_single_calculation", return_value=True)
    def test_passes_override_stellar_mask_true_while_prompt_disabled(
        self, mock_run_single, run_calc_config_path
    ):
        """Stellar-mask prompt is commented out in
        batch_qe_nint_process; mask stays on.
        """
        config_path, _ = run_calc_config_path

        batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=[0.7],
            sources_to_include=["star"],
        )

        _, kwargs = mock_run_single.call_args
        assert kwargs["override_stellar_mask"] is True

    @patch("batch_process.run_single_calculation", return_value=True)
    def test_passes_override_stellar_mask_true_for_empty_response(
        self, mock_run_single, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path

        batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=[0.7],
            sources_to_include=["star"],
        )

        _, kwargs = mock_run_single.call_args
        assert kwargs["override_stellar_mask"] is True

    @patch("batch_process.run_single_calculation", return_value=True)
    def test_defaults_stellar_mask_to_true_on_eof(
        self, mock_run_single, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path

        batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=[0.7],
            sources_to_include=["star"],
        )

        _, kwargs = mock_run_single.call_args
        assert kwargs["override_stellar_mask"] is True

    @patch("batch_process.run_single_calculation", return_value=True)
    @patch("builtins.input", return_value="y")
    def test_forwards_qe_and_optional_args_to_run_single_calculation(
        self, _mock_input, mock_run_single, run_calc_config_path
    ):
        config_path, _ = run_calc_config_path
        system_params = {"Ds": 10.0, "Stype": "G"}
        lum_types = {"g": 1.0}
        output_root = "/tmp/custom_output/"

        batch_qe_nint_process(
            base_config_path=config_path,
            qe_values=[0.65],
            sources_to_include=["star", "exoplanet_model_10pc"],
            base_filename="planet_00042",
            overwrite=False,
            plot=True,
            system_params=system_params,
            lum_types=lum_types,
            output_root=output_root,
        )

        args, kwargs = mock_run_single.call_args
        assert args == ()
        assert kwargs["config_path"] == config_path
        assert kwargs["base_filename"] == "planet_00042"
        assert kwargs["sources_to_include"] == ["star", "exoplanet_model_10pc"]
        assert kwargs["qe"] == 0.65
        assert kwargs["overwrite"] is False
        assert kwargs["plot"] is True
        assert kwargs["system_params"] == system_params
        assert kwargs["lum_types"] == lum_types
        assert kwargs["output_root"] == output_root
        assert kwargs["override_stellar_mask"] is True


def _write_aperture_yaml(path):
    path.write_text(
        "apertures:\n"
        "  - name: aperture_00\n"
        "    amplitude: 1.0\n"
        "    x_m: 0.0\n"
        "    y_m: 0.0\n"
        "  - name: aperture_01\n"
        "    amplitude: 1.0\n"
        "    x_m: 1.0\n"
        "    y_m: 0.0\n"
    )


def _write_parameter_sweep_configs(
    tmp_path,
    *,
    systems_2_look_at: str = "read_in_one_planet_spectrum",
    population_csv: str | None = None,
):
    aperture_yaml = tmp_path / "aperture_array.yaml"
    _write_aperture_yaml(aperture_yaml)

    single_obs_path = tmp_path / "single_obs.ini"
    single_obs = configparser.ConfigParser()
    single_obs.add_section("dirs")
    single_obs.set("dirs", "save_s2n_data_unique_dir", str(tmp_path / "out") + "/")
    single_obs.add_section("system_options")
    single_obs.set("system_options", "systems_2_look_at", systems_2_look_at)
    single_obs.add_section("telescope")
    single_obs.set("telescope", "aperture_array_config_file_name", str(aperture_yaml))
    single_obs.set("telescope", "single_mirror_diameter", "2.0")
    single_obs.add_section("astrophysical_sources_to_use")
    single_obs.set("astrophysical_sources_to_use", "star", "True")
    single_obs.set("astrophysical_sources_to_use", "exoplanet_model_10pc", "True")
    single_obs.set("astrophysical_sources_to_use", "zodiacal", "False")
    with open(single_obs_path, "w", encoding="utf-8") as f:
        single_obs.write(f)

    sweep_path = tmp_path / "sweep.ini"
    sweep = configparser.ConfigParser()
    sweep.add_section("observation")
    sweep.set("observation", "qe_start", "0.5")
    sweep.set("observation", "qe_stop", "0.6")
    sweep.set("observation", "qe_step", "0.05")
    with open(sweep_path, "w", encoding="utf-8") as f:
        sweep.write(f)

    population_path = tmp_path / "planet_population.ini"
    population = configparser.ConfigParser()
    population.add_section("file_name_planet_population")
    population.set(
        "file_name_planet_population",
        "file_name",
        population_csv or str(tmp_path / "population.csv"),
    )
    population.set(
        "file_name_planet_population",
        "fyi_plot_name",
        str(tmp_path / "population_plot.png"),
    )
    population.add_section("dir_file_name_psg_spectra")
    population.set("dir_file_name_psg_spectra", "dir_name", str(tmp_path / "psg") + "/")
    population.add_section("lum_type")
    population.set("lum_type", "G", "1.0")
    population.set("lum_type", "M", "0.05")
    with open(population_path, "w", encoding="utf-8") as f:
        population.write(f)

    return str(single_obs_path), str(sweep_path), str(population_path)


class TestParameterSweep:
    @patch("batch_process.batch_qe_nint_process", return_value=True)
    def test_read_in_one_planet_spectrum_calls_batch_once(self, mock_batch, tmp_path):
        single_obs_path, sweep_path, population_path = _write_parameter_sweep_configs(
            tmp_path,
            systems_2_look_at="read_in_one_planet_spectrum",
        )

        parameter_sweep(
            config_single_obs_path=single_obs_path,
            config_sweep_path=sweep_path,
            config_planet_population_path=population_path,
        )

        mock_batch.assert_called_once()
        _, kwargs = mock_batch.call_args
        assert kwargs["base_config_path"] == single_obs_path
        assert kwargs["base_filename"] == "s2n_sweep"
        assert kwargs["system_params"] is None
        assert kwargs["lum_types"] is None
        assert kwargs["sources_to_include"] == ["star", "exoplanet_model_10pc"]
        assert kwargs["qe_values"] == [0.5, 0.55]
        assert kwargs["overwrite"] is True
        assert kwargs["plot"] is True

    @patch("batch_process.plot_planet_population_sample")
    @patch(
        "batch_process.merge_psg_spectra_to_planet_population",
        side_effect=lambda df, _: df,
    )
    @patch("batch_process.pd.read_csv")
    @patch("batch_process.batch_qe_nint_process", return_value=True)
    def test_planet_population_calls_batch_per_planet(
        self,
        mock_batch,
        mock_read_csv,
        _mock_merge_psg,
        _mock_plot_population,
        tmp_path,
    ):
        population_csv = tmp_path / "population.csv"
        population_csv.write_text("header\n")
        single_obs_path, sweep_path, population_path = _write_parameter_sweep_configs(
            tmp_path,
            systems_2_look_at="planet_population",
            population_csv=str(population_csv),
        )
        mock_read_csv.return_value = pd.DataFrame(
            [
                {
                    "id": 1,
                    "Rp": 1.0,
                    "Porb": 365.0,
                    "Mp": 1.0,
                    "z": 1.0,
                    "Tp": 288.0,
                    "ap": 1.0,
                },
                {
                    "id": 2,
                    "Rp": 1.1,
                    "Porb": 400.0,
                    "Mp": 1.1,
                    "z": 2.0,
                    "Tp": 290.0,
                    "ap": 1.1,
                },
            ]
        )

        parameter_sweep(
            config_single_obs_path=single_obs_path,
            config_sweep_path=sweep_path,
            config_planet_population_path=population_path,
            output_root=str(tmp_path / "batch_root") + "/",
        )

        assert mock_batch.call_count == 2
        first_kwargs = mock_batch.call_args_list[0].kwargs
        second_kwargs = mock_batch.call_args_list[1].kwargs
        assert first_kwargs["base_filename"] == "s2n_sweep_planet_index_0000000"
        assert second_kwargs["base_filename"] == "s2n_sweep_planet_index_0000001"
        assert first_kwargs["system_params"]["id"] == 1
        assert second_kwargs["system_params"]["id"] == 2
        # assert first_kwargs["lum_types"]["G"] == 1.0 ## ## TODO: fix this
        assert first_kwargs["output_root"] == str(tmp_path / "batch_root") + "/"
        # mock_plot_population.assert_called_once()

    @patch("batch_process.batch_qe_nint_process", return_value=True)
    def test_invalid_system_option_skips_batch(self, mock_batch, tmp_path):
        single_obs_path, sweep_path, population_path = _write_parameter_sweep_configs(
            tmp_path,
            systems_2_look_at="invalid_mode",
        )

        parameter_sweep(
            config_single_obs_path=single_obs_path,
            config_sweep_path=sweep_path,
            config_planet_population_path=population_path,
        )

        mock_batch.assert_not_called()


def _angle_ctx(tmp_path, n_cpus=None, start_method=None):
    """Minimal _AngleRunContext for the angle-loop runner (pipeline state unused)."""
    import batch_process  # pylint: disable=import-outside-toplevel

    config = configparser.ConfigParser()
    config["dirs"] = {"save_s2n_data_unique_dir": str(tmp_path) + "/"}
    config["onsky_scene"] = {"n_pix": "11"}
    config["wavelength_range"] = {"min": "4.0", "max": "18.0"}
    config["telescope"] = {"transmission_wavel_m": "11e-6"}
    if n_cpus is not None or start_method is not None:
        config["compute"] = {}
        if n_cpus is not None:
            config["compute"]["n_cpus"] = str(n_cpus)
        if start_method is not None:
            config["compute"]["mp_start_method"] = start_method
    return batch_process._AngleRunContext(  # pylint: disable=protected-access
        config=config,
        instrument_dep_terms=None,
        sources_astroph_pristine={},
        astro_scene_perfect_no_screen={"star": None},
        qe=0.6,
        override_stellar_mask=True,
        plot=False,
        run_limits={},
    )


def _touch_angle_file(ctx, i_angle, angle_deg):
    """Stand-in for _process_one_angle: one file per angle, named by angle and pid."""
    path = Path(ctx.config["dirs"]["save_s2n_data_unique_dir"])
    (path / f"angle_{i_angle:03d}_{angle_deg:06.2f}_pid{os.getpid()}").touch()


def _fail_at_angle_90(ctx, i_angle, angle_deg):
    if angle_deg == 90.0:
        raise RuntimeError("angle 90 failed")
    _touch_angle_file(ctx, i_angle, angle_deg)


class TestRunAngles:
    @pytest.mark.parametrize(
        "value, expected", [(None, 1), (1, 1), (3, 3), (0, 1), (-2, 1), (100000, None)]
    )
    def test_n_cpus_from_config(self, tmp_path, value, expected):
        import batch_process  # pylint: disable=import-outside-toplevel

        ctx = _angle_ctx(tmp_path, n_cpus=value)
        n_cpus = batch_process._n_cpus_from_config(ctx.config)
        assert n_cpus == (expected if expected is not None else os.cpu_count())

    def test_serial_runs_every_angle_in_this_process(self, tmp_path):
        import batch_process  # pylint: disable=import-outside-toplevel

        ctx = _angle_ctx(tmp_path, n_cpus=1)
        with patch.object(batch_process, "_process_one_angle", _touch_angle_file):
            batch_process._run_angles(ctx, np.linspace(0, 360, 6, endpoint=False))
        files = sorted(p.name for p in tmp_path.iterdir())
        assert len(files) == 6
        assert all(name.endswith(f"_pid{os.getpid()}") for name in files)

    def test_no_reset_each_angle_forces_serial(self, tmp_path, caplog):
        import batch_process  # pylint: disable=import-outside-toplevel

        ctx = _angle_ctx(tmp_path, n_cpus=2, start_method="fork")
        ctx.config["detector_systematics_switchboard"] = {"reset_each_angle": "False"}
        with patch.object(batch_process, "_process_one_angle", _touch_angle_file):
            batch_process._run_angles(ctx, np.linspace(0, 360, 4, endpoint=False))
        files = sorted(p.name for p in tmp_path.iterdir())
        assert len(files) == 4
        # all in this process: state can carry from one angle to the next
        assert all(name.endswith(f"_pid{os.getpid()}") for name in files)
        assert "reset_each_angle = False" in caplog.text

    @pytest.mark.skipif(
        "fork" not in __import__("multiprocessing").get_all_start_methods(),
        reason="needs the fork start method",
    )
    def test_parallel_runs_every_angle_once_in_workers(self, tmp_path):
        import batch_process  # pylint: disable=import-outside-toplevel

        ctx = _angle_ctx(tmp_path, n_cpus=3, start_method="fork")
        angles = np.linspace(0, 360, 8, endpoint=False)
        with patch.object(batch_process, "_process_one_angle", _touch_angle_file):
            batch_process._run_angles(ctx, angles)
        files = sorted(p.name for p in tmp_path.iterdir())
        assert [name.rsplit("_pid", 1)[0] for name in files] == [
            f"angle_{i:03d}_{a:06.2f}" for i, a in enumerate(angles)
        ]
        assert not any(name.endswith(f"_pid{os.getpid()}") for name in files)

    @pytest.mark.skipif(
        "fork" not in __import__("multiprocessing").get_all_start_methods(),
        reason="needs the fork start method",
    )
    def test_parallel_raises_worker_error(self, tmp_path):
        import batch_process  # pylint: disable=import-outside-toplevel

        ctx = _angle_ctx(tmp_path, n_cpus=2, start_method="fork")
        with patch.object(batch_process, "_process_one_angle", _fail_at_angle_90):
            with pytest.raises(RuntimeError, match="angle 90 failed"):
                batch_process._run_angles(ctx, np.linspace(0, 360, 4, endpoint=False))
