"""
Unit tests for instrumental noise calculations.
"""

# pytest fixtures are injected by argument name
# pylint: disable=redefined-outer-name

from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import scipy.sparse
from scipy.special import ndtr
from astropy import units as u
from astropy.io import fits

from modules.core.instrumental.channels import OutputChannel
from modules.core.instrumental.detector import (
    SYSTEMATICS_KEY,
    Detector,
)
from modules.core.instrumental.dispersion import DispersionLaw
from modules.core.instrumental.effects import (
    AdditiveStatelessDarkCurrent,
    DetectorEffect,
    DetectorFrames,
    BiasEffect,
    MultiplicativeEffect,
    ReadNoiseEffect,
    ShotNoiseEffect,
    build_detector_effects,
    expose_plus_detector_effects,
)
from modules.core.instrumental.pipeline import InstrumentDepTerms
from modules.core.instrumental.readouts import (
    extract_spectra_from_readouts,
    gaussian_trace_profile,
    read_effect_maps,
    write_detector_readouts,
    write_true_readouts,
)
from modules.core.instrumental.transmission import (
    OUTPUT_SCREEN_NAMES,
    TransmissionScreens,
    pass_through_transmission_screens,
)
from modules.core.instrumental.wavel_solution import apply_wavel_solution

REPO_ROOT = Path(__file__).resolve().parents[2]
APERTURE_YAML = REPO_ROOT / "sim_pipeline/config/aperture_array_double_bracewell.yaml"


def _geometric_n_bins(lambda_min: float, lambda_max: float, spec_res: float) -> int:
    return int(np.floor(np.log(lambda_max / lambda_min) / np.log(1.0 + 1.0 / spec_res)))


@pytest.fixture
def instrum_base_config():
    """Minimal config required by InstrumentDepTerms.__init__."""
    return {
        "detector": {"spec_res": "20"},
        "wavelength_range": {"min": "4.0", "max": "18.0"},
    }


@pytest.fixture
def detector_geometry_config():
    """Detector geometry for a 400x400 array and a 3-row trace."""
    return {
        "detector": {
            "size": "400",
            "pitch_pix": "25",
            "pix_per_wavel_bin": "2.2",
            "pix_spectral_width": "3",
            "quantum_efficiency": "0.8",
        }
    }


@pytest.fixture
def rectangular_geometry_config():
    """Detector geometry for a 64 x 300 array, trace starting at (y, x) = (30, 20)."""
    return {
        "detector": {
            "size_y": "64",
            "size_x": "300",
            "trace_start_pixel": "30, 20",
            "pitch_pix": "25",
            "pix_per_wavel_bin": "2.2",
            "pix_spectral_width": "3",
            "quantum_efficiency": "0.8",
        }
    }


@pytest.fixture
def noise_calc_config(instrum_base_config):
    """Config with read-noise, dark-current and gain values."""
    config = {
        **instrum_base_config,
        "detector": {
            **instrum_base_config["detector"],
            "read_noise": "2.0, 3.0",
            "dark_current": "0.0, 0.2, 0.1",
            "gain": "4.5",
            "quantum_efficiency": "0.8",
            "e_per_ph": "1.0",
            "photons_to_e": "1.0",
        },
        "observation": {"t_int_obs_total": "100", "t_int_frame": "10"},
        "telescope": {"eta_t": "0.8"},
        "dirs": {"save_s2n_data_unique_dir": "/tmp/"},
    }
    return config


def _make_flux_cube(n_wavel: int = 3, n_pix: int = 5, scale: float = 1.0):
    return np.ones((n_wavel, n_pix, n_pix)) * scale * u.ph / (u.um * u.m**2 * u.s)


def _output_flux_dict(cube):
    return {
        "output_1_bright": cube,
        "output_2_bright": cube,
        "output_3_dark": cube,
        "output_4_dark": cube,
    }


def _attach_detector_footprint(
    channel: OutputChannel, detector_geometry_config, n_bins: int = 3
):
    det = Detector(config=detector_geometry_config, num_wavel_bins=n_bins)
    law = DispersionLaw(detector_geometry_config)
    det.set_footprint(law.make_footprint(det.n_pix_y, det.n_pix_x, det.num_wavel_bins))
    channel.detector = det
    return det


def _make_footprint_sparse(
    law: DispersionLaw, n_pix_y: int, n_pix_x: int, num_wavel_bins: int
) -> scipy.sparse.csr_matrix:
    """Vectorized sparse equivalent of DispersionLaw.make_footprint, for cross-checks.

    Returns a CSR matrix of shape (n_bins, n_pix_y * n_pix_x), each row a row-major
    (y, x) flattening of that bin's footprint.
    """
    # vectorized: compute all bin start/end columns at once (they're a linear
    # function of wavel_bin_num), then build row/col/data arrays for COO
    # construction in one shot — no per-bin Python-level array allocation.
    bin_idx = np.arange(num_wavel_bins)
    x_start = law.starting_pixel[1] + bin_idx * law.pix_per_wavel_bin
    x_end = x_start + law.pix_per_wavel_bin

    # same edge logic as the dense loop
    ceil_start = np.ceil(x_start).astype(int)
    floor_end = np.floor(x_end).astype(int)
    frac_start = ceil_start - x_start
    frac_end = x_end - floor_end

    # each bin touches columns ceil_start-1 (frac_start),
    # [ceil_start, floor_end) (1.0), and floor_end (frac_end); the count of
    # full columns can differ by 1 between bins
    n_cols = (floor_end - ceil_start) + 2
    col_bin = np.repeat(bin_idx, n_cols)
    offset = np.arange(n_cols.sum()) - np.repeat(np.cumsum(n_cols) - n_cols, n_cols)
    col_x = ceil_start[col_bin] - 1 + offset
    col_val = np.where(
        offset == 0,
        frac_start[col_bin],
        np.where(offset == n_cols[col_bin] - 1, frac_end[col_bin], 1.0),
    )

    # broadcast across the spectral-width rows (constant for all bins)
    y0 = int(law.starting_pixel[0])
    y1 = int(law.starting_pixel[0] + law.pix_spectral_width)
    ys = np.arange(y0, y1)
    rows = np.repeat(col_bin, ys.size)
    cols = (ys[None, :] * n_pix_x + col_x[:, None]).ravel()
    data = np.repeat(col_val, ys.size)
    col_x_rep = np.repeat(col_x, ys.size)

    # drop zero-weight edges and anything off the detector
    keep = (data != 0) & (col_x_rep >= 0) & (col_x_rep < n_pix_x)
    return scipy.sparse.coo_matrix(
        (data[keep], (rows[keep], cols[keep])),
        shape=(num_wavel_bins, n_pix_y * n_pix_x),
    ).tocsr()


def _make_astroph_signal(
    bin_centers, bin_widths, n_pix_per_bin, flux_um: float = 10.0, qe: float = 0.8
):
    flux_ph_sec_um = np.full(len(bin_centers), flux_um) * u.ph / (u.um * u.s) * qe
    flux_ph_sec_wavel_bin = flux_ph_sec_um * bin_widths
    flux_ph_sec_pixel = flux_ph_sec_wavel_bin / n_pix_per_bin
    return {
        "wavel": bin_centers,
        "flux_astro_1d_interpolated_ph_sec_um": flux_ph_sec_um,
        "flux_astro_1d_interpolated_ph_sec_wavel_bin": flux_ph_sec_wavel_bin,
        "flux_astro_1d_interpolated_ph_sec_pixel": flux_ph_sec_pixel,
        "n_pix_per_wavel_bin": n_pix_per_bin,
    }


@pytest.fixture
def transmission_config(tmp_path):
    """Config for generating transmission screens."""
    return {
        "detector": {"spec_res": "20"},
        "wavelength_range": {"min": "4.0", "max": "18.0"},
        "telescope": {"aperture_array_config_file_name": str(APERTURE_YAML)},
        "onsky_scene": {"n_pix": "1001", "pix_size_mas": "10.7", "half_pix": "1"},
        "nulling": {"nulling_factor": "0.001"},
        "dirs": {"save_s2n_data_unique_dir": str(tmp_path / "out") + "/"},
    }


@pytest.fixture
def disperse_config(instrum_base_config, detector_geometry_config):
    """Config for dispersing signals onto the detector."""
    return {
        **instrum_base_config,
        **detector_geometry_config,
        "dirs": {"save_s2n_data_unique_dir": "/tmp/"},
        "observation": {"N_int_per_angle": "1"},
        "detector": {
            **instrum_base_config["detector"],
            **detector_geometry_config["detector"],
            "quantum_efficiency": "0.8",
        },
    }


class TestInstrumentDepTerms:
    def test_init_creates_output_channels_with_wavelength_bins(
        self, instrum_base_config
    ):
        instr = InstrumentDepTerms(
            instrum_base_config,
            sources_astroph={},
            sources_to_include=["star"],
        )

        assert instr.config is instrum_base_config
        assert instr.sources_to_include == ["star"]
        assert isinstance(instr.prop_dict, dict)

        assert set(instr.output_channels.keys()) == {
            "output_1_bright",
            "output_2_bright",
            "output_3_dark",
            "output_4_dark",
        }
        n_bins = _geometric_n_bins(4.0, 18.0, 20.0)
        for channel in instr.output_channels.values():
            assert isinstance(channel, OutputChannel)
            assert channel.spec_R == 20.0
            assert len(channel.bin_centers) == n_bins
            assert len(channel.bin_edges) == n_bins + 1
            assert len(channel.bin_widths) == n_bins

    def test_detector_parses_noise_arrays(
        self, noise_calc_config, detector_geometry_config
    ):
        config = {
            **noise_calc_config,
            "detector": {
                **noise_calc_config["detector"],
                **detector_geometry_config["detector"],
            },
        }
        det = Detector(config=config, num_wavel_bins=3)

        assert det.read_noise_e_rms.unit.is_equivalent(u.electron / u.pix)
        assert np.allclose(det.read_noise_e_rms.value, [2.0, 3.0])
        dc_rate = det.dark_current_rate_e_pix_sec
        assert dc_rate.unit.is_equivalent(u.electron / (u.pix * u.s))
        assert np.allclose(dc_rate.value, [0.0, 0.1])  # start, stop, step
        assert det.gain == 4.5 * u.electron / u.adu
        assert det.e_per_ph == 1.0 * u.electron / u.ph

    def test_detector_parses_single_noise_values(self, detector_geometry_config):
        config = {
            "detector": {
                **detector_geometry_config["detector"],
                "read_noise": "6.0",
                "dark_current": "0.05",
                "gain": "4.5",
            },
        }
        det = Detector(config=config, num_wavel_bins=3)

        assert np.allclose(det.read_noise_e_rms.value, [6.0])
        assert np.allclose(det.dark_current_rate_e_pix_sec.value, [0.05])

    @patch(
        "modules.core.instrumental.aperture.compute_collecting_area_m2",
        return_value=25.0,
    )
    def test_pass_through_aperture_scales_flux_cubes_by_collecting_area_and_throughput(
        self, _mock_area, instrum_base_config
    ):
        config = {**instrum_base_config, "telescope": {"eta_t": "0.5"}}
        wavel = np.array([1.0, 2.0, 3.0]) * u.um
        cube = _make_flux_cube(scale=2.0)

        sources_astroph = {
            "star": {
                "wavel": wavel,
                "flux_cube_post_screen_ph_sec_m2_um": _output_flux_dict(cube),
            }
        }

        instr = InstrumentDepTerms(
            config, sources_astroph=sources_astroph, sources_to_include=["star"]
        )
        instr.pass_through_aperture(plot=False)

        star = instr.prop_dict["star"]
        assert star["wavel"] is wavel
        post = star["flux_cube_post_screen_post_aperture_ph_sec_um"]["output_1_bright"]
        expected = 0.5 * (25.0 * u.m**2) * cube
        assert post.unit.is_equivalent(u.ph / (u.um * u.s))
        assert np.allclose(post.value, expected.value)

    def test_generate_instrument_transmission(self, transmission_config):
        # make sure sum of transmission screens is 1.0 (except for very center where
        # star is)

        Path(transmission_config["dirs"]["save_s2n_data_unique_dir"]).mkdir(
            parents=True, exist_ok=True
        )
        instr = InstrumentDepTerms(
            transmission_config,
            sources_astroph={},
            sources_to_include=[],
        )

        # ipdb.set_trace()
        screens = instr.generate_instrument_transmission(
            wavel_m=11e-6, override_stellar_mask=False, normalize=True, plot=False
        )

        # for debugging
        # import matplotlib.pyplot as plt
        # screens = instr.generate_instrument_transmission(
        #     wavel_m=11e-6, override_stellar_mask=False, normalize=True, plot=False
        # )
        # extent = [
        #     screens[5].min(), screens[5].max(),  # x [arcsec]
        #     screens[4].min(), screens[4].max(),  # y [arcsec]
        # ]
        # names = ["output_1_bright", "output_2_bright", "output_3_dark",
        # "output_4_dark"]
        # fig, axes = plt.subplots(2, 2, figsize=(10, 10))
        # for ax, i, name in zip(axes.ravel(), range(4), names):
        #     im = ax.imshow(screens[i], origin="lower", extent=extent, aspect="equal")
        #     ax.set_title(name)
        #     fig.colorbar(im, ax=ax, fraction=0.046)
        # plt.tight_layout()
        # plt.savefig(transmission_config["dirs"]["save_s2n_data_unique_dir"] +
        # "test_transmission_screens.png")
        # plt.show()  # only if running interactively, not in headless pytest
        #

        assert screens.output_names == OUTPUT_SCREEN_NAMES
        outputs = np.stack([screens[name] for name in OUTPUT_SCREEN_NAMES])
        assert np.max(outputs) < 1.0 + 1e-6  # transmission < 1
        net = np.sum(outputs, axis=0)
        assert np.allclose(net, 1.0)

    def test_pass_through_transmission_screens_multiplies_scene_by_each_output(
        self, transmission_config
    ):
        wavel = np.array([1.0, 2.0]) * u.um
        scene = np.zeros((2, 1001, 1001)) * u.ph / (u.um * u.m**2 * u.s)
        scene[:, 500:600, 200:300] = 6.0 * u.ph / (u.um * u.m**2 * u.s)  # the 'star'
        Path(transmission_config["dirs"]["save_s2n_data_unique_dir"]).mkdir(
            parents=True, exist_ok=True
        )

        sources_astroph = {
            "star": {
                "wavel": wavel,
                "pre_screen_astro_flux_ph_sec_m2_um": np.ones(2)
                * u.ph
                / (u.um * u.m**2 * u.s),
            }
        }

        instr = InstrumentDepTerms(
            transmission_config,
            sources_astroph=sources_astroph,
            sources_to_include=["star"],
        )

        screens = instr.generate_instrument_transmission(
            wavel_m=11e-6, override_stellar_mask=False, normalize=True, plot=False
        )

        instr.pass_through_transmission_screens(
            fyi_angle=0.0,
            source_dict_pre_screen={"star": scene},
            transmission_screens=screens,
            plot=False,
        )

        bright_1 = instr.sources_astroph["star"]["flux_cube_post_screen_ph_sec_m2_um"][
            "output_1_bright"
        ]
        bright_2 = instr.sources_astroph["star"]["flux_cube_post_screen_ph_sec_m2_um"][
            "output_2_bright"
        ]
        dark_1 = instr.sources_astroph["star"]["flux_cube_post_screen_ph_sec_m2_um"][
            "output_3_dark"
        ]
        dark_2 = instr.sources_astroph["star"]["flux_cube_post_screen_ph_sec_m2_um"][
            "output_4_dark"
        ]

        # if np.logical_or(
        #     np.round(test_flux_1, 1) !=
        # np.round(np.sum(source_dict_pre_screen[source_name], axis=(1,2)), 1),
        #     np.round(test_flux_2, 1) !=
        # np.round(np.sum(source_dict_pre_screen[source_name], axis=(1,2)), 1)
        # ):
        #

        net_flux = bright_1 + bright_2 + dark_1 + dark_2

        # for debugging
        # import matplotlib.pyplot as plt
        # wavel_idx = 0
        # panels = [
        #     ("scene", scene),
        #     ("output_1_bright", bright_1),
        #     ("output_2_bright", bright_2),
        #     ("output_3_dark", dark_1),
        #     ("output_4_dark", dark_2),
        #     ("net_flux", net_flux),
        # ]
        # fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        # for ax, (name, cube) in zip(axes.ravel(), panels):
        #     im = ax.imshow(cube[wavel_idx, :, :].value, origin="lower")
        #     ax.set_title(name)
        #     fig.colorbar(im, ax=ax, fraction=0.046)
        # fig.suptitle(f"post-screen flux (wavel index {wavel_idx})")
        # plt.tight_layout()
        # out_dir = transmission_config["dirs"]["save_s2n_data_unique_dir"]
        # plt.show()
        # #plt.savefig(out_dir + "test_post_screen_flux_panels.png")
        # #plt.close(fig)
        #

        # check flux conservation
        np.testing.assert_allclose(net_flux.value, scene.value)


class TestSkySummedPostScreenCubes:
    @pytest.mark.parametrize("polychromatic", [True, False])
    def test_sky_summed_cube_equals_sum_of_product(self, polychromatic):
        from modules.core.instrumental.transmission import (
            sky_summed_post_screen_cube,
        )

        rng = np.random.default_rng(1)
        source = rng.random((5, 7, 9)) * u.ph / (u.um * u.m**2 * u.s)
        screen = rng.random((5, 7, 9) if polychromatic else (7, 9))
        summed = sky_summed_post_screen_cube(source, screen)
        assert summed.shape == (5, 1, 1)
        assert summed.unit == source.unit
        np.testing.assert_allclose(
            np.sum(summed, axis=(1, 2)).value,
            np.sum(source * screen, axis=(1, 2)).value,
            rtol=1e-13,
        )

    @pytest.mark.parametrize("wavel_m", [11e-6, "polychromatic"])
    def test_keep_sky_cubes_false_gives_same_sky_sums(self, transmission_config, wavel_m):
        n_pix = 51
        config = {
            **transmission_config,
            "onsky_scene": {**transmission_config["onsky_scene"], "n_pix": str(n_pix)},
            "telescope": {
                **transmission_config["telescope"],
                "eta_t": "0.5",
                "single_mirror_diameter": "3.5",
            },
        }
        from modules.utils.helpers.wavelengths import incident_cube_wavelengths

        n_wavel = incident_cube_wavelengths(config).size
        rng = np.random.default_rng(2)
        unit = u.ph / (u.um * u.m**2 * u.s)
        scenes = {
            "star": rng.random((n_wavel, n_pix, n_pix)) * unit,
            "zodiacal": rng.random((n_wavel, n_pix, n_pix)) * unit,
        }

        def run(keep):
            sources = {
                name: {"wavel": np.arange(n_wavel) * u.um} for name in scenes
            }
            instr = InstrumentDepTerms(
                config, sources_astroph=sources, sources_to_include=list(scenes)
            )
            screens = instr.generate_instrument_transmission(
                wavel_m=wavel_m, angle_deg=20.0, override_stellar_mask=True
            )
            instr.pass_through_transmission_screens(
                fyi_angle=20.0,
                source_dict_pre_screen=scenes,
                transmission_screens=screens,
                plot=False,
                keep_sky_cubes=keep,
            )
            instr.pass_through_aperture(plot=False)
            return instr

        full, summed = run(True), run(False)
        for name in scenes:
            for output in ("output_1_bright", "output_2_bright", "output_3_dark",
                           "output_4_dark"):
                cube = summed.sources_astroph[name]["flux_cube_post_screen_ph_sec_m2_um"][
                    output
                ]
                assert cube.shape == (n_wavel, 1, 1)
                for key, store in (
                    ("flux_integrated_post_screen_ph_sec_m2_um", "sources_astroph"),
                ):
                    np.testing.assert_allclose(
                        getattr(summed, store)[name][key][output].value,
                        getattr(full, store)[name][key][output].value,
                        rtol=1e-12,
                    )
                np.testing.assert_allclose(
                    np.sum(
                        summed.prop_dict[name][
                            "flux_cube_post_screen_post_aperture_ph_sec_um"
                        ][output],
                        axis=(1, 2),
                    ).value,
                    np.sum(
                        full.prop_dict[name][
                            "flux_cube_post_screen_post_aperture_ph_sec_um"
                        ][output],
                        axis=(1, 2),
                    ).value,
                    rtol=1e-12,
                )


class TestGenerateInstrumentTransmission:
    @patch("modules.core.instrumental.transmission.fits.writeto")
    def test_returns_six_slice_cube_and_writes_fits(
        self, mock_writeto, transmission_config
    ):
        instr = InstrumentDepTerms(
            transmission_config,
            sources_astroph={},
            sources_to_include=[],
        )

        cube = instr.generate_instrument_transmission(wavel_m=11e-6, plot=False)

        n_pix = 1001
        assert cube.names == (*OUTPUT_SCREEN_NAMES, "yy", "xx")
        assert cube.cube.shape == (6, n_pix, n_pix)
        assert cube.screen_shape == (n_pix, n_pix)
        assert cube.angle_deg == 0.0 and cube.wavel_m == pytest.approx(11e-6)
        assert np.all(cube["output_1_bright"] >= 0.0)
        assert np.max(cube["output_1_bright"]) <= 1.0 + 1e-12
        assert np.any(cube["yy"] != 0.0)
        assert np.any(cube["xx"] != 0.0)
        assert mock_writeto.call_count == 0

    def test_writes_one_fits_per_angle_when_plot_true(self, transmission_config):
        # small sky grid keeps the rotation and the file small
        config = {
            **transmission_config,
            "onsky_scene": {**transmission_config["onsky_scene"], "n_pix": "101"},
        }
        save_dir = Path(config["dirs"]["save_s2n_data_unique_dir"])
        save_dir.mkdir(parents=True, exist_ok=True)
        instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])

        cube = instr.generate_instrument_transmission(
            wavel_m=11e-6, plot=True, angle_deg=30.0, override_stellar_mask=True
        )

        path = save_dir / "transmission_instrument_response_angle_030.00.fits"
        assert path.exists()
        # no more one-file-per-output responses
        assert not list(save_dir.glob("transmission_instrument_response_output_*"))
        assert (save_dir / "differential_dark.fits").exists()
        with fits.open(path) as hdul:
            assert [h.name for h in hdul] == [
                "PRIMARY",
                "OUTPUT_1_BRIGHT",
                "OUTPUT_2_BRIGHT",
                "OUTPUT_3_DARK",
                "OUTPUT_4_DARK",
                "YY_ARCSEC",
                "XX_ARCSEC",
            ]
            header = hdul[0].header
            assert header["ANGLE"] == 30.0
            assert header["WAVEL_M"] == pytest.approx(11e-6)
            assert header["STARMASK"] is True
            assert header["NULLFAC"] == pytest.approx(0.001)
            assert (
                hdul["OUTPUT_3_DARK"].header["QUANTITY"]
                == "On-sky transmission of dark output 3"
            )
            assert hdul["OUTPUT_3_DARK"].header["BUNIT"] == ""
            assert hdul["YY_ARCSEC"].header["BUNIT"] == "arcsec"
            assert "y coordinate" in hdul["YY_ARCSEC"].header["QUANTITY"]
            for name in cube.names:
                extname = f"{name.upper()}_ARCSEC" if name in ("yy", "xx") else name.upper()
                np.testing.assert_allclose(hdul[extname].data, cube[name])

        # the coordinates are the sky grid, not rotated with the screens
        axis = (np.arange(101) - 50) * 10.7 / 1000.0
        xx, yy = np.meshgrid(axis, axis, indexing="xy")
        np.testing.assert_allclose(cube["yy"], yy)
        np.testing.assert_allclose(cube["xx"], xx)

    @patch("modules.core.instrumental.transmission.fits.writeto")
    def test_override_stellar_mask_reduces_center_transmission(
        self, _mock_writeto, transmission_config
    ):
        instr = InstrumentDepTerms(
            transmission_config,
            sources_astroph={},
            sources_to_include=[],
        )

        cube = instr.generate_instrument_transmission(
            wavel_m=11e-6, override_stellar_mask=True, plot=False
        )
        center = cube.screen_shape[-1] // 2
        # the stellar mask applies to the dark outputs only
        assert cube["output_1_bright"][center, center] == pytest.approx(1.0, rel=1e-3)
        assert cube["output_3_dark"][center, center] == pytest.approx(0.001, abs=1e-3)
        assert cube["output_4_dark"][center, center] == pytest.approx(0.001, abs=1e-3)

    @pytest.mark.parametrize("wavel_m", [11e-6, "polychromatic"])
    @pytest.mark.parametrize("angle_deg", [0.0, 37.0, 90.0])
    @pytest.mark.parametrize("normalize", [True, False])
    def test_matches_baseline_cosine_sum(
        self, transmission_config, wavel_m, angle_deg, normalize
    ):
        """The separable |E|^2 computation equals the explicit sum over baselines
        R = sum_j A_j^2 + 2 sum_{j<k} A_j A_k cos(Δφ_jk + (2π/λ) b_jk · θ)."""
        import yaml

        from modules.utils.helpers.wavelengths import incident_cube_wavelengths

        n_pix = 51
        config = {
            **transmission_config,
            "onsky_scene": {**transmission_config["onsky_scene"], "n_pix": str(n_pix)},
        }
        instr = InstrumentDepTerms(config, sources_astroph={}, sources_to_include=[])
        cube = instr.generate_instrument_transmission(
            wavel_m=wavel_m, angle_deg=angle_deg, normalize=normalize, plot=False
        )

        with open(APERTURE_YAML, "r", encoding="utf-8") as file:
            array_def = yaml.safe_load(file)
        amps = np.array([a["amplitude"] for a in array_def["apertures"]], dtype=float)
        pos = np.array([[a["y_m"], a["x_m"]] for a in array_def["apertures"]])
        alpha = np.deg2rad(angle_deg)
        rot = np.array(
            [[np.cos(alpha), -np.sin(alpha)], [np.sin(alpha), np.cos(alpha)]]
        )
        pos = pos @ rot.T
        if wavel_m == "polychromatic":
            lam = incident_cube_wavelengths(config).to_value(u.m)
        else:
            lam = np.array([wavel_m])
        axis = (np.arange(n_pix) - n_pix // 2) * 10.7e-3 * np.pi / (180.0 * 3600.0)
        theta_x, theta_y = np.meshgrid(axis, axis, indexing="xy")
        k = (2.0 * np.pi / lam)[:, None, None]
        norm = np.sum(amps) ** 2 if normalize else 1.0
        names = ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]
        outputs = {o["name"]: o for o in array_def["outputs"]}
        for name in names:
            phi = np.deg2rad(outputs[name]["phase_vector_deg"])
            expected = np.full((lam.size, n_pix, n_pix), np.sum(amps**2))
            for j in range(len(amps)):
                for kk in range(j + 1, len(amps)):
                    b = pos[kk] - pos[j]
                    expected += (
                        2.0
                        * amps[j]
                        * amps[kk]
                        * np.cos(
                            phi[kk] - phi[j] + k * (b[0] * theta_y + b[1] * theta_x)
                        )
                    )
            expected /= norm
            got = cube[name] if wavel_m == "polychromatic" else cube[name][None]
            np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-12)


class TestDisperseAstroSignals:
    @patch("modules.core.instrumental.dispersion.DispersionLaw")
    @patch("modules.core.instrumental.dispersion.Detector")
    def test_disperse_populates_astroph_signal_per_output_channel(
        self, mock_detector_cls, mock_law_cls, disperse_config
    ):
        n_bins = 3
        footprint = np.ones((n_bins, 5, 5))
        n_pix_per_bin = np.sum(footprint, axis=(1, 2)) * u.pix

        mock_det = MagicMock()
        mock_det.n_pix_y = 5
        mock_det.n_pix_x = 5
        mock_det.num_wavel_bins = n_bins
        mock_det.footprint_cube = footprint
        mock_det.apply_qe.side_effect = lambda x: x * 0.8
        mock_detector_cls.return_value = mock_det

        mock_law = MagicMock()
        mock_law.make_footprint.return_value = footprint
        mock_law_cls.return_value = mock_law
        mock_law_cls.n_pix_per_bin.return_value = n_pix_per_bin

        wavel = np.array([5.0, 10.0, 15.0]) * u.um
        post_cube = np.array([[[10.0]], [[20.0]], [[30.0]]]) * u.ph / (u.um * u.s)
        post_cube = np.broadcast_to(post_cube, (3, 5, 5)).copy()

        instr = InstrumentDepTerms(
            disperse_config,
            sources_astroph={"star": {"wavel": wavel}},
            sources_to_include=["star"],
        )
        instr.prop_dict["star"] = {
            "wavel": wavel,
            "flux_cube_post_screen_post_aperture_ph_sec_um": _output_flux_dict(
                post_cube
            ),
        }
        for channel in instr.output_channels.values():
            channel.bin_centers = channel.bin_centers[:n_bins]
            channel.bin_widths = channel.bin_widths[:n_bins]

        # once, before the angle loop: detectors + footprints + wavelength solution
        instr.define_dispersion(plot=False)
        assert instr.dispersion_law is mock_law
        mock_law.write_wavel_solution.assert_called_once()

        instr.disperse_astro_signals(plot=False)

        channel = instr.output_channels["output_1_bright"]
        assert "star" in channel.astroph_signal
        sig = channel.astroph_signal["star"]
        assert len(sig["flux_astro_1d_interpolated_ph_sec_um"]) == n_bins
        assert sig["flux_astro_1d_interpolated_ph_sec_um"].unit.is_equivalent(
            u.ph / (u.um * u.s)
        )
        expected_pixel = (
            sig["flux_astro_1d_interpolated_ph_sec_wavel_bin"][0] / n_pix_per_bin[0]
        )
        assert np.isclose(
            sig["flux_astro_1d_interpolated_ph_sec_pixel"][0].value,
            expected_pixel.value,
        )
        assert mock_law.make_footprint.call_count == 4
        mock_law.make_footprint.assert_called_with(5, 5, n_bins)
        assert mock_det.set_footprint.call_count == 4

        # a second angle reuses the footprints: no new law, footprints or file
        instr.disperse_astro_signals(plot=False)
        assert mock_law_cls.call_count == 1
        assert mock_law.make_footprint.call_count == 4
        mock_law.write_wavel_solution.assert_called_once()

    def test_disperse_without_defined_dispersion_raises(self, disperse_config):
        instr = InstrumentDepTerms(
            disperse_config, sources_astroph={}, sources_to_include=[]
        )
        with pytest.raises(RuntimeError, match="define_dispersion_on_detectors"):
            instr.disperse_astro_signals(plot=False)

    def test_define_dispersion_sets_real_footprints(self, disperse_config):
        instr = InstrumentDepTerms(
            disperse_config, sources_astroph={}, sources_to_include=[]
        )
        instr.define_dispersion(plot=False)
        n_bins = _geometric_n_bins(4.0, 18.0, 20.0)
        assert isinstance(instr.dispersion_law, DispersionLaw)
        for channel in instr.output_channels.values():
            det = channel.detector
            assert isinstance(det, Detector)
            assert det.footprint_cube.shape == (n_bins, 400, 400)
            assert det.footprint_bbox() == (
                100,
                103,
                300,
                int(np.ceil(300 + n_bins * 2.2)),
            )


class TestDetector:
    def test_init_parses_detector_geometry(self, detector_geometry_config):
        det = Detector(config=detector_geometry_config, num_wavel_bins=17)
        # a single "size" gives a square array
        assert det.shape == (400, 400)
        assert det.pitch_pix == 25.0
        assert det.num_wavel_bins == 17
        assert det.quantum_efficiency == 0.8

    def test_init_parses_rectangular_geometry(self, rectangular_geometry_config):
        det = Detector(config=rectangular_geometry_config, num_wavel_bins=17)
        assert (det.n_pix_y, det.n_pix_x) == (64, 300)
        assert det.shape == (64, 300)

    def test_missing_size_raises(self, detector_geometry_config):
        config = {"detector": dict(detector_geometry_config["detector"])}
        del config["detector"]["size"]
        with pytest.raises(KeyError, match="size_y and size_x"):
            Detector(config=config, num_wavel_bins=3)

    def test_rectangular_expose_and_footprint(self, rectangular_geometry_config):
        n_bins = 17
        det = Detector(config=rectangular_geometry_config, num_wavel_bins=n_bins)
        law = DispersionLaw(rectangular_geometry_config)
        cube = law.make_footprint(det.n_pix_y, det.n_pix_x, n_bins)
        det.set_footprint(cube)

        assert cube.shape == (n_bins, 64, 300)
        assert det.footprint_bbox() == (30, 33, 20, int(np.ceil(20 + n_bins * 2.2)))
        signal = {
            "star": {
                "flux_astro_1d_interpolated_ph_sec_pixel": np.ones(n_bins)
                * u.ph
                / (u.s * u.pix)
            }
        }
        frames = det.expose(signal, 1.0 * u.s)
        assert frames.source_e["star"].shape == (64, 300)
        assert frames.systematics_e.shape == (64, 300)

    def test_set_footprint_rejects_wrong_grid(self, rectangular_geometry_config):
        det = Detector(config=rectangular_geometry_config, num_wavel_bins=3)
        with pytest.raises(ValueError, match="does not match"):
            det.set_footprint(np.zeros((3, 300, 64)))


class TestDispersionLaw:
    def test_make_footprint_stores_expected_cube(self, detector_geometry_config):
        law = DispersionLaw(detector_geometry_config)
        det = Detector(config=detector_geometry_config, num_wavel_bins=3)
        cube = law.make_footprint(det.n_pix_y, det.n_pix_x, det.num_wavel_bins)
        det.set_footprint(cube)

        assert cube.shape == (3, 400, 400)
        assert cube.dtype == float
        assert np.min(cube) >= 0.0
        assert np.max(cube) <= 1.0

        expected_sum = law.pix_spectral_width * law.pix_per_wavel_bin
        for wbin in range(det.num_wavel_bins):
            assert np.isclose(cube[wbin].sum(), expected_sum)

        rows = slice(100, 100 + law.pix_spectral_width)
        assert np.allclose(cube[0, rows, 300], 1.0)
        assert np.allclose(cube[0, rows, 301], 1.0)
        assert np.allclose(cube[0, rows, 302], 0.2)

    def test_trace_start_defaults_and_reads_config(
        self, detector_geometry_config, rectangular_geometry_config
    ):
        assert DispersionLaw(detector_geometry_config).starting_pixel.tolist() == [
            100.0,
            300.0,
        ]
        assert DispersionLaw(rectangular_geometry_config).starting_pixel.tolist() == [
            30.0,
            20.0,
        ]
        # an explicit argument wins over the config
        law = DispersionLaw(rectangular_geometry_config, starting_pixel=(5.0, 6.0))
        assert law.starting_pixel.tolist() == [5.0, 6.0]

    @pytest.mark.parametrize(
        ("n_pix_y", "n_pix_x", "n_bins"),
        [
            (400, 400, 60),  # runs off the right edge: 300 + 60 * 2.2 = 432
            (101, 400, 3),  # rows 100..102 do not fit in 101 rows
        ],
    )
    def test_trace_off_detector_raises(
        self, detector_geometry_config, n_pix_y, n_pix_x, n_bins
    ):
        law = DispersionLaw(detector_geometry_config)
        with pytest.raises(ValueError, match="does not fit"):
            law.make_footprint(n_pix_y, n_pix_x, n_bins)

    def test_trace_touching_column_zero_raises(self, rectangular_geometry_config):
        # the first bin's start edge is column ceil(x0) - 1, which is -1 for x0 = 0
        law = DispersionLaw(rectangular_geometry_config, starting_pixel=(30.0, 0.0))
        with pytest.raises(ValueError, match="does not fit"):
            law.make_footprint(64, 300, 3)

    # pix_per_wavel_bin < 1 is excluded: bins inside a single pixel are mis-weighted
    # by both methods (differently)
    @pytest.mark.parametrize("pix_per_wavel_bin", ["2.2", "1.0", "1.3", "3.7"])
    @pytest.mark.parametrize(("n_pix_y", "n_pix_x"), [(400, 400), (120, 400)])
    def test_sparse_footprint_matches_dense(
        self, detector_geometry_config, pix_per_wavel_bin, n_pix_y, n_pix_x
    ):
        config = {
            **detector_geometry_config,
            "detector": {
                **detector_geometry_config["detector"],
                "pix_per_wavel_bin": pix_per_wavel_bin,
            },
        }
        law = DispersionLaw(config)
        n_bins = 17
        dense = law.make_footprint(n_pix_y, n_pix_x, n_bins)
        sparse = _make_footprint_sparse(law, n_pix_y, n_pix_x, n_bins)

        assert np.allclose(sparse.toarray().reshape(n_bins, n_pix_y, n_pix_x), dense)
        assert u.allclose(
            np.asarray(sparse.sum(axis=1)).ravel() * u.pix,
            DispersionLaw.n_pix_per_bin(dense),
        )
        assert np.allclose(
            np.asarray(sparse.sum(axis=0)).reshape(n_pix_y, n_pix_x),
            DispersionLaw.footprint_image(dense),
        )

        rng = np.random.default_rng(0)
        image = rng.normal(size=(n_pix_y, n_pix_x))
        assert np.allclose(
            sparse @ image.ravel(),
            DispersionLaw.weighted_sum_per_bin(dense, image),
        )


def _box_sum(det, image):
    """Per-bin box sum of a 2D image, as in extract_spectra_from_readouts."""
    bin_map = det.bin_index_map()
    on_footprint = bin_map >= 0
    return np.bincount(
        bin_map[on_footprint],
        weights=image[on_footprint],
        minlength=det.num_wavel_bins,
    )


class _ScaleEffect(DetectorEffect):
    """Toy multiplicative effect."""

    name = "toy_scale"

    def apply(self, frames, readout_index):
        for name in frames.source_e:
            frames.source_e[name] *= 2.0
        frames.systematics_e *= 2.0


class _RecordTotalEffect(DetectorEffect):
    """Toy light-dependent effect: remembers the previous readout's total charge."""

    name = "toy_record"

    def __init__(self, config):
        super().__init__(config)
        self.previous_total = None
        self.seen = []

    def apply(self, frames, readout_index):
        self.seen.append((readout_index, self.previous_total))
        self.previous_total = frames.total_e.sum()

    def reset(self):
        self.previous_total = None


class TestDetectorEffects:
    @pytest.fixture
    def channel_with_signal(self, detector_geometry_config):
        """One channel with a footprint and equal per-bin star signal."""
        channel = OutputChannel(name="output_3_dark")
        n_bins = 3
        det = _attach_detector_footprint(
            channel, detector_geometry_config, n_bins=n_bins
        )
        # equal signal in every bin
        channel.astroph_signal["star"] = {
            "flux_astro_1d_interpolated_ph_sec_pixel": np.full(n_bins, 5.0)
            * u.ph
            / (u.s * u.pix)
        }
        return channel, det

    def test_expose_paints_per_bin_signal_onto_footprint(self, channel_with_signal):
        channel, det = channel_with_signal
        frames = det.expose(channel.astroph_signal, 10.0 * u.s)

        star = frames.source_e["star"]
        # equal per-pixel signal in every bin: frame = s * t * (footprint summed over
        # bins)
        assert np.allclose(
            star, 5.0 * 10.0 * DispersionLaw.footprint_image(det.footprint_cube)
        )
        npix = DispersionLaw.n_pix_per_bin(det.footprint_cube).value
        assert np.isclose(star.sum(), np.sum(npix) * 5.0 * 10.0)
        assert np.all(frames.systematics_e == 0.0)

    def test_box_sum_conserves_total_for_unequal_bins(self, channel_with_signal):
        channel, det = channel_with_signal
        channel.astroph_signal["star"]["flux_astro_1d_interpolated_ph_sec_pixel"] = (
            np.array([1.0, 4.0, 9.0]) * u.ph / (u.s * u.pix)
        )
        frames = det.expose(channel.astroph_signal, 1.0 * u.s)
        spectrum = _box_sum(det, frames.source_e["star"])
        npix = DispersionLaw.n_pix_per_bin(det.footprint_cube).value
        assert np.isclose(spectrum.sum(), np.sum(npix * [1.0, 4.0, 9.0]))

    @patch("modules.core.instrumental.effects.fits.getdata")
    def test_additive_map_lands_only_in_systematics(
        self, mock_getdata, channel_with_signal
    ):
        channel, det = channel_with_signal
        hot_map = np.zeros((400, 400))
        # only under wavelength bin 0 footprint (cols 300-301), not bin 1 (starts
        # ~302.2)
        hot_map[100:103, 300:302] = 2.0
        mock_getdata.return_value = hot_map
        config = {
            "detector_systematics_switchboard": {"bias": "True"},
            "detector_systematics_params": {"dc_2d_file": "/tmp/bias.fits"},
        }
        effects = build_detector_effects(config)
        assert [type(e) for e in effects] == [BiasEffect]
        mock_getdata.assert_called_once_with("/tmp/bias.fits")

        frames = det.expose(channel.astroph_signal, 1.0 * u.s)
        star_before = frames.source_e["star"].copy()
        effects[0].apply(frames, 0)

        assert np.array_equal(frames.source_e["star"], star_before)
        assert np.array_equal(frames.systematics_e, hot_map)
        systematics = _box_sum(det, frames.systematics_e)
        assert np.isclose(systematics[0], hot_map.sum())
        assert np.allclose(systematics[1:], 0.0)

    def test_multiplicative_effect_scales_sources_and_systematics(self):
        frames = DetectorFrames(
            source_e={"star": np.ones((2, 2))}, systematics_e=np.full((2, 2), 3.0)
        )
        _ScaleEffect({}).apply(frames, 0)
        assert np.all(frames.source_e["star"] == 2.0)
        assert np.all(frames.systematics_e == 6.0)
        assert np.all(frames.total_e == 8.0)

    def test_light_dependent_effect_sees_total_and_is_cleared_by_reset(
        self, channel_with_signal
    ):
        channel, det = channel_with_signal
        effect = _RecordTotalEffect({})
        expose_plus_detector_effects(
            {channel.name: channel}, [effect], t_frame=1.0 * u.s, n_readouts=2
        )
        total = det.expose(channel.astroph_signal, 1.0 * u.s).total_e.sum()
        assert effect.seen[0] == (0, None)
        assert effect.seen[1][0] == 1
        assert np.isclose(effect.seen[1][1], total)

        effect.reset()
        assert effect.previous_total is None

    def test_expose_plus_detector_effects_stores_one_frame_set_per_readout(
        self, channel_with_signal
    ):
        channel, det = channel_with_signal
        expose_plus_detector_effects(
            {channel.name: channel}, [], t_frame=1.0 * u.s, n_readouts=3,
            dc_rates=[0.1, 0.5],
        )
        expected = det.expose(channel.astroph_signal, 1.0 * u.s)
        # one list of readouts per dark-current value
        assert len(channel.readout_frames) == 2
        for i_dc, frames_list in enumerate(channel.readout_frames):
            assert len(frames_list) == 3
            for frames in frames_list:
                assert frames.channel_name == channel.name
                assert frames.dc_index == i_dc
                assert frames.dc_rate_e_pix_s == [0.1, 0.5][i_dc]
                assert np.array_equal(
                    frames.source_e["star"], expected.source_e["star"]
                )
        # the DC slices are independent copies
        assert (
            channel.readout_frames[0][0].systematics_e
            is not channel.readout_frames[1][0].systematics_e
        )

    @patch("modules.core.instrumental.effects.fits.getdata")
    def test_build_detector_effects_uses_flags_in_signal_chain_order(
        self, mock_getdata, caplog
    ):
        mock_getdata.return_value = np.zeros((4, 4))
        config = {
            "detector": {"read_noise": "6.0"},
            "detector_systematics_switchboard": {
                # listed out of order on purpose; False and unset are off
                "read_noise": "True",
                "multiplicative_stateful_gain_variability": "yes",
                "additive_stateful_persistence": "True",
                "shot_noise": "True",
                "hot_pixels": "1",
                "additive_stateless_dark_current": "True",
                "cosmic_rays": "False",
            },
        }
        with caplog.at_level("INFO"):
            effects = build_detector_effects(config)
        assert [e.name for e in effects] == [
            "hot_pixels",
            "additive_stateful_persistence",
            "shot_noise",
            "multiplicative_stateful_gain_variability",
            "additive_stateless_dark_current",
            "read_noise",
        ]
        assert "cosmic_rays" in caplog.text  # listed as off
        assert "noiseless" not in caplog.text

    def test_build_detector_effects_rejects_old_section(self):
        with pytest.raises(ValueError, match="split in two"):
            build_detector_effects({"detector_systematics": {"shot_noise": "True"}})

    def test_build_detector_effects_rejects_map_path_in_switchboard(self):
        with pytest.raises(ValueError, match="detector_systematics_params"):
            build_detector_effects(
                {"detector_systematics_switchboard": {"dc_2d_file": "/tmp/bias.fits"}}
            )

    def test_build_detector_effects_rejects_old_enabled_list(self):
        with pytest.raises(ValueError, match="no longer used"):
            build_detector_effects({"detector_systematics_switchboard": {"enabled": "hot_pixels"}})

    def test_build_detector_effects_rejects_bad_flag_and_warns_unknown_key(
        self, caplog
    ):
        with pytest.raises(ValueError, match="True or False"):
            build_detector_effects({"detector_systematics_switchboard": {"shot_noise": "maybe"}})
        with caplog.at_level("WARNING"):
            build_detector_effects(
                {"detector_systematics_switchboard": {"nope": "True", "my_amplitude_e": "5.0"}}
            )
        assert "nope = True: no detector effect is registered" in caplog.text
        # an effect parameter is not mistaken for a misspelt flag
        assert "my_amplitude_e" not in caplog.text
        # no noise effect on: warned that the readouts are noiseless
        assert "noiseless" in caplog.text

    def test_build_detector_effects_empty_by_default(self):
        effects = build_detector_effects({})
        assert isinstance(effects, list) and not effects


class TestDetectorReadouts:
    @pytest.fixture
    def channels_with_frames(self, detector_geometry_config):
        """Four channels with footprints and readout frames already applied."""
        config = {"detector": {**detector_geometry_config["detector"], "gain": "2.0"}}
        channels = {}
        for i, name in enumerate(
            ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]
        ):
            channel = OutputChannel(name=name)
            _attach_detector_footprint(channel, config, n_bins=3)
            channel.astroph_signal["star"] = {
                "flux_astro_1d_interpolated_ph_sec_pixel": np.array([1.0, 4.0, 9.0])
                * (i + 1)
                * u.ph
                / (u.s * u.pix)
            }
            channels[name] = channel
        expose_plus_detector_effects(channels, [], t_frame=10.0 * u.s, n_readouts=2)
        return channels

    def test_bin_index_map_assigns_shared_pixel_to_majority_bin(
        self, detector_geometry_config
    ):
        channel = OutputChannel(name="x")
        det = _attach_detector_footprint(channel, detector_geometry_config, n_bins=3)
        bin_map = det.bin_index_map()
        # bin 0 covers cols 300-301 fully and 0.2 of col 302; bin 1 covers 0.8 of col
        # 302
        assert np.all(bin_map[100:103, 300:302] == 0)
        assert np.all(bin_map[100:103, 302] == 1)
        assert np.all(bin_map[:100] == -1)
        assert np.all(bin_map[:, :299] == -1)

    def test_write_full_frame_produces_one_hdu_per_channel(
        self, channels_with_frames, tmp_path
    ):
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(
            channels_with_frames,
            file_name,
            t_frame=10.0 * u.s,
            header_cards={"QE": 0.8},
            cutout=False,
        )
        with fits.open(file_name) as hdul:
            assert [h.name for h in hdul[1:]] == [
                "CH1BR",
                "CH2BR",
                "CH3DK",
                "CH4DK",
            ]
            assert hdul[0].header["TFRAME"] == 10.0
            assert hdul[0].header["QE"] == 0.8
            hdu = hdul["CH3DK"]
            # (dark-current values, components, readouts, y, x)
            assert hdu.data.shape == (1, 2, 2, 400, 400)
            assert (hdu.header["Y0"], hdu.header["X0"]) == (0, 0)
            assert hdu.header["BUNIT"] == "adu"
            assert (hdu.header["NDC"], hdu.header["DC0"]) == (1, 0.0)
            assert hdu.header["NCOMP"] == 2
            assert [hdu.header[f"COMP{i}"] for i in range(2)] == [
                "star",
                SYSTEMATICS_KEY,
            ]
            frames = channels_with_frames["output_3_dark"].readout_frames[0][0]
            assert np.allclose(hdu.data[0, 0, 0], frames.source_e["star"] / 2.0)

    def test_write_cutout_keeps_only_trace_bbox(self, channels_with_frames, tmp_path):
        file_name = str(tmp_path / "readouts_cutout.fits")
        write_detector_readouts(channels_with_frames, file_name, t_frame=10.0 * u.s)
        channel = channels_with_frames["output_3_dark"]
        y0, y1, x0, x1 = channel.detector.footprint_bbox()
        # 3 rows from y=100; bins span x = 300 .. 306.6
        assert (y0, y1, x0, x1) == (100, 103, 300, 307)
        with fits.open(file_name) as hdul:
            hdu = hdul["CH3DK"]
            assert hdu.data.shape == (1, 2, 2, 3, 7)
            assert (hdu.header["Y0"], hdu.header["X0"]) == (100, 300)
            assert (hdu.header["FULLNY"], hdu.header["FULLNX"]) == (400, 400)
            full = channel.readout_frames[0][0].source_e["star"] / 2.0
            assert np.allclose(hdu.data[0, 0, 0], full[y0:y1, x0:x1])
            # nothing illuminated outside the cutout
            assert np.isclose(hdu.data[0, 0, 0].sum(), full.sum())

    @pytest.mark.parametrize("method", ["sharp_birchall", "box_sum"])
    def test_extract_from_cutout_matches_full_frame(
        self,
        channels_with_frames,
        tmp_path,
        method,
        detector_geometry_config,
        make_extraction_kwargs,
    ):
        cutout_file = str(tmp_path / "cutout.fits")
        full_file = str(tmp_path / "full.fits")
        write_detector_readouts(channels_with_frames, cutout_file, t_frame=10.0 * u.s)
        write_detector_readouts(
            channels_with_frames, full_file, t_frame=10.0 * u.s, cutout=False
        )
        kwargs = {
            "method": method,
            **make_extraction_kwargs(detector_geometry_config),
        }
        from_full = extract_spectra_from_readouts(
            channels_with_frames, full_file, **kwargs
        )
        errors_full = {
            n: ch.extracted_error_adu for n, ch in channels_with_frames.items()
        }
        from_cutout = extract_spectra_from_readouts(
            channels_with_frames, cutout_file, **kwargs
        )
        for ch_name, spectra in from_full.items():
            for comp, spectrum in spectra.items():
                assert u.allclose(from_cutout[ch_name][comp], spectrum)
            assert u.allclose(
                channels_with_frames[ch_name].extracted_error_adu,
                errors_full[ch_name],
            )

    @staticmethod
    def _ramp_channels(
        detector_geometry_config, read_noise="6.0", dc_rates=None, effects=None
    ):
        config = {
            "detector": {
                **detector_geometry_config["detector"],
                "gain": "2.0",
                "read_noise": read_noise,
            }
        }
        channels = {}
        for name in [
            "output_1_bright",
            "output_2_bright",
            "output_3_dark",
            "output_4_dark",
        ]:
            channel = OutputChannel(name=name)
            _attach_detector_footprint(channel, config, n_bins=3)
            channel.astroph_signal["star"] = {
                "flux_astro_1d_interpolated_ph_sec_pixel": np.array([1.0, 4.0, 9.0])
                * u.ph
                / (u.s * u.pix)
            }
            channels[name] = channel
        # systematics grow with readout index, so readouts differ
        expose_plus_detector_effects(
            channels,
            [_ReadoutRampEffect({})] + list(effects or []),
            t_frame=10.0 * u.s,
            n_readouts=3,
            dc_rates=dc_rates,
        )
        return channels

    def test_box_sum_keeps_readout_axis_and_conserves_total(
        self, detector_geometry_config, tmp_path, make_extraction_kwargs
    ):
        channels = self._ramp_channels(detector_geometry_config)
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(channels, file_name, t_frame=10.0 * u.s)
        extracted = extract_spectra_from_readouts(
            channels,
            file_name,
            method="box_sum",
            **make_extraction_kwargs(detector_geometry_config),
        )

        channel = channels["output_3_dark"]
        star = extracted["output_3_dark"]["star"]
        systematics = extracted["output_3_dark"][SYSTEMATICS_KEY]
        assert star.unit == u.adu
        # (n_dc, n_readouts, n_cols): trace columns 300-306 (3 bins x 2.2 pix)
        assert star.shape == (1, 3, 7)
        np.testing.assert_allclose(channel.extracted_x_col_pix, 300.5 + np.arange(7))
        np.testing.assert_allclose(channel.extracted_npix_eff, 3.0)  # rows summed
        assert channel.subsidiary_spectra_adu["star"] is star
        assert channel.extracted_vark_adu2 is None
        error = channel.extracted_error_adu.value
        for i, frames in enumerate(channel.readout_frames[0]):
            # box-sum error: the weight variance (Poisson + read noise 6 e-, gain 2)
            # summed over the box rows
            variance = frames.recorded_e[100:103, 300:307] / 4.0 + 9.0
            np.testing.assert_allclose(error[0, i], np.sqrt(variance.sum(axis=0)))
            image_adu = frames.source_e["star"] / 2.0
            assert np.isclose(star.value[0, i].sum(), image_adu.sum())
            # box sum: each column is the sum of the trace rows 100-102
            np.testing.assert_allclose(
                star.value[0, i], image_adu[100:103, 300:307].sum(axis=0)
            )
            assert np.isclose(
                systematics.value[0, i].sum(),
                (frames.systematics_e[100:103, 300:307] / 2.0).sum(),
            )
        assert systematics.value[0, 0].sum() < systematics.value[0, 2].sum()

    def test_sharp_birchall_matches_gaussian_profile_solution_per_dc(
        self, detector_geometry_config, tmp_path, make_extraction_kwargs
    ):
        dc_rates = [0.1, 0.5]
        channels = self._ramp_channels(
            detector_geometry_config,
            read_noise="6.0",
            dc_rates=dc_rates,
            effects=[AdditiveStatelessDarkCurrent({})],
        )
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(channels, file_name, t_frame=10.0 * u.s)
        kwargs = make_extraction_kwargs(detector_geometry_config, sigma_y=0.5)
        extracted = extract_spectra_from_readouts(
            channels, file_name, dc_rates=dc_rates, **kwargs
        )

        channel = channels["output_3_dark"]
        star = extracted["output_3_dark"]["star"]
        systematics = extracted["output_3_dark"][SYSTEMATICS_KEY]
        error = channel.extracted_error_adu
        assert star.shape == systematics.shape == error.shape == (2, 3, 7)
        assert set(extracted["output_3_dark"]) == {"star", SYSTEMATICS_KEY}
        assert error.unit == u.adu
        assert channel.extracted_vark_adu2.shape == (2, 3, 7)

        # the Gaussian profile across the 3 trace rows (cutout rows = trace rows)
        y0, y1, x0, x1 = channel.detector.footprint_bbox()
        rows = np.arange(y0, y1)
        sig = 0.5
        p = ndtr((rows + 1 - 101.5) / sig) - ndtr((rows - 101.5) / sig)
        phi = (p / p.sum())[:, None]
        np.testing.assert_allclose(channel.extracted_npix_eff, 1.0 / np.sum(phi**2))
        gain, t, rn = 2.0, 10.0, 6.0
        for i_dc, dc in enumerate(dc_rates):
            for i, frames in enumerate(channel.readout_frames[i_dc]):
                star_adu = frames.source_e["star"][y0:y1, x0:x1] / gain
                # the systematics are the readout ramp plus the dark charge
                sys_adu = frames.systematics_e[y0:y1, x0:x1] / gain
                sys0_adu = channel.readout_frames[0][i].systematics_e[y0:y1, x0:x1] / gain
                np.testing.assert_allclose(
                    sys_adu - sys0_adu, (dc - dc_rates[0]) * t / gain
                )
                # noiseless frames: the weights' variance is that of the recorded
                # (= expected) charge, dark charge included
                total_e = frames.total_e[y0:y1, x0:x1]
                sigma2 = total_e / gain**2 + (rn / gain) ** 2
                # per column: flux = sum(phi D / s^2) / sum(phi^2 / s^2),
                # error^2 = 1 / sum(phi^2 / s^2): no rebinning, no bin fractions
                denom = np.sum(phi**2 / sigma2, axis=0)
                np.testing.assert_allclose(
                    star.value[i_dc, i], np.sum(phi * star_adu / sigma2, axis=0) / denom
                )
                np.testing.assert_allclose(
                    systematics.value[i_dc, i],
                    np.sum(phi * sys_adu / sigma2, axis=0) / denom,
                )
                np.testing.assert_allclose(error.value[i_dc, i] ** 2, 1.0 / denom)
        # more dark current, larger errors
        assert np.all(error.value[1] > error.value[0])

    def test_sharp_birchall_conserves_flux_on_matching_two_row_trace(
        self, detector_geometry_config, tmp_path, make_extraction_kwargs
    ):
        # a 2-row top-hat trace (rows 100-101): the Gaussian centred on the row
        # boundary (y = 101) with sigma 0.2 matches it to ~2 Phi(-1/sigma) = 6e-7
        config = {
            "detector": {
                **detector_geometry_config["detector"],
                "pix_spectral_width": "2",
                "gain": "2.0",
                "read_noise": "6.0",
            }
        }
        channels = {}
        for name in ["output_1_bright", "output_2_bright", "output_3_dark", "output_4_dark"]:
            channel = OutputChannel(name=name)
            _attach_detector_footprint(channel, config, n_bins=5)
            # the same rate in every bin: interior columns are identical
            channel.astroph_signal["star"] = {
                "flux_astro_1d_interpolated_ph_sec_pixel": np.full(5, 50.0)
                * u.ph
                / (u.s * u.pix)
            }
            channels[name] = channel
        expose_plus_detector_effects(channels, [], t_frame=10.0 * u.s, n_readouts=1)
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(channels, file_name, t_frame=10.0 * u.s)
        extracted = extract_spectra_from_readouts(
            channels,
            file_name,
            **make_extraction_kwargs(config, n_bins=5, center_y=101.0, sigma_y=0.2),
        )
        channel = channels["output_3_dark"]
        star = extracted["output_3_dark"]["star"].value[0, 0]
        image_adu = channel.readout_frames[0][0].source_e["star"] / 2.0
        # flux: each column's total, to the profile-mismatch bias
        np.testing.assert_allclose(star, image_adu.sum(axis=0)[300:311], rtol=1e-5)
        np.testing.assert_allclose(star.sum(), image_adu.sum(), rtol=1e-5)
        # no zigzag: equal signal in the full columns gives equal errors
        # (the end column 310 is only partly illuminated)
        error = channel.extracted_error_adu.value[0, 0]
        np.testing.assert_allclose(error[:-1], error[0], rtol=1e-12)

    def test_extraction_does_not_use_the_footprint(
        self, channels_with_frames, tmp_path, detector_geometry_config, make_extraction_kwargs
    ):
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(channels_with_frames, file_name, t_frame=10.0 * u.s)
        # take away everything the simulator knows about the bins
        for channel in channels_with_frames.values():
            channel.detector.footprint_cube = None
            channel.detector.bin_index_map = None
        for method in ("sharp_birchall", "box_sum"):
            extracted = extract_spectra_from_readouts(
                channels_with_frames,
                file_name,
                method=method,
                **make_extraction_kwargs(detector_geometry_config),
            )
            assert extracted["output_3_dark"]["star"].shape == (1, 2, 7)

    def test_unknown_extraction_method_raises(
        self, channels_with_frames, tmp_path, detector_geometry_config, make_extraction_kwargs
    ):
        file_name = str(tmp_path / "readouts.fits")
        write_detector_readouts(channels_with_frames, file_name, t_frame=10.0 * u.s)
        with pytest.raises(ValueError, match="Unknown extraction method"):
            extract_spectra_from_readouts(
                channels_with_frames,
                file_name,
                method="nope",
                **make_extraction_kwargs(detector_geometry_config),
            )


class TestTrueReadouts:
    """True readouts (all ADU contributions summed) and the per-source 'perfect' file."""

    def test_true_readout_is_sum_of_per_source_frames(
        self, detector_geometry_config, tmp_path
    ):
        channels = TestDetectorReadouts._ramp_channels(detector_geometry_config)
        perfect = str(tmp_path / "perfect.fits")
        write_detector_readouts(channels, perfect, t_frame=10.0 * u.s)
        written = write_true_readouts(
            channels,
            lambda ch: str(tmp_path / f"true_{ch}.fits"),
            t_frame=10.0 * u.s,
            header_cards={"ANGLE": 30.0},
        )
        # one file per channel
        assert set(written) == set(channels)
        with fits.open(perfect) as hdul:
            assert hdul[0].header["PERFECT"] is True
            assert hdul["CH3DK"].header["PERFECT"] is True
            # (n_dc, n_comp, n_read, ny, nx)
            per_source = np.asarray(hdul["CH3DK"].data)
            y0x0 = (hdul["CH3DK"].header["Y0"], hdul["CH3DK"].header["X0"])
        with fits.open(written["output_3_dark"]) as hdul:
            header = hdul[0].header
            assert header["TRUERDT"] is True
            assert header["NOISY"] is False
            assert header["CHANNEL"] == "CH3DK"
            assert header["ANGLE"] == 30.0
            assert (header["Y0"], header["X0"]) == y0x0
            assert any("No noise" in str(c) for c in header["COMMENT"])
            # no noise drawn: recorded = expected = the sum of the components
            np.testing.assert_allclose(hdul[0].data, per_source.sum(axis=1))
            np.testing.assert_allclose(hdul["EXPECTED"].data, per_source.sum(axis=1))

    def test_extraction_of_true_readout_and_sim_truth(
        self, detector_geometry_config, tmp_path, make_extraction_kwargs, caplog
    ):
        channels = TestDetectorReadouts._ramp_channels(
            detector_geometry_config, dc_rates=[0.1, 0.5]
        )
        perfect = str(tmp_path / "perfect.fits")
        write_detector_readouts(channels, perfect, t_frame=10.0 * u.s)
        true_files = write_true_readouts(
            channels, lambda ch: str(tmp_path / f"true_{ch}.fits"), t_frame=10.0 * u.s
        )
        with caplog.at_level("WARNING"):
            extracted = extract_spectra_from_readouts(
                channels,
                perfect,
                dc_rates=[0.1, 0.5],
                true_readout_files=true_files,
                **make_extraction_kwargs(detector_geometry_config),
            )
        assert "differs from the sum" not in caplog.text
        channel = channels["output_3_dark"]
        # linear extraction: true readout spectrum = sum of the per-source spectra
        summed = sum(spec.value for spec in extracted["output_3_dark"].values())
        assert channel.extracted_readout_adu.shape == (2, 3, 7)
        np.testing.assert_allclose(channel.extracted_readout_adu.value, summed)
        # sim truth: per-source column sums of the noiseless frames, no extraction
        with fits.open(perfect) as hdul:
            data = np.asarray(hdul["CH3DK"].data)
            comps = [hdul["CH3DK"].header[f"COMP{i}"] for i in range(data.shape[1])]
        for i, comp in enumerate(comps):
            np.testing.assert_allclose(
                channel.sim_truth_adu[comp].value, data[:, i].sum(axis=-2)
            )

    @pytest.mark.parametrize("method", ["sharp_birchall", "box_sum"])
    def test_noisy_true_readout_scatter_matches_analytic_error(
        self, tmp_path, make_extraction_kwargs, method, caplog
    ):
        # small detector, one channel, many readouts: shot noise of star + dark
        # charge, and read noise, drawn on the 2D frames
        config = {
            "detector": {
                "size_y": "64",
                "size_x": "300",
                "trace_start_pixel": "30, 20",
                "pitch_pix": "25",
                "pix_per_wavel_bin": "2.2",
                "pix_spectral_width": "3",
                "quantum_efficiency": "0.8",
                "gain": "2.0",
                "read_noise": "5.0",
            },
            "detector_systematics_switchboard": {
                "seed": "11",
                "additive_stateless_dark_current": "True",
                "shot_noise": "True",
                "read_noise": "True",
            },
        }
        channel = OutputChannel(name="output_3_dark")
        _attach_detector_footprint(channel, config, n_bins=3)
        channel.astroph_signal["star"] = {
            "flux_astro_1d_interpolated_ph_sec_pixel": np.array([20.0, 40.0, 60.0])
            * u.ph
            / (u.s * u.pix)
        }
        channels = {channel.name: channel}
        effects = build_detector_effects(config)
        for effect in effects:
            effect.begin_angle(0)
        expose_plus_detector_effects(
            channels, effects, t_frame=10.0 * u.s, n_readouts=60, dc_rates=[0.0, 5.0]
        )
        perfect = str(tmp_path / "perfect.fits")
        write_detector_readouts(channels, perfect, t_frame=10.0 * u.s)
        true_files = write_true_readouts(
            channels, lambda ch: str(tmp_path / f"true_{ch}.fits"), t_frame=10.0 * u.s
        )
        with fits.open(true_files[channel.name]) as hdul:
            assert hdul[0].header["NOISY"] is True
            assert not np.array_equal(hdul[0].data, hdul["EXPECTED"].data)
        with caplog.at_level("INFO"):
            extracted = extract_spectra_from_readouts(
                channels,
                perfect,
                method=method,
                true_readout_files=true_files,
                noise_model={"shot_noise": True, "read_noise_e": 5.0},
                **make_extraction_kwargs(config, center_y=31.5),
            )
        assert "rms of (measured - expected) / analytic error" in caplog.text
        expected = sum(spec.value for spec in extracted[channel.name].values())
        measured = channel.extracted_readout_adu.value
        sigma = channel.extracted_error_analytic_adu.value
        assert measured.shape == expected.shape == sigma.shape == (2, 60, 7)
        for i_dc in range(2):
            pulls = (measured[i_dc] - expected[i_dc]) / sigma[i_dc]
            # 420 samples: the scatter matches the analytic error to a few percent
            assert np.sqrt(np.mean(pulls**2)) == pytest.approx(1.0, abs=0.1)
            assert abs(np.mean(pulls)) < 0.2
        # more dark current: more noise
        assert np.all(sigma[1] > sigma[0])
        # the extraction's own error (from the recorded frame) is close to it
        np.testing.assert_allclose(
            channel.extracted_error_adu.value, sigma, rtol=0.2
        )

    def test_effect_maps_have_true_readout_then_each_effect_by_name(
        self, detector_geometry_config, tmp_path
    ):
        config = {
            "detector": {**detector_geometry_config["detector"], "read_noise": "4.0"},
            "detector_systematics_switchboard": {"seed": "3"},
        }
        effects = [
            AdditiveStatelessDarkCurrent(config),
            _HalfGainEffect(config),
            ShotNoiseEffect(config),
            ReadNoiseEffect(config),
        ]
        for effect in effects:
            effect.begin_angle(0)
        channels = TestDetectorReadouts._ramp_channels(
            detector_geometry_config, dc_rates=[0.0, 2.0], effects=effects
        )
        effect_files = {}
        true_files = write_true_readouts(
            channels,
            lambda ch: str(tmp_path / f"true_{ch}.fits"),
            t_frame=10.0 * u.s,
            header_cards={"ANGLE": 30.0},
            effects_file_name_for_channel=lambda ch: effect_files.setdefault(
                ch, str(tmp_path / f"effects_{ch}.fits")
            ),
        )
        assert set(effect_files) == {"CH1BR", "CH2BR", "CH3DK", "CH4DK"}
        with fits.open(true_files["output_3_dark"]) as hdul:
            true_readout = np.asarray(hdul[0].data)
        names = ["true_readout", "toy_ramp", "additive_stateless_dark_current",
                 "toy_half_gain",
                 "shot_noise", "read_noise"]
        kinds = ["true_readout", "additive", "additive", "multiplicative",
                 "additive", "additive"]
        with fits.open(effect_files["CH3DK"]) as hdul:
            primary = hdul[0].header
            # an empty PRIMARY listing the extensions, then one named extension per slice
            assert hdul[0].data is None
            assert primary["ANGLE"] == 30.0 and primary["CHANNEL"] == "CH3DK"
            assert [hdu.name for hdu in hdul[1:]] == [n.upper() for n in names]
            assert [primary[f"EXT{i}"] for i in range(1, len(names) + 1)] == [
                n.upper() for n in names
            ]
            headers = [hdu.header for hdu in hdul[1:]]
            assert [h["EFFECT"] for h in headers] == names
            assert [h["KIND"] for h in headers] == kinds
            assert [h["EFFORDER"] for h in headers] == list(range(len(names)))
            assert headers[3]["BUNIT"] == "dimensionless" and headers[2]["BUNIT"] == "adu"
            assert all(h["NDC"] == 2 and h["CHANNEL"] == "CH3DK" for h in headers)
            # by name, as in DS9's file.fits[SHOT_NOISE]
            np.testing.assert_array_equal(
                hdul["SHOT_NOISE"].data, hdul[1 + names.index("shot_noise")].data
            )
            cube = np.stack([np.asarray(hdu.data) for hdu in hdul[1:]])
        # read back the same way, whatever the layout
        origin, slices = read_effect_maps(effect_files["CH3DK"])
        assert [s[0] for s in slices] == names
        np.testing.assert_array_equal(np.stack([s[3] for s in slices]), cube)
        assert origin == (headers[0]["Y0"], headers[0]["X0"])
        # each (n_dc, n_readouts, ny, nx) on the true readout's cutout
        assert cube.shape == (len(names),) + true_readout.shape
        np.testing.assert_array_equal(cube[0], true_readout)
        gain = 2.0
        np.testing.assert_allclose(cube[2, 0], 0.0)  # DC 0
        np.testing.assert_allclose(cube[2, 1], 2.0 * 10.0 / gain)  # dc * t / gain
        np.testing.assert_allclose(cube[3], 0.5)  # the factor map
        # read noise: zero mean, sigma 4 e- = 2 ADU
        assert cube[5].std() == pytest.approx(4.0 / gain, rel=0.3)
        # the effects rebuild the readout: (exposed + ramp + dark) * 0.5 + noise
        channel = channels["output_3_dark"]
        y0, y1, x0, x1 = channel.detector.footprint_bbox()
        for i_dc in range(2):
            for r, frames in enumerate(channel.readout_frames[i_dc]):
                star = frames.source_e["star"][y0:y1, x0:x1] / 0.5 / gain
                rebuilt = (star + cube[1, i_dc, r] + cube[2, i_dc, r]) * cube[
                    3, i_dc, r
                ] + cube[4, i_dc, r] + cube[5, i_dc, r]
                np.testing.assert_allclose(rebuilt, cube[0, i_dc, r], atol=1e-9)

    def test_no_true_readout_leaves_it_none(
        self, channels_with_frames_factory, tmp_path, make_extraction_kwargs
    ):
        channels, config = channels_with_frames_factory()
        perfect = str(tmp_path / "perfect.fits")
        write_detector_readouts(channels, perfect, t_frame=10.0 * u.s)
        extract_spectra_from_readouts(
            channels,
            perfect,
            method="box_sum",
            **make_extraction_kwargs(config),
        )
        assert channels["output_3_dark"].extracted_readout_adu is None
        assert channels["output_3_dark"].sim_truth_adu  # still filled

    @pytest.fixture
    def channels_with_frames_factory(self, detector_geometry_config):
        def _make():
            return (
                TestDetectorReadouts._ramp_channels(detector_geometry_config),
                detector_geometry_config,
            )

        return _make

    def test_plots_write_pngs(
        self, detector_geometry_config, tmp_path, make_extraction_kwargs
    ):
        # pylint: disable-next=import-outside-toplevel
        from modules.viz.extraction import plot_extracted_spectra, plot_true_readouts

        channels = TestDetectorReadouts._ramp_channels(detector_geometry_config)
        perfect = str(tmp_path / "perfect.fits")
        write_detector_readouts(channels, perfect, t_frame=10.0 * u.s)
        true_files = write_true_readouts(
            channels, lambda ch: str(tmp_path / f"true_{ch}.fits"), t_frame=10.0 * u.s
        )
        kwargs = make_extraction_kwargs(detector_geometry_config)
        extracted = extract_spectra_from_readouts(
            channels,
            perfect,
            true_readout_files=true_files,
            **kwargs,
        )
        entries = apply_wavel_solution(
            extracted,
            kwargs["wavel_solution"],
            {n: {"error": ch.extracted_error_adu} for n, ch in channels.items()},
            x_col_pix={n: ch.extracted_x_col_pix for n, ch in channels.items()},
        )
        for name, entry in entries.items():
            entry["sim_truth_adu"] = channels[name].sim_truth_adu
            entry["extracted_readout_adu"] = channels[name].extracted_readout_adu
        out = tmp_path / "spectra.png"
        plot_extracted_spectra(entries, {}, str(out), dc_rates=[0.1], angle_deg=0.0)
        assert out.exists() and out.stat().st_size > 0

        images, origins = {}, {}
        for name, file_name in true_files.items():
            with fits.open(file_name) as hdul:
                images[name] = np.asarray(hdul[0].data[0, 0])
                origins[name] = (hdul[0].header["Y0"], hdul[0].header["X0"])
        out = tmp_path / "true_readout.png"
        plot_true_readouts(images, origins, str(out), angle_deg=0.0)
        assert out.exists() and out.stat().st_size > 0

    def test_column_vs_binned_plot_writes_png(self, tmp_path):
        # pylint: disable-next=import-outside-toplevel
        from modules.viz.extraction import plot_extracted_column_vs_binned

        # 6 columns of 1 um each, rebinned into 3 bins of 2 um; with and without error
        col_lo = np.arange(6.0, 12.0)
        adu = np.arange(1.0, 7.0).reshape(1, 1, 6)
        entry = {
            "per_column": {
                "wavel": (col_lo + 0.5) * u.um,
                "wavel_lo": col_lo * u.um,
                "wavel_hi": (col_lo + 1.0) * u.um,
                "adu": adu * u.adu,
                "error_adu": 0.1 * adu * u.adu,
            },
            "binned": {
                "wavel": np.array([7.0, 9.0, 11.0]) * u.um,
                "wavel_lo": np.array([6.0, 8.0, 10.0]) * u.um,
                "wavel_hi": np.array([8.0, 10.0, 12.0]) * u.um,
                "width": np.full(3, 2.0) * u.um,
                "adu": np.array([3.0, 7.0, np.nan]).reshape(1, 1, 3) * u.adu,
                "error_adu": None,
                "coverage": np.array([1.0, 1.0, 0.5]),
            },
        }
        out = tmp_path / "column_vs_binned.png"
        plot_extracted_column_vs_binned(
            {"output_1_bright": entry, "output_3_dark": entry},
            str(out),
            angle_deg=0.0,
            dc_rates=[0.1],
        )
        assert out.exists() and out.stat().st_size > 0


class TestGaussianTraceProfile:
    def test_sums_to_one_per_on_trace_column_and_zero_off_it(self):
        on_trace = np.array([False, True, True, True, False])
        profile = gaussian_trace_profile(
            n_y=8, y0=96, center_y=101.0, sigma_y=0.6, on_trace=on_trace
        )
        assert profile.shape == (8, 5)
        np.testing.assert_allclose(profile[:, on_trace].sum(axis=0), 1.0)
        assert np.all(profile[:, ~on_trace] == 0.0)
        # identical in every on-trace column (extended along the trace)
        np.testing.assert_allclose(profile[:, 1], profile[:, 3])

    def test_centre_uses_full_frame_rows_via_y0(self):
        on_trace = np.ones(1, dtype=bool)
        # centre on the boundary between rows 100 and 101 -> they get equal weight
        for y0 in (90, 96):
            profile = gaussian_trace_profile(12, y0, 101.0, 0.4, on_trace)[:, 0]
            rows = y0 + np.arange(12)
            assert np.isclose(profile[rows == 100][0], profile[rows == 101][0])
            assert rows[np.argmax(profile)] in (100, 101)

    def test_matches_pixel_integrated_gaussian(self):
        rows = 96 + np.arange(10)
        expected = ndtr((rows + 1 - 100.7) / 0.8) - ndtr((rows - 100.7) / 0.8)
        profile = gaussian_trace_profile(10, 96, 100.7, 0.8, np.ones(1, dtype=bool))
        np.testing.assert_allclose(profile[:, 0], expected / expected.sum())

    def test_centre_outside_cutout_or_bad_sigma_raises(self):
        on_trace = np.ones(3, dtype=bool)
        with pytest.raises(ValueError, match="outside"):
            gaussian_trace_profile(5, 96, 300.0, 0.2, on_trace)
        with pytest.raises(ValueError, match="sigma"):
            gaussian_trace_profile(5, 96, 98.0, 0.0, on_trace)


class _HalfGainEffect(MultiplicativeEffect):
    """Toy multiplicative effect: halves all the charge."""

    name = "toy_half_gain"

    def factor(self, frames, readout_index):
        return 0.5


class _ReadoutRampEffect(DetectorEffect):
    """Toy additive effect: adds (readout_index + 1) e- to every pixel."""

    name = "toy_ramp"

    def apply(self, frames, readout_index):
        frames.systematics_e += readout_index + 1.0


class TestTransmissionScreens:
    @staticmethod
    def _screens(names=None, angle_deg=10.0):
        names = names or (*OUTPUT_SCREEN_NAMES, "yy", "xx")
        # screen i is filled with (i + 1): easy to tell apart
        cube = np.stack([np.full((3, 3), i + 1.0) for i in range(len(names))])
        return TransmissionScreens(cube, names, angle_deg=angle_deg)

    def test_lookup_by_name_only(self):
        screens = self._screens()
        assert np.all(screens["output_3_dark"] == 3.0)
        assert "yy" in screens and "nope" not in screens
        assert list(screens) == [*OUTPUT_SCREEN_NAMES, "yy", "xx"]
        with pytest.raises(TypeError, match="by name"):
            screens[2]  # pylint: disable=pointless-statement
        with pytest.raises(KeyError, match="nope"):
            screens["nope"]  # pylint: disable=pointless-statement

    def test_names_must_match_slices_and_be_unique(self):
        with pytest.raises(ValueError, match="screen names"):
            TransmissionScreens(np.zeros((3, 2, 2)), ["a", "b"])
        with pytest.raises(ValueError, match="unique"):
            TransmissionScreens(np.zeros((2, 2, 2)), ["a", "a"])

    def _scene(self):
        return {"star": np.ones((2, 3, 3)) * u.ph / (u.um * u.m**2 * u.s)}

    def _pass(self, screens, fyi_angle=10.0):
        sources = {"star": {}}
        pass_through_transmission_screens(
            {},
            sources,
            ["star"],
            fyi_angle=fyi_angle,
            source_dict_pre_screen=self._scene(),
            transmission_screens=screens,
            keep_sky_cubes=False,
        )
        return sources["star"]["flux_integrated_post_screen_ph_sec_m2_um"]

    def test_each_output_gets_its_own_screen_whatever_the_slice_order(self):
        names = ("xx", "output_4_dark", "output_2_bright", "yy", "output_1_bright",
                 "output_3_dark")
        flux = self._pass(self._screens(names))
        # 9 sky pixels of 1 ph x the screen value (its slice index + 1)
        for name in OUTPUT_SCREEN_NAMES:
            expected = 9.0 * (names.index(name) + 1)
            assert np.allclose(flux[name].value, expected), name

    def test_refuses_unnamed_wrong_angle_or_incomplete_screens(self):
        with pytest.raises(TypeError, match="TransmissionScreens"):
            self._pass(np.ones((6, 3, 3)))
        with pytest.raises(ValueError, match="made for angle 10.0"):
            self._pass(self._screens(), fyi_angle=20.0)
        with pytest.raises(KeyError, match="output_4_dark"):
            self._pass(self._screens(names=(*OUTPUT_SCREEN_NAMES[:3], "yy")))


class TestTrueReadoutEffectsPlot:
    """The FYI plot of each detector effect's 2D map (true_readout_effects_*.png)."""

    @staticmethod
    def _effects_fits(path, slices):
        """A minimal effect-map cube: slice 0 the readout, then (name, kind, map)."""
        shape = (1, 2, 6, 8)  # (n_dc, n_readouts, ny, nx)
        cube = np.stack([np.ones(shape)] + [np.broadcast_to(m, shape) for _, _, m in slices])
        hdu = fits.PrimaryHDU(data=cube)
        hdu.header["NSLICE"] = cube.shape[0]
        hdu.header["Y0"], hdu.header["X0"] = 10, 20
        for i, (name, kind) in enumerate(
            [("true_readout", "true_readout")] + [(n, k) for n, k, _ in slices]
        ):
            hdu.header[f"SLICE{i}"] = name
            hdu.header[f"KIND{i}"] = kind
        hdu.writeto(path)
        return str(path)

    def test_writes_one_png_with_additive_and_multiplicative_rows(self, tmp_path):
        from modules.viz.extraction import plot_true_readout_effects

        rng = np.random.default_rng(0)
        slices = [
            ("read_noise_white", "additive", rng.normal(0.0, 2.0, (6, 8))),
            ("bad_pixels", "multiplicative", np.where(rng.random((6, 8)) < 0.1, np.nan, 1.0)),
        ]
        files = {
            ch: self._effects_fits(tmp_path / f"{ch}.fits", slices)
            for ch in ("CH3DK", "CH4DK")
        }
        out = tmp_path / "effects.png"
        plot_true_readout_effects(files, str(out), angle_deg=30.0)
        assert out.exists() and out.stat().st_size > 0

    @staticmethod
    def _effects_fits_named(path, slices):
        """The same, in the current layout: one named extension per slice."""
        shape = (1, 2, 6, 8)
        hdus = [fits.PrimaryHDU()]
        hdus[0].header["EFFMAPS"] = True
        for i, (name, kind, data) in enumerate(
            [("true_readout", "true_readout", np.ones(shape))] + list(slices)
        ):
            hdu = fits.ImageHDU(data=np.broadcast_to(data, shape).copy(), name=name.upper())
            hdu.header.update(EFFMAPS=True, EFFECT=name, KIND=kind, EFFORDER=i, Y0=10, X0=20)
            hdus.append(hdu)
        fits.HDUList(hdus).writeto(path)
        return str(path)

    def test_reads_the_named_extension_layout(self, tmp_path):
        from modules.viz.extraction import plot_true_readout_effects

        slices = [("read_noise_white", "additive", np.full((6, 8), 2.0))]
        files = {"CH3DK": self._effects_fits_named(tmp_path / "CH3DK.fits", slices)}
        origin, read = read_effect_maps(files["CH3DK"])
        assert origin == (10, 20)
        assert [(n, k) for n, k, _, _ in read] == [
            ("true_readout", "true_readout"), ("read_noise_white", "additive")
        ]
        out = tmp_path / "effects.png"
        plot_true_readout_effects(files, str(out))
        assert out.exists() and out.stat().st_size > 0

    def test_no_effects_writes_nothing(self, tmp_path):
        from modules.viz.extraction import plot_true_readout_effects

        files = {"CH3DK": self._effects_fits(tmp_path / "CH3DK.fits", [])}
        out = tmp_path / "effects.png"
        plot_true_readout_effects(files, str(out))
        assert not out.exists()
