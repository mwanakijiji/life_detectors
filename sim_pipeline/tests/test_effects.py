"""Tests for the detector-effect bases (effects.py) and the effect test bench."""

import astropy.units as u
import numpy as np
import pytest

from modules.core.instrumental.channels import OutputChannel
from modules.core.instrumental.detector import Detector
from modules.core.instrumental.dispersion import DispersionLaw
from modules.core.instrumental.effect_testbench import (
    check_effect_io,
    frames_from_perfect_readout,
    run_effect,
    synthetic_frames,
)
from modules.core.instrumental.effects import (
    EFFECT_REGISTRY,
    AdditiveEffect,
    AdditiveStatefulOneOverf,
    AdditiveStatefulPersistence,
    AdditiveStatelessDarkCurrent,
    MultiplicativeStatelessBadPixels,
    MultiplicativeStatefulGainVariability,
    DetectorFrames,
    MultiplicativeEffect,
    ReadNoiseEffect,
    ShotNoiseEffect,
    build_detector_effects,
    effect_order_table,
    expose_plus_detector_effects,
    register_effect,
)
from modules.core.instrumental.readouts import write_detector_readouts

SEEDED = {"detector_systematics_switchboard": {"seed": "123"}}
DARK_NO_NOISE = {**SEEDED, "detector_systematics_params": {"dark_current_noise": "False"}}
NO_RESET = {"detector_systematics_switchboard": {"seed": "123", "reset_each_angle": "False"}}


def _frames(channel_name="output_3_dark", readout_index=0, angle_index=0):
    return DetectorFrames(
        source_e={"star": np.full((3, 4), 2.0), "exoplanet": np.full((3, 4), 0.5)},
        systematics_e=np.full((3, 4), 1.0),
        channel_name=channel_name,
        readout_index=readout_index,
        angle_index=angle_index,
    )


class _AddMap(AdditiveEffect):
    def additive_e(self, frames, readout_index):
        return np.arange(12.0).reshape(3, 4)


class _AddScalar(AdditiveEffect):
    order = 85

    def additive_e(self, frames, readout_index):
        return 5.0


class _ScaleMap(MultiplicativeEffect):
    def factor(self, frames, readout_index):
        return np.linspace(0.5, 1.5, 12).reshape(3, 4)


class _Noise(AdditiveEffect):
    name = "noise_test"

    def additive_e(self, frames, readout_index):
        return self.rng(frames).normal(size=frames.systematics_e.shape)


class _Remember(AdditiveEffect):
    illum_history_length = 2

    def additive_e(self, frames, readout_index):
        return 0.0


class _BadAdditive(AdditiveEffect):
    """Breaks the contract: an 'additive' effect that changes a source."""

    def apply(self, frames, readout_index):
        frames.source_e["star"] = frames.source_e["star"] * 2.0


class TestBases:
    @pytest.mark.parametrize("effect_cls", [_AddMap, _AddScalar])
    def test_additive_changes_only_systematics(self, effect_cls):
        frames = _frames()
        effect = effect_cls(SEEDED)
        expected = 1.0 + effect.additive_e(frames, 0)
        effect.apply(frames, 0)
        assert np.all(frames.source_e["star"] == 2.0)
        assert np.all(frames.source_e["exoplanet"] == 0.5)
        assert np.allclose(frames.systematics_e, expected)

    def test_multiplicative_scales_every_component(self):
        frames = _frames()
        effect = _ScaleMap(SEEDED)
        factor = effect.factor(frames, 0)
        effect.apply(frames, 0)
        assert np.allclose(frames.source_e["star"], 2.0 * factor)
        assert np.allclose(frames.source_e["exoplanet"], 0.5 * factor)
        assert np.allclose(frames.systematics_e, 1.0 * factor)

    def test_history_per_channel_limited_and_reset(self):
        effect = _Remember(SEEDED)
        effect.begin_angle(0)
        for i in range(3):
            frames = _frames("output_3_dark", i)
            frames.source_e["star"] = frames.source_e["star"] + i
            effect.apply(frames, i)
        effect.apply(_frames("output_4_dark"), 0)
        hist = effect.history(_frames("output_3_dark"))
        assert len(hist) == 2  # illum_history_length
        # oldest first: totals of readouts 1 and 2 (2 + i + 0.5 + 1)
        assert np.allclose([h[0, 0] for h in hist], [4.5, 5.5])
        assert len(effect.history(_frames("output_4_dark"))) == 1
        effect.begin_angle(1)
        assert effect.history(_frames("output_3_dark")) == []

    def test_history_carries_over_without_reset_each_angle(self):
        effect = _Remember(NO_RESET)
        effect.begin_angle(0)
        effect.apply(_frames(), 0)
        effect.begin_angle(1)
        assert len(effect.history(_frames())) == 1

    def test_rng_reproducible_per_angle_and_channel_in_any_order(self):
        def draw(effect, angle, channel):
            effect.begin_angle(angle)
            return effect.rng(_frames(channel, angle_index=angle)).normal(size=4)

        first, second = _Noise(SEEDED), _Noise(SEEDED)
        a0 = draw(first, 0, "output_3_dark")
        a1 = draw(first, 1, "output_3_dark")
        # other order, other instance (as on another worker)
        assert np.array_equal(draw(second, 1, "output_3_dark"), a1)
        assert np.array_equal(draw(second, 0, "output_3_dark"), a0)
        assert not np.array_equal(a0, a1)
        assert not np.array_equal(draw(second, 0, "output_4_dark"), a0)

    def test_blank_seed_draws_one(self, caplog):
        caplog.set_level("INFO")
        effect = _Noise({})
        assert isinstance(effect.seed, int)
        assert "drew" in caplog.text


class TestRegistry:
    def test_register_rejects_duplicate_and_allows_override(self):
        try:

            @register_effect("_test_effect")
            class _First(_AddScalar):
                pass

            assert EFFECT_REGISTRY["_test_effect"] is _First
            assert _First.name == "_test_effect"
            with pytest.raises(ValueError, match="already registered"):

                @register_effect("_test_effect")
                class _Second(_AddScalar):
                    pass

            @register_effect("_test_effect", override=True)
            class _Third(_AddScalar):
                pass

            assert EFFECT_REGISTRY["_test_effect"] is _Third
            effects = build_detector_effects(
                {"detector_systematics_switchboard": {"_test_effect": "True", "seed": "1"}}
            )
            assert isinstance(effects[0], _Third)

            # an effect without an order cannot be switched on
            @register_effect("_test_effect", override=True)
            class _NoOrder(_AddScalar):
                order = None

            with pytest.raises(ValueError, match="no 'order'"):
                build_detector_effects(
                    {"detector_systematics_switchboard": {"_test_effect": "True", "seed": "1"}}
                )
        finally:
            EFFECT_REGISTRY.pop("_test_effect", None)

    def test_builtin_names_still_registered(self):
        for name in (
            "additive_stateful_persistence", "multiplicative_stateful_gain_variability",
            "additive_stateful_oneoverf",
            "ipc_transfer",
            "multiplicative_stateful_aging_pixels", "cosmic_rays", "additive_stateless_cosmic_rays",
            "additive_stateless_hot_pixels", "read_pattern", "additive_stateless_read_pattern",
            "bias", "additive_stateless_dark_current", "shot_noise",
            "additive_stateless_read_noise_white", "multiplicative_stateless_bad_pixels",
        ):
            assert EFFECT_REGISTRY[name].name == name

    def test_signal_chain_order(self):
        names = [name for _, name in effect_order_table()]
        assert names == [
            "multiplicative_stateful_aging_pixels",
            "additive_stateless_hot_pixels", "additive_stateful_persistence", "shot_noise",
            "additive_stateless_cosmic_rays", "cosmic_rays", "ipc_transfer",
            "multiplicative_stateful_gain_variability", "bias",
            "read_pattern", "additive_stateful_oneoverf", "additive_stateless_dark_current",
            "additive_stateless_read_pattern",
            "additive_stateless_read_noise_white",
            "multiplicative_stateless_bad_pixels",
        ]

    @pytest.mark.parametrize(
        "name", ["multiplicative_stateful_aging_pixels", "ipc_transfer"]
    )
    def test_placeholders_are_no_ops(self, name):
        effect = EFFECT_REGISTRY[name](SEEDED)
        frames = _frames()
        total = frames.total_e.copy()
        effect.begin_angle(0)
        effect.apply(frames, 0)
        assert np.array_equal(frames.total_e, total)


@pytest.fixture
def channel_with_signal():
    config = {
        "detector": {
            "size": "400",
            "pitch_pix": "25",
            "pix_per_wavel_bin": "2.2",
            "pix_spectral_width": "3",
            "quantum_efficiency": "0.8",
        }
    }
    n_bins = 3
    channel = OutputChannel(name="output_3_dark")
    det = Detector(config=config, num_wavel_bins=n_bins)
    law = DispersionLaw(config)
    det.set_footprint(law.make_footprint(det.n_pix_y, det.n_pix_x, n_bins))
    channel.detector = det
    channel.bin_centers = np.array([5.0, 6.0, 7.0]) * u.um
    channel.astroph_signal["star"] = {
        "flux_astro_1d_interpolated_ph_sec_pixel": np.full(n_bins, 5.0)
        * u.ph
        / (u.s * u.pix)
    }
    return channel, det


class TestStage:
    def test_stage_stamps_timing_and_wavelength(self, channel_with_signal):
        channel, det = channel_with_signal
        expose_plus_detector_effects(
            {channel.name: channel}, [], t_frame=10.0 * u.s, n_readouts=3,
            angle_index=2,
        )
        assert len(channel.readout_frames) == 1  # one dark-current value
        frames = channel.readout_frames[0]
        assert [f.readout_index for f in frames] == [0, 1, 2]
        assert all(f.angle_index == 2 and f.t_frame_s == 10.0 for f in frames)
        assert [f.time_s for f in frames] == [60.0, 70.0, 80.0]

        wavel = frames[0].wavel_um
        assert wavel.shape == det.shape
        lit = det.footprint_image() > 0
        assert np.all(np.isnan(wavel[~lit]))
        # pixels fully inside one bin carry that bin's centre
        single = det.footprint_cube.max(axis=0) == det.footprint_image()
        bins = det.bin_index_map()
        assert np.allclose(
            wavel[lit & single], np.array([5.0, 6.0, 7.0])[bins[lit & single]]
        )


class TestTestbench:
    def test_check_effect_io_passes_good_effects(self):
        frames = synthetic_frames(n_readouts=4, shape=(16, 32))
        assert all(check_effect_io(_AddMap16(SEEDED), frames, "additive").values())
        assert all(check_effect_io(_Noise(SEEDED), frames, "additive").values())
        assert all(check_effect_io(_Remember(SEEDED), frames, "additive").values())

    def test_check_effect_io_catches_additive_touching_sources(self):
        frames = synthetic_frames(n_readouts=2, shape=(16, 32))
        report = check_effect_io(_BadAdditive(SEEDED), frames, "additive")
        assert report["additive: source_e untouched"] is False

    def test_check_effect_io_catches_non_uniform_multiplicative(self):
        class _ScaleOnlyStar(MultiplicativeEffect):
            def apply(self, frames, readout_index):
                frames.source_e["star"] = frames.source_e["star"] * 1.1

        frames = synthetic_frames(n_readouts=2, shape=(16, 32))
        report = check_effect_io(_ScaleOnlyStar(SEEDED), frames, "multiplicative")
        assert report["multiplicative: one factor per pixel for every component"] is False

    def test_run_effect_leaves_input_alone(self):
        frames = synthetic_frames(n_readouts=2, shape=(16, 32))
        total = frames[0].total_e.copy()
        before, after = run_effect(_AddScalar(SEEDED), frames)
        assert np.array_equal(frames[0].total_e, total)
        channel = frames[0].channel_name
        assert np.allclose(after[channel][0].total_e, before[channel][0].total_e + 5.0)

    def test_frames_from_perfect_readout_round_trip(
        self, channel_with_signal, tmp_path
    ):
        channel, det = channel_with_signal
        expose_plus_detector_effects(
            {channel.name: channel}, [_AddScalar(SEEDED)], t_frame=10.0 * u.s,
            n_readouts=2,
        )
        path = write_detector_readouts(
            {channel.name: channel}, str(tmp_path / "perfect.fits"), 10.0 * u.s
        )
        loaded = frames_from_perfect_readout(path, "CH3DK")
        assert len(loaded) == 2
        assert loaded[1].time_s == 10.0 and loaded[1].readout_index == 1
        assert loaded[0].channel_name == "output_3_dark"
        original = channel.readout_frames[0][0]
        # the cutout + buffer covers the trace; outside it the full frame is zero
        y0, y1, x0, x1 = det.footprint_bbox(det.footprint_buffer_yx)
        assert np.allclose(
            loaded[0].source_e["star"][y0:y1, x0:x1],
            original.source_e["star"][y0:y1, x0:x1],
        )
        assert np.allclose(loaded[0].source_e["star"].sum(), original.source_e["star"].sum())
        assert np.allclose(loaded[0].systematics_e[y0:y1, x0:x1], 5.0)


class _AddMap16(AdditiveEffect):
    def additive_e(self, frames, readout_index):
        return np.ones(frames.systematics_e.shape)


class TestFrameModel:
    def test_total_is_sources_plus_systematics(self):
        frames = _frames()
        assert not hasattr(frames, "dark_e")
        assert np.allclose(frames.total_e, 2.0 + 0.5 + 1.0)
        # nothing realized yet: the recorded frame is the expectation
        assert frames.measured_e is None
        assert np.array_equal(frames.recorded_e, frames.total_e)

    def test_realize_copies_expectation_once(self):
        frames = _frames()
        measured = frames.realize()
        assert measured is not frames.total_e and np.allclose(measured, 3.5)
        measured += 1.0
        assert frames.realize() is measured  # not restarted

    def test_effects_after_realization_update_measured_too(self):
        frames = _frames()
        frames.realize()
        frames.measured_e = frames.measured_e + 10.0  # a "noise draw"
        _AddScalar(SEEDED).apply(frames, 0)
        assert np.allclose(frames.systematics_e, 6.0)
        assert np.allclose(frames.measured_e, 3.5 + 10.0 + 5.0)
        _ScaleMap(SEEDED).apply(frames, 0)
        factor = np.linspace(0.5, 1.5, 12).reshape(3, 4)
        assert np.allclose(frames.measured_e, (3.5 + 15.0) * factor)


def _big_frames(level_e=400.0, shape=(200, 200), dc_index=0, t_frame_s=10.0, dc=0.0):
    return DetectorFrames(
        source_e={"star": np.full(shape, level_e)},
        systematics_e=np.zeros(shape),
        channel_name="output_3_dark",
        t_frame_s=t_frame_s,
        dc_index=dc_index,
        dc_rate_e_pix_s=dc,
    )


class TestNoiseEffects:
    def test_dark_current_without_noise_adds_only_the_pedestal(self):
        frames = _big_frames(dc=0.3, t_frame_s=10.0)
        AdditiveStatelessDarkCurrent(DARK_NO_NOISE).apply(frames, 0)
        assert np.allclose(frames.systematics_e, 3.0)
        assert np.allclose(frames.source_e["star"], 400.0)  # sources untouched
        assert frames.measured_e is None  # no draw

    def test_dark_current_noise_is_poisson_in_the_measured_frame_only(self):
        frames = _big_frames(level_e=0.0, dc=50.0, t_frame_s=10.0)  # 500 e-/pix
        effect = AdditiveStatelessDarkCurrent(SEEDED)
        assert effect.noise  # default on
        effect.begin_angle(0)
        effect.apply(frames, 0)
        # the expectation holds just the pedestal
        assert np.allclose(frames.systematics_e, 500.0)
        dark = frames.measured_e
        assert np.all(dark == np.round(dark))  # whole electrons
        assert dark.mean() == pytest.approx(500.0, rel=0.01)
        assert dark.var() == pytest.approx(500.0, rel=0.05)

    def test_dark_current_noise_adds_to_an_already_realized_frame(self):
        frames = _big_frames(level_e=0.0, dc=50.0, t_frame_s=10.0)
        frames.measured_e = np.full(frames.systematics_e.shape, 7.0)
        effect = AdditiveStatelessDarkCurrent(SEEDED)
        effect.begin_angle(0)
        effect.apply(frames, 0)
        assert (frames.measured_e - 7.0).mean() == pytest.approx(500.0, rel=0.01)
        assert frames.measured_e.var() == pytest.approx(500.0, rel=0.05)

    def test_dark_current_noise_flag_must_be_boolean(self):
        with pytest.raises(ValueError, match="dark_current_noise"):
            AdditiveStatelessDarkCurrent(
                {"detector_systematics_params": {"dark_current_noise": "maybe"}}
            )

    def test_shot_noise_is_poisson_of_all_expected_charge(self):
        frames = _big_frames(level_e=400.0, dc=10.0, t_frame_s=10.0)
        AdditiveStatelessDarkCurrent(DARK_NO_NOISE).apply(frames, 0)  # + 100 e- of dark
        sources_in = {k: v.copy() for k, v in frames.source_e.items()}
        systematics_in = frames.systematics_e.copy()
        effect = ShotNoiseEffect(SEEDED)
        effect.begin_angle(0)
        effect.apply(frames, 0)
        # sky and systematics stay separate: the noise goes only into measured_e
        for name, arr in sources_in.items():
            assert np.array_equal(frames.source_e[name], arr)
        assert np.array_equal(frames.systematics_e, systematics_in)
        measured = frames.measured_e
        assert measured.dtype == float
        assert np.all(measured == np.round(measured))  # whole electrons
        # mean and variance of a Poisson draw of 500 e-
        assert measured.mean() == pytest.approx(500.0, rel=0.01)
        assert measured.var() == pytest.approx(500.0, rel=0.05)
        # the expectations are left alone
        assert np.allclose(frames.total_e, 500.0)

    def test_read_noise_is_zero_mean_gaussian_with_configured_sigma(self):
        config = {"detector": {"read_noise": "6.0"}, **SEEDED}
        frames = _big_frames(level_e=50.0)
        effect = ReadNoiseEffect(config)
        assert effect.read_noise_e == 6.0
        effect.begin_angle(0)
        effect.apply(frames, 0)
        residual = frames.measured_e - frames.total_e
        assert residual.mean() == pytest.approx(0.0, abs=0.1)
        assert residual.std() == pytest.approx(6.0, rel=0.02)

    def test_zero_read_noise_draws_nothing(self):
        frames = _big_frames()
        ReadNoiseEffect({"detector": {"read_noise": "0"}, **SEEDED}).apply(frames, 0)
        assert np.array_equal(frames.measured_e, frames.total_e)

    def test_each_dark_current_value_gets_its_own_draws(self):
        effect = ShotNoiseEffect(SEEDED)
        effect.begin_angle(0)
        draws = []
        for dc_index in (0, 1):
            frames = _big_frames(dc_index=dc_index)
            effect.apply(frames, 0)
            draws.append(frames.measured_e)
        assert not np.array_equal(draws[0], draws[1])
        # reproducible with the seed
        again = ShotNoiseEffect(SEEDED)
        again.begin_angle(0)
        frames = _big_frames(dc_index=1)
        again.apply(frames, 0)
        assert np.array_equal(frames.measured_e, draws[1])

    def test_noise_effects_pass_the_io_check(self):
        frames = synthetic_frames(n_readouts=3, shape=(16, 32))
        config = {"detector": {"read_noise": "5"}, **SEEDED}
        for effect in (
            AdditiveStatelessDarkCurrent(config),
            ShotNoiseEffect(config),
            ReadNoiseEffect(config),
        ):
            assert all(check_effect_io(effect, frames, "any").values())

    def test_stage_runs_chain_once_per_dark_current_value(self, channel_with_signal):
        channel, _ = channel_with_signal
        config = {
            "detector": {"read_noise": "3"},
            "detector_systematics_switchboard": {
                "seed": "7", "additive_stateless_dark_current": "True",
                "shot_noise": "True",
                "read_noise": "True",
            },
        }
        effects = build_detector_effects(config)
        expose_plus_detector_effects(
            {channel.name: channel}, effects, t_frame=10.0 * u.s, n_readouts=2,
            dc_rates=[0.0, 2.0],
        )
        assert len(channel.readout_frames) == 2
        no_dark, dark = channel.readout_frames[0][0], channel.readout_frames[1][0]
        # 2.0 e-/pix/s x 10 s = 20 e-/pix more systematics charge
        assert np.allclose(dark.systematics_e - no_dark.systematics_e, 20.0)
        for frames in (no_dark, dark):
            assert frames.measured_e is not None
            assert not np.array_equal(frames.measured_e, frames.total_e)
        # more dark charge, more recorded charge on average
        assert dark.measured_e.mean() > no_dark.measured_e.mean() + 10.0


class TestBadPixels:
    CONFIG = {
        "detector_systematics_switchboard": {"seed": "5"},
        "detector_systematics_params": {"bad_pixels_fraction": "0.3"},
    }

    def test_fraction_of_pixels_nan_in_every_array(self):
        frames = _big_frames()
        frames.realize()
        MultiplicativeStatelessBadPixels(self.CONFIG).apply(frames, 0)
        bad = np.isnan(frames.measured_e)
        assert bad.mean() == pytest.approx(0.3, abs=0.01)
        assert np.array_equal(np.isnan(frames.source_e["star"]), bad)
        assert np.array_equal(np.isnan(frames.systematics_e), bad)
        assert np.allclose(frames.measured_e[~bad], 400.0)  # good pixels untouched

    def test_mask_fixed_across_readouts_angles_and_dc(self):
        effect = MultiplicativeStatelessBadPixels(self.CONFIG)
        masks = []
        for angle, dc_index in [(0, 0), (1, 0), (1, 1)]:
            effect.begin_angle(angle)
            frames = _big_frames(dc_index=dc_index)
            frames.angle_index = angle
            effect.apply(frames, 0)
            masks.append(np.isnan(frames.total_e))
        assert all(np.array_equal(masks[0], m) for m in masks[1:])
        # another channel has its own mask
        other = _big_frames()
        other.channel_name = "output_4_dark"
        effect.apply(other, 0)
        assert not np.array_equal(np.isnan(other.total_e), masks[0])

    def test_rejects_fraction_outside_unit_interval(self):
        with pytest.raises(ValueError):
            MultiplicativeStatelessBadPixels(
                {"detector_systematics_params": {"bad_pixels_fraction": "1.5"}}
            )


class TestGainVariability:
    PARAMS = {
        "gain_variability_timescale_sec": "2.0",
        "gain_variability_step_frac": "0.05",
        "gain_variability_channels": "output_4_dark",
    }
    CONFIG = {
        "detector_systematics_switchboard": {"seed": "9"},
        "detector_systematics_params": PARAMS,
    }

    def _factors(self, config, channel_name, n_readouts=50):
        effect = MultiplicativeStatefulGainVariability(config)
        effect.begin_angle(0)
        factors = []
        for i in range(n_readouts):
            frames = _big_frames(shape=(4, 4))
            frames.channel_name = channel_name
            frames.readout_index = i
            factors.append(effect.factor(frames, i))
        return np.array(factors)

    def test_only_the_chosen_channel_varies(self):
        assert np.all(self._factors(self.CONFIG, "output_3_dark") == 1.0)
        factors = self._factors(self.CONFIG, "output_4_dark")
        assert np.ptp(factors) > 0.0

    def test_gain_stays_within_bounds(self):
        config = {
            **self.CONFIG,
            "detector_systematics_params": {
                **self.PARAMS, "gain_variability_step_frac": "0.5",
            },
        }
        factors = self._factors(config, "output_4_dark", n_readouts=200)
        bound = MultiplicativeStatefulGainVariability.max_gain_dev_frac
        assert np.all(factors >= 1.0 - bound - 1e-12)
        assert np.all(factors <= 1.0 + bound + 1e-12)

    def test_fits_channel_names_accepted_and_unknown_rejected(self):
        fits_named = {
            **self.CONFIG,
            "detector_systematics_params": {
                **self.PARAMS, "gain_variability_channels": "CH4DK",
            },
        }
        assert np.array_equal(
            self._factors(fits_named, "output_4_dark"),
            self._factors(self.CONFIG, "output_4_dark"),
        )
        with pytest.raises(ValueError, match="unknown channel"):
            MultiplicativeStatefulGainVariability(
                {"detector_systematics_params": {"gain_variability_channels": "CH5"}}
            )

    def test_passes_the_io_contract(self):
        frames = {
            name: synthetic_frames(n_readouts=5, channel_name=name, seed=i)
            for i, name in enumerate(["output_3_dark", "output_4_dark"])
        }
        report = check_effect_io(
            MultiplicativeStatefulGainVariability(self.CONFIG), frames,
            kind="multiplicative",
        )
        assert all(report.values())


class TestPersistence:
    CONFIG = {
        "detector_systematics_switchboard": {"seed": "3"},
        "detector_systematics_params": {
            "persistence_fraction": "0.01",
            "persistence_tau_s": "20.0",
        },
    }

    def test_decaying_copies_of_previous_readouts(self):
        effect = AdditiveStatefulPersistence(self.CONFIG)
        effect.begin_angle(0)
        t_frame = 10.0
        totals, added = [], []
        for i in range(8):
            frames = _frames(readout_index=i)
            frames.t_frame_s = t_frame
            frames.source_e["star"] = frames.source_e["star"] * (i + 1)
            totals.append(frames.total_e.copy())  # as it reaches the effect
            systematics_in = frames.systematics_e.copy()
            effect.apply(frames, i)
            added.append(frames.systematics_e - systematics_in)
        assert np.all(added[0] == 0.0)  # no history at the first readout
        n_keep = effect.illum_history_length
        for i in range(1, 8):
            expected = sum(
                0.01 * totals[i - lag] * np.exp(-lag * t_frame / 20.0)
                for lag in range(1, min(i, n_keep) + 1)
            )
            np.testing.assert_allclose(added[i], expected)

    def test_rejects_bad_parameters(self):
        for key, value in (("persistence_fraction", "-1"), ("persistence_tau_s", "0")):
            with pytest.raises(ValueError, match=key):
                AdditiveStatefulPersistence(
                    {"detector_systematics_params": {key: value}}
                )

    def test_passes_the_io_contract(self):
        frames = {
            name: synthetic_frames(n_readouts=8, channel_name=name, seed=i)
            for i, name in enumerate(["output_3_dark", "output_4_dark"])
        }
        report = check_effect_io(
            AdditiveStatefulPersistence(self.CONFIG), frames, kind="additive"
        )
        assert all(report.values())


class TestOneOverF:
    CONFIG = {
        "detector_systematics_switchboard": {"seed": "5"},
        "detector_systematics_params": {
            "oneoverf_timescale": "1000.0",
            "oneoverf_sigma_e": "50.0",
            "oneoverf_readout_channel_sigma_e": "20.0",
            "oneoverf_n_readout_channels": "4",
            "oneoverf_channels": "CH4DK",
        },
    }

    def _offsets(self, effect, n_readouts, nx=8, channel_name="output_4_dark"):
        """(n_readouts, nx) column offsets the effect adds, one readout after another."""
        effect.begin_angle(0)
        out = []
        for i in range(n_readouts):
            frames = _big_frames(level_e=0.0, shape=(3, nx))
            frames.channel_name = channel_name
            frames.readout_index = i
            added = effect.additive_e(frames, i)
            out.append(np.broadcast_to(added, (3, nx))[0].copy())
        return np.array(out)

    def test_only_the_listed_channels(self):
        effect = AdditiveStatefulOneOverf(self.CONFIG)
        assert effect.channels == {"output_4_dark"}
        assert np.all(self._offsets(effect, 3, channel_name="output_3_dark") == 0.0)
        assert np.any(self._offsets(effect, 3) != 0.0)

    def test_constant_along_rows_and_within_each_readout_channel(self):
        effect = AdditiveStatefulOneOverf(self.CONFIG)
        effect.begin_angle(0)
        frames = _big_frames(level_e=0.0, shape=(5, 10))
        frames.channel_name = "output_4_dark"
        added = effect.additive_e(frames, 0)
        assert np.all(added == added[:1])  # same in every row
        # 10 columns in 4 stripes: 3, 3, 2, 2
        for cols in ([0, 1, 2], [3, 4, 5], [6, 7], [8, 9]):
            assert np.all(added[:, cols] == added[:, cols[:1]])
        assert len(np.unique(added[0])) == 4

    def test_rms_and_one_over_f_spectrum(self):
        effect = AdditiveStatefulOneOverf(self.CONFIG)
        offsets = self._offsets(effect, 20000, nx=4)  # one column per readout channel
        # common + own: rms sqrt(50^2 + 20^2); two channels differ by sqrt(2) x 20
        np.testing.assert_allclose(offsets.std(axis=0), np.hypot(50.0, 20.0), rtol=0.15)
        diff = offsets[:, 0] - offsets[:, 1]
        np.testing.assert_allclose(diff.std(), np.sqrt(2) * 20.0, rtol=0.15)
        # power spectrum ~ 1/f between the timescales (t_frame = 10 s, 1000 s)
        series = offsets.mean(axis=1)
        f = np.fft.rfftfreq(len(series), 10.0)[1:]
        power = np.abs(np.fft.rfft(series - series.mean()))[1:] ** 2
        band = (f > 3 / (2 * np.pi * 1000.0)) & (f < 1 / (2 * np.pi * 10.0) / 3)
        slope = np.polyfit(np.log(f[band]), np.log(power[band]), 1)[0]
        assert -1.3 < slope < -0.7

    def test_state_carries_over_unless_reset(self):
        for reset, carried in (("True", False), ("False", True)):
            config = dict(
                self.CONFIG,
                detector_systematics_switchboard={"seed": "5", "reset_each_angle": reset},
            )
            effect = AdditiveStatefulOneOverf(config)
            self._offsets(effect, 2)  # angle 0
            state = effect._state[("output_4_dark", 0)].copy()
            effect.begin_angle(1)
            if carried:
                np.testing.assert_array_equal(effect._state[("output_4_dark", 0)], state)
            else:
                assert not effect._state

    def test_rejects_bad_parameters(self):
        for key, value in (
            ("oneoverf_timescale", "0"),
            ("oneoverf_sigma_e", "-1"),
            ("oneoverf_n_readout_channels", "0"),
            ("oneoverf_channels", "CH9XX"),
        ):
            params = dict(self.CONFIG["detector_systematics_params"], **{key: value})
            with pytest.raises(ValueError, match=key):
                AdditiveStatefulOneOverf({"detector_systematics_params": params})

    def test_passes_the_io_contract(self):
        frames = {
            name: synthetic_frames(n_readouts=8, channel_name=name, seed=i)
            for i, name in enumerate(["output_3_dark", "output_4_dark"])
        }
        report = check_effect_io(
            AdditiveStatefulOneOverf(self.CONFIG), frames, kind="additive"
        )
        assert all(report.values())
