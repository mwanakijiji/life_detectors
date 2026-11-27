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
    DetectorFrames,
    MultiplicativeEffect,
    build_detector_effects,
    expose_plus_detector_effects,
    register_effect,
)
from modules.core.instrumental.readouts import write_detector_readouts

SEEDED = {"detector_systematics": {"seed": "123"}}
NO_RESET = {"detector_systematics": {"seed": "123", "reset_each_angle": "False"}}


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
    history_length = 2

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
        assert len(hist) == 2  # history_length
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
                {"detector_systematics": {"enabled": "_test_effect", "seed": "1"}}
            )
            assert isinstance(effects[0], _Third)
        finally:
            EFFECT_REGISTRY.pop("_test_effect", None)

    def test_builtin_names_still_registered(self):
        for name in (
            "persistence", "gain_variability", "one_over_f", "transfer_function",
            "aging_pixels", "cosmic_rays", "hot_pixels", "read_pattern", "bias",
        ):
            assert EFFECT_REGISTRY[name].name == name

    @pytest.mark.parametrize(
        "name", ["persistence", "gain_variability", "one_over_f", "aging_pixels"]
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
        frames = channel.readout_frames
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
        original = channel.readout_frames[0]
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
