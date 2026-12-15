"""Detector effects acting on 2D readout frames, and the stage that runs them.

Every detector effect, the noise included (dark current, shot noise, read noise), is
applied here, to each readout's 2D frames, right after Detector.expose has put the
dispersed signal on the pixel grid (e-/pix in one readout). Each effect is switched
on by its own boolean in [detector_systematics_switchboard] (e.g.
``shot_noise = True``) and
runs at a fixed place in the signal chain, set by its ``order``:

    order  effect               kind
       10  multiplicative_stateful_aging_pixels         multiplicative (response)            charge generation
                                                                         (expectations)
       30  additive_stateless_hot_pixels  additive (random fixed pixels)
       40  additive_stateful_persistence  additive (decaying copies of previous readouts)
       50  shot_noise           Poisson draw of all the charge       -> realization
       60  cosmic_rays          additive map (deposited charge)
       70  ipc_transfer    redistributes charge (IPC)
       80  multiplicative_stateful_gain_variability  multiplicative (bounded random walk)
       90  bias                 additive map                         readout
      100  read_pattern         additive map
      110  additive_stateful_oneoverf  additive (1/f offsets: whole array + readout channels)
      115  additive_stateless_dark_current  additive (dark pedestal + its Poisson draw)
      120  additive_stateless_read_noise_white  additive Gaussian draw, zero mean
      130  multiplicative_stateless_bad_pixels  multiplicative (NaN mask)

The frames carry the noiseless expectation of each component (``source_e``,
per source, for checking; ``systematics_e``, which includes the dark charge) and,
once a stochastic effect has run, one realized frame ``measured_e``: what the
detector records. Effects after the realization update both (additive charge goes into ``systematics_e`` and
``measured_e``; multiplicative factors scale every array).

Writing a new effect (see dev_notebooks/systematics_stubs/ for worked stubs):

    @register_effect("my_effect")
    class MyEffect(AdditiveEffect):          # or MultiplicativeEffect
        order = 85                           # where it runs in the chain (above)
        illum_history_length = 0                   # > 0: remember previous readouts
        def additive_e(self, frames, readout_index):   # (factor() if multiplicative)
            return ...                       # scalar or (ny, nx) e-/pix

then set ``my_effect = True`` in [detector_systematics_switchboard]. That section holds
only the on/off booleans (plus ``seed`` and ``reset_each_angle``); an effect's
parameters, the ``*_file`` map paths included, go in [detector_systematics_params], e.g.
``my_effect_amplitude_e = 5.0``. (The read noise, ``read_noise_white_sigma_e``, stays in
[detector]: the extraction uses it too.)
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import copy
import logging
import zlib
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Sequence

import astropy.units as u
import numpy as np
from astropy.io import fits

from ...pipeline_registry import pipeline_stage
from ...utils.types import ConfigLike

logger = logging.getLogger(__name__)

# the section with the effects' on/off flags (plus seed and reset_each_angle)
SYSTEMATICS_SECTION = "detector_systematics_switchboard"
# the section with the effects' parameters and *_file map paths
PARAMS_SECTION = "detector_systematics_params"
# the old single section, split into the two above (an error if still present)
_OLD_SYSTEMATICS_SECTION = "detector_systematics"
# [detector_systematics_switchboard] keys that are not effect on/off flags
_NON_FLAG_KEYS = ("seed", "reset_each_angle")
# the section and key of the white read noise (e- rms per pixel per readout); it stays
# in [detector] because the extraction and the config validator read it there too
DETECTOR_SECTION = "detector"
READ_NOISE_WHITE_KEY = "read_noise_white_sigma_e"
# effects that draw random numbers for the readout noise (for the log)
NOISE_EFFECT_NAMES = ("shot_noise", "additive_stateless_read_noise_white")

_TRUE_STRINGS = ("true", "1", "yes", "on")
_FALSE_STRINGS = ("false", "0", "no", "off", "")


def _config_get(
    config: ConfigLike, section: str, key: str, default: Any = None
) -> Any:
    """Read a key from dict-like or ConfigParser configs."""
    if isinstance(config, dict):
        section_data = config.get(section, {})
        if isinstance(section_data, dict):
            return section_data.get(key, default)
        return default
    if hasattr(config, "has_section") and config.has_section(section):
        if config.has_option(section, key):
            return config.get(section, key)
    return default


def _config_keys(config: ConfigLike, section: str) -> List[str]:
    """Keys of a config section (dict-like or ConfigParser), [] if absent."""
    if isinstance(config, dict):
        section_data = config.get(section, {})
        return list(section_data) if isinstance(section_data, dict) else []
    if hasattr(config, "has_section") and config.has_section(section):
        return list(config.options(section))
    return []


def _parse_flag(value: Any, key: str) -> bool:
    """A boolean config value (bool, or a string such as True/False/1/0/yes/no)."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_STRINGS:
        return True
    if text in _FALSE_STRINGS:
        return False
    raise ValueError(
        f"[{SYSTEMATICS_SECTION}] {key} must be True or False; got {value!r}"
    )


def effect_flag(config: ConfigLike, name: str) -> bool:
    """[detector_systematics_switchboard] <name> as a bool (False if unset)."""
    raw = _config_get(config, SYSTEMATICS_SECTION, name)
    return False if raw is None else _parse_flag(raw, name)


def reset_each_angle_from_config(config: ConfigLike) -> bool:
    """[detector_systematics_switchboard] reset_each_angle (default True): clear effect
    state at
    the start of each angle. False carries it over (angles run back to back)."""
    raw = _config_get(config, SYSTEMATICS_SECTION, "reset_each_angle", "True")
    return str(raw).strip().lower() not in ("false", "0", "no", "off")


def seed_from_config(config: ConfigLike) -> int | None:
    """[detector_systematics_switchboard] seed as an int, or None if blank/unset."""
    raw = _config_get(config, SYSTEMATICS_SECTION, "seed", "")
    if raw is None or not str(raw).strip():
        return None
    return int(raw)


def read_noise_white_values_e(config: ConfigLike) -> np.ndarray:
    """[detector] read_noise_white_sigma_e (e- rms per pixel per readout) as an array
    (comma-separated values: the S/N heatmaps sweep over them). The one place the key
    is read."""
    raw = _config_get(config, DETECTOR_SECTION, READ_NOISE_WHITE_KEY, "0")
    return np.atleast_1d(np.fromstring(str(raw), sep=","))


def read_noise_white_e_from_config(config: ConfigLike) -> float:
    """The read noise (e- rms) the read_noise_white effect draws with: the first
    [detector] read_noise_white_sigma_e value (a warning is logged if several are
    given)."""
    values = read_noise_white_values_e(config)
    if values.size > 1:
        logger.warning(
            "Several [detector] read_noise_white_sigma_e values configured (%s); the "
            "read noise is drawn with the first, %s e-",
            values,
            values[0],
        )
    return float(values[0]) if values.size else 0.0


@dataclass
class DetectorFrames:
    """
    One readout of one channel (at one dark-current value), as plain ndarrays in
    e-/pix.

    Expectations (noiseless; each component kept apart, for checking):
        source_e       {source: array} per-source illumination
        systematics_e  non-astrophysical charge and offsets (dark charge, hot
                       pixels, bias, ...)
        total_e        their sum (property)

    Realization:
        measured_e     the frame the detector records, once shot_noise has run;
                       None before (and in a run without it). ``recorded_e`` is
                       measured_e if set, else total_e. (The additive read noise,
                       additive_stateless_read_noise_white, goes into systematics_e,
                       and into measured_e if it is set.)
    """

    source_e: Dict[str, np.ndarray]  # per-source illumination (ny, nx)
    systematics_e: np.ndarray  # non-astrophysical charge (ny, nx)
    channel_name: str = ""  # lets stateful effects keep per-channel state
    t_frame_s: float = 0.0  # integration time of this readout (s)
    time_s: float = 0.0  # start time since readout 0 of angle 0 (frames back to back)
    angle_index: int = 0  # index of the observing angle
    readout_index: int = 0  # index of this readout within the angle
    wavel_um: np.ndarray | None = None  # (ny, nx) pixel wavelength, NaN off-trace
    measured_e: np.ndarray | None = None  # realized (noisy) frame, or None
    dc_index: int = 0  # index of the [detector] dark-current value of these frames
    dc_rate_e_pix_s: float = 0.0  # that dark-current value (e-/pix/s)
    # what each effect did to these frames, in the order applied (set by the stage):
    # {effect name: (ny, nx)}: the factor map of a multiplicative effect, else the
    # change it made to the recorded frame (e-/pix); effect_kinds: {name: kind}
    effect_maps: Dict[str, np.ndarray] = field(default_factory=dict)
    effect_kinds: Dict[str, str] = field(default_factory=dict)

    @property
    def total_e(self) -> np.ndarray:
        """Expected total charge per pixel: systematics (incl. dark charge) and
        every source (noiseless)."""
        return self.systematics_e + sum(self.source_e.values())

    @property
    def recorded_e(self) -> np.ndarray:
        """What the detector records: the realized frame if noise has been drawn,
        else the expected total."""
        return self.measured_e if self.measured_e is not None else self.total_e

    def realize(self) -> np.ndarray:
        """Start the realized frame from the expected total, if not yet started;
        returns measured_e (for stochastic effects to add their draws to)."""
        if self.measured_e is None:
            self.measured_e = np.array(self.total_e, dtype=float, copy=True)
        return self.measured_e


class DetectorEffect:
    """
    Base class for detector effects applied per readout.

    ``apply`` mutates the frames in place, the way the physics requires:
    additive light-independent effects add to ``systematics_e`` (and to
    ``measured_e``, once it exists); multiplicative effects scale every array;
    light-dependent effects read ``total_e`` (expected) or ``recorded_e``; stochastic
    effects add their draws to ``frames.realize()``. Prefer subclassing
    AdditiveEffect or MultiplicativeEffect, which do the bookkeeping.

    ``order`` places the effect in the signal chain (see the module docstring); an
    effect without one cannot be switched on.

    State:
      - ``illum_history_length`` > 0 (None: unbounded) keeps, per channel and dark-current
        value, the previous readouts' ``total_e`` as each frame looked when it
        reached this effect; read it with ``self.history(frames)``
      - ``begin_angle(angle_index)`` is called by the pipeline at the start of each
        angle: it clears the history and calls ``reset()`` if reset_each_angle is on
      - ``self.rng(frames)`` is a reproducible generator per (seed, angle, channel,
        dark-current value)
      - extra state of a subclass goes in a dict keyed by ``self.state_key(frames)``
    """

    name: str = "detector_effect"
    order: float | None = None
    # "additive" (adds charge / offsets / noise draws) or "multiplicative" (scales
    # the charge); what the effect-map FITS files record for it
    kind: str = "additive"
    illum_history_length: int | None = 0

    def __init__(self, config: ConfigLike) -> None:
        self.config = config
        self.reset_each_angle = reset_each_angle_from_config(config)
        seed = seed_from_config(config)
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**63))
            logger.info(
                "Detector effect %r: no [detector_systematics_switchboard] seed set; drew %d",
                self.name,
                seed,
            )
        self.seed = seed
        self._history: Dict[tuple[str, int], deque] = {}
        self._rngs: Dict[tuple[int, str, int], np.random.Generator] = {}

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        """Mutate the frames in place for this readout."""
        raise NotImplementedError

    def reset(self) -> None:
        """Clear any extra per-angle state of the subclass."""

    def begin_angle(self, angle_index: int) -> None:
        """Start an angle: clear state if reset_each_angle, and drop old generators."""
        if self.reset_each_angle:
            self._history.clear()
            self.reset()
        self._rngs.clear()

    @staticmethod
    def state_key(frames: DetectorFrames) -> tuple[str, int]:
        """Key of per-channel (and per dark-current value) state."""
        return frames.channel_name, frames.dc_index

    def rng(self, frames: DetectorFrames) -> np.random.Generator:
        """Generator for this effect, angle, channel and dark-current value (same
        draws however the angles are scheduled)."""
        key = (frames.angle_index, frames.channel_name, frames.dc_index)
        if key not in self._rngs:
            name_hash = zlib.crc32(f"{self.name}/{frames.channel_name}".encode())
            self._rngs[key] = np.random.default_rng(
                np.random.SeedSequence(
                    [self.seed, frames.angle_index, name_hash, frames.dc_index]
                )
            )
        return self._rngs[key]

    def history(self, frames: DetectorFrames) -> List[np.ndarray]:
        """Previous readouts' total_e for this channel (and dark-current value),
        oldest first."""
        return list(self._history.get(self.state_key(frames), ()))

    def _remember(self, total_e: np.ndarray, frames: DetectorFrames) -> None:
        if self.illum_history_length == 0:
            return
        key = self.state_key(frames)
        if key not in self._history:
            self._history[key] = deque(maxlen=self.illum_history_length)
        self._history[key].append(np.array(total_e, copy=True))


class AdditiveEffect(DetectorEffect):
    """Adds non-astrophysical charge or offsets: write ``additive_e`` (scalar or
    (ny, nx) e-/pix for this readout); it is added to ``systematics_e`` (and to
    ``measured_e``, if the frame has already been realized)."""

    def additive_e(
        self, frames: DetectorFrames, readout_index: int
    ) -> np.ndarray | float:
        raise NotImplementedError

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        total_in_e = frames.total_e if self.illum_history_length != 0 else None
        added = self.additive_e(frames, readout_index)
        frames.systematics_e = frames.systematics_e + added
        if frames.measured_e is not None:
            frames.measured_e = frames.measured_e + added
        if total_in_e is not None:
            self._remember(total_in_e, frames)


class MultiplicativeEffect(DetectorEffect):
    """Scales the charge: write ``factor`` (scalar or (ny, nx), dimensionless); every
    array in ``source_e``, ``systematics_e`` and ``measured_e`` is
    multiplied by it."""

    kind = "multiplicative"

    def factor(self, frames: DetectorFrames, readout_index: int) -> np.ndarray | float:
        raise NotImplementedError

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        total_in_e = frames.total_e if self.illum_history_length != 0 else None
        scale = self.factor(frames, readout_index)
        frames.effect_maps[self.name] = np.broadcast_to(
            np.asarray(scale, dtype=float), np.shape(frames.systematics_e)
        ).copy()
        for source_name in frames.source_e:
            frames.source_e[source_name] = frames.source_e[source_name] * scale
        frames.systematics_e = frames.systematics_e * scale
        if frames.measured_e is not None:
            frames.measured_e = frames.measured_e * scale
        if total_in_e is not None:
            self._remember(total_in_e, frames)


EFFECT_REGISTRY: dict[str, type[DetectorEffect]] = {}


def register_effect(
    name: str, override: bool = False
) -> Callable[[type[DetectorEffect]], type[DetectorEffect]]:
    """Class decorator: add an effect to EFFECT_REGISTRY under ``name`` (also sets
    the class's ``name``). Raises if the name is taken, unless override=True."""

    def decorator(cls: type[DetectorEffect]) -> type[DetectorEffect]:
        if name in EFFECT_REGISTRY and not override:
            raise ValueError(
                f"Detector effect {name!r} is already registered "
                f"({EFFECT_REGISTRY[name].__name__}); pass override=True to replace it"
            )
        cls.name = name
        EFFECT_REGISTRY[name] = cls
        return cls

    return decorator


class AdditiveMapEffect(AdditiveEffect):
    """Light-independent charge from a static FITS map (e-/pix per readout)."""

    file_key: str = ""

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        file_path = _config_get(config, PARAMS_SECTION, self.file_key)
        if not file_path:
            raise ValueError(
                f"Detector effect {self.name!r} needs [{PARAMS_SECTION}] "
                f"{self.file_key}"
            )
        self.map_e = np.asarray(fits.getdata(file_path), dtype=float)
        logger.info("Loaded %s map from %s", self.name, file_path)

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> np.ndarray:
        if self.map_e.shape != frames.systematics_e.shape:
            raise ValueError(
                f"{self.name} map shape {self.map_e.shape} does not match detector "
                f"frame shape {frames.systematics_e.shape}"
            )
        return self.map_e


# --- charge generation (expectations) ---------------------------------------------


@register_effect("multiplicative_stateful_aging_pixels")
class AgingPixelsEffect(MultiplicativeEffect):
    """Multiplicative: will scale the charge pixel by pixel. Placeholder: factor 1."""

    order = 10

    def factor(self, frames: DetectorFrames, readout_index: int) -> float:
        return 1.0


@register_effect("additive_stateless_dark_current")
class AdditiveStatelessDarkCurrent(AdditiveEffect):
    """
    Dark charge: the pedestal frames.dc_rate_e_pix_s * frames.t_frame_s e-/pix (the
    dark-current value is one of [detector] dark_current, set on the frames by the
    stage) and, if [detector_systematics_params] dark_current_noise (default True),
    its noise: one independent Poisson draw per pixel with that mean (dark electrons
    arrive as a Poisson process). False: the noiseless pedestal in every pixel.

    It runs after shot_noise (order 50), so shot_noise does not see the dark charge
    and the dark noise is drawn only here (no double counting). The pedestal is the
    expectation, so it goes into ``systematics_e``; the noise (draw - pedestal) goes
    only into the realized frame ``measured_e`` (started here if shot_noise is off),
    so the expected frames stay noiseless, as with shot_noise. The effect map is the
    whole draw (pedestal + noise). Being after gain_variability (80) and persistence
    (40), the dark charge is not scaled by the gain and leaves no persistence.
    """

    order = 115

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        raw = _config_get(config, PARAMS_SECTION, "dark_current_noise", "True")
        try:
            self.noise = _parse_flag(raw, "dark_current_noise")
        except ValueError:
            raise ValueError(
                f"[{PARAMS_SECTION}] dark_current_noise must be True or False; got {raw!r}"
            ) from None

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> float:
        """The expected dark charge (pedestal), e-/pix."""
        return float(frames.dc_rate_e_pix_s) * float(frames.t_frame_s)

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        dc_e = self.additive_e(frames, readout_index)
        super().apply(frames, readout_index)  # pedestal: systematics_e (+ measured_e)
        if not self.noise:
            return
        # its noise: a Poisson draw with mean dc_e in each pixel (variance dc_e, so
        # the noise rms is sqrt(dc_e)), minus the pedestal already added
        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        draw_e = rng.poisson(dc_e, size=frames.systematics_e.shape).astype(float)
        measured = frames.realize()
        frames.measured_e = measured + (draw_e - dc_e)


@register_effect("additive_stateless_read_pattern")
class AdditiveStatelessReadPattern(AdditiveEffect):
    """Additive, light-independent: TODO describe the physics. Map from
    [detector_systematics_params] read_pattern_2d_file."""

    order = 115

    def __init__(self, config):
        super().__init__(config)
        file_path = _config_get(config, PARAMS_SECTION, "read_pattern_2d_file")
        if not file_path:
            raise ValueError(f"Need [{PARAMS_SECTION}] read_pattern_2d_file")
        # e-/pix added in each readout
        self.map_e = np.asarray(fits.getdata(file_path), dtype=float)

    def additive_e(self, frames: DetectorFrames, readout_index: int):
        if self.map_e.shape != frames.systematics_e.shape:
            raise ValueError(
                f"read pattern map shape {self.map_e.shape} does not match detector "
                f"frame shape {frames.systematics_e.shape}"
            )
        return self.map_e


@register_effect("additive_stateless_cosmic_rays")
class AdditiveStatelessCosmicRays(AdditiveEffect):
    """
    Cosmic rays: straight tracks of deposited charge. The number of hits in a
    readout is a Poisson draw with mean [detector_systematics_params] cosmic_ray_rate
    (s^-1, over the
    whole frame) x the readout's integration time. Each hit has a random centre,
    direction, length (10-29 pix) and half-width (1-2 pix); every pixel the track
    passes over gets cosmic_ray_max_e x U(0.5, 1) e-.
    """

    # after the realization (shot_noise, 50): the deposited charge is not Poisson
    # resampled
    order = 60

    length_range_pix = (10, 30)  # [low, high) for the track length
    half_width_range_pix = (1, 3)  # [low, high) for the track half-width

    def __init__(self, config):
        super().__init__(config)
        self.cosmic_ray_rate = float(
            _config_get(config, PARAMS_SECTION, "cosmic_ray_rate", 0.0)
        )
        self.max_e = float(
            _config_get(config, PARAMS_SECTION, "cosmic_ray_max_e", 5000.0)
        )

    def additive_e(self, frames: DetectorFrames, readout_index: int):
        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        n_y, n_x = frames.systematics_e.shape
        image = np.zeros((n_y, n_x))

        # expected number of hits in this readout = rate x integration time
        n_rays = rng.poisson(self.cosmic_ray_rate * frames.t_frame_s)

        for _ in range(n_rays):
            # random centre, length, half-width and direction
            x, y = rng.integers(0, n_x), rng.integers(0, n_y)
            length = rng.integers(*self.length_range_pix)
            width = rng.integers(*self.half_width_range_pix)
            theta = np.deg2rad(rng.integers(0, 360))
            dx, dy = np.cos(theta), np.sin(theta)

            # endpoints of the track
            x0 = x - int((length / 2) * dx)
            y0 = y - int((length / 2) * dy)
            x1 = x + int((length / 2) * dx)
            y1 = y + int((length / 2) * dy)

            # step along the track, depositing charge in a (2 width + 1)^2 box
            for step in np.linspace(0, 1, length):
                cx = int(x0 + (x1 - x0) * step)
                cy = int(y0 + (y1 - y0) * step)
                for wx in range(-width, width + 1):
                    for wy in range(-width, width + 1):
                        ix, iy = cx + wx, cy + wy
                        if 0 <= ix < n_x and 0 <= iy < n_y:
                            image[iy, ix] += self.max_e * rng.uniform(0.5, 1.0)

        return image


@register_effect("additive_stateful_persistence")
class AdditiveStatefulPersistence(AdditiveEffect):
    """
    Persistence: charge trapped in earlier readouts is released in later ones. Each
    of the last ``illum_history_length`` readouts contributes
    [detector_systematics_params] persistence_fraction x its total_e x
    exp(-lag t_frame / persistence_tau_s), where lag = 1 is the previous readout.
    The history is per channel and dark-current value, and holds each frame as it
    reached this effect (without the persistence it added itself). Light-dependent
    and stateful: the first readout of an angle gets nothing if reset_each_angle,
    else it sees the end of the previous angle.
    """

    # charge released before the Poisson draw (shot_noise, 50), so it gets shot noise
    order = 40

    illum_history_length = 5  # previous readouts kept per channel (None: all)

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        self.fraction = float(
            _config_get(config, PARAMS_SECTION, "persistence_fraction", 0.0)
        )
        self.tau_s = float(_config_get(config, PARAMS_SECTION, "persistence_tau_s", 1.0))
        if self.fraction < 0:
            raise ValueError("persistence_fraction must be >= 0")
        if self.tau_s <= 0:
            raise ValueError("persistence_tau_s must be > 0")

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> np.ndarray:
        persist_e = np.zeros(np.shape(frames.systematics_e))
        # most recent first: lag 1 is the previous readout
        for lag, total_prev_e in enumerate(reversed(self.history(frames)), start=1):
            # charge released now from what readout -lag deposited
            persist_e += (
                self.fraction
                * total_prev_e
                * np.exp(-lag * float(frames.t_frame_s) / self.tau_s)
            )

        # this just to make persistence obvious on detector
        persist_e = np.roll(persist_e, (20,30), axis=(0,1))

        return persist_e

# --- realization -----------------------------------------------------------------


@register_effect("shot_noise")
class ShotNoiseEffect(DetectorEffect):
    """
    Shot noise: the recorded charge is a Poisson draw of the expected charge in each
    pixel (every source and the systematics charge so far, dark charge included;
    negative expectations count as zero). Sets ``measured_e``; the per-component
    expectations are left as they are, so the sources and the systematics stay
    separate and the noise lives only in ``measured_e`` (the noise alone is
    ``measured_e - total_e``). Developed in
    dev_notebooks/systematics_stubs/dev_realization_stateless_shot_noise.ipynb.
    """

    # the realization: charge generation (10-40) comes before it, so that charge gets
    # shot noise; effects from 60 on act on the realized frame
    order = 50

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        # recorded_e: the expected frame, or an earlier realization if one exists
        expected_e = np.clip(frames.recorded_e, 0.0, None)
        # sets the recorded frame in place (apply returns None); the Poisson mean is
        # the expected charge (sources + systematics so far, dark included)
        frames.measured_e = rng.poisson(expected_e).astype(float)


@register_effect("cosmic_rays")
class CosmicRaysEffect(AdditiveMapEffect):
    """Cosmic rays: additive map from [detector_systematics_params]
    cosmic_rays_2d_file."""

    order = 60
    file_key = "cosmic_rays_2d_file"


@register_effect("ipc_transfer")
class TransferFunctionEffect(DetectorEffect):
    """
    Light-dependent: will redistribute the charge (e.g. IPC).

    Relevant for avoiding aliasing with the chop frequency and spacecraft rotation
    harmonics)
    """

    order = 70

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        pass


@register_effect("multiplicative_stateful_gain_variability")
class MultiplicativeStatefulGainVariability(MultiplicativeEffect):
    """
    Gain variability: the gain of each channel takes random steps. The steps come at
    random times (a Poisson process, on average one every [detector_systematics_params]
    gain_variability_timescale_sec), and each adds +/- gain_variability_step_frac of the
    original gain (1), up or down with equal probability; the gain then holds until the
    next step. The walk is bounded: the gain stays within 1 +/- max_gain_dev_frac (0.3,
    hardcoded), and a step that would leave that range stops at its edge. One gain
    per channel (the same for every pixel). Only the channels in
    [detector_systematics_params] gain_variability_channels (comma-separated, e.g.
    output_4_dark or CH4DK; default output_4_dark) vary; every other channel gets a
    factor of 1. The factor of a readout is the gain averaged over the readout's
    integration time, so steps partway through a readout count for the fraction of
    the readout after them.

    Stateful (the gain carries from one readout to the next, per channel and
    dark-current value), but not light-dependent (no illumination history). The gain
    starts at 1 at the first readout, and again at each angle if reset_each_angle.
    """

    # after the realization (shot_noise, 50): a gain scales the recorded charge,
    # noise included
    order = 80

    # the gain stays within 1 +/- this fraction of the original gain
    max_gain_dev_frac = 0.3

    illum_history_length = 0  # needs no previous frames, only its own gain state

    def __init__(self, config: ConfigLike) -> None:
        # imported here: channels imports detector, which imports this module
        from .channels import FITS_CHANNEL_NAMES

        super().__init__(config)
        self.tau_s = float(
            _config_get(config, PARAMS_SECTION, "gain_variability_timescale_sec", 0.01)
        )
        # each step adds +/- gain_variability_step_frac of the original gain
        self.step_frac = float(
            _config_get(config, PARAMS_SECTION, "gain_variability_step_frac", 0.0)
        )
        if self.tau_s <= 0:
            raise ValueError("gain_variability_timescale_sec must be > 0")
        if not 0.0 <= self.step_frac < 1.0:
            raise ValueError("gain_variability_step_frac must be in [0, 1)")
        # the channels whose gain varies (pipeline names; FITS names such as CH4DK
        # are translated)
        fits_to_name = {fits: name for name, fits in FITS_CHANNEL_NAMES.items()}
        raw = _config_get(
            config, PARAMS_SECTION, "gain_variability_channels", "output_4_dark"
        )
        self.channels = {
            fits_to_name.get(ch.strip(), ch.strip())
            for ch in str(raw).split(",")
            if ch.strip()
        }
        unknown = self.channels - set(FITS_CHANNEL_NAMES)
        if unknown:
            raise ValueError(
                f"gain_variability_channels: unknown channel(s) {sorted(unknown)}; "
                f"use {list(FITS_CHANNEL_NAMES)} or {list(FITS_CHANNEL_NAMES.values())}"
            )
        # the gain at the end of the last readout, per (channel, dark-current value)
        self._gain: Dict[tuple[str, int], float] = {}

    def reset(self) -> None:
        self._gain.clear()

    def factor(self, frames: DetectorFrames, readout_index: int) -> float:
        if frames.channel_name not in self.channels:
            return 1.0  # this channel's gain does not vary

        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        key = self.state_key(frames)
        gain = self._gain.get(key, 1.0)
        t_frame = float(frames.t_frame_s)

        # steps during this readout: how many, when (s after its start), which way
        n_steps = rng.poisson(t_frame / self.tau_s)
        t_steps = np.sort(rng.uniform(0.0, t_frame, n_steps))
        signs = rng.choice([-1.0, 1.0], n_steps)

        # bounded random walk: each step adds +/- step_frac of the original gain, and
        # the gain is clipped to 1 +/- max_gain_dev_frac after every step
        low, high = 1.0 - self.max_gain_dev_frac, 1.0 + self.max_gain_dev_frac
        gains = [gain]
        for sign in signs:
            gains.append(float(np.clip(gains[-1] + sign * self.step_frac, low, high)))
        gains = np.array(gains)

        # gain averaged over the readout: each value weighted by how long it held
        edges = np.concatenate([[0.0], t_steps, [t_frame]])
        mean_gain = np.sum(gains * np.diff(edges)) / t_frame if t_frame > 0 else gain

        self._gain[key] = gains[-1]  # carried into the next readout
        return float(mean_gain)



# --- readout ---------------------------------------------------------------------


@register_effect("bias")
class BiasEffect(AdditiveMapEffect):
    """Bias: additive map from [detector_systematics_params] dc_2d_file."""

    order = 90
    file_key = "dc_2d_file"


@register_effect("read_pattern")
class ReadPatternEffect(AdditiveMapEffect):
    """Read pattern: additive map from [detector_systematics_params]
    read_pattern_2d_file."""

    order = 100
    file_key = "read_pattern_2d_file"


@register_effect("additive_stateful_oneoverf")
class AdditiveStatefulOneOverf(AdditiveEffect):
    """Additive, light-independent, with memory: 1/f (flicker) noise as slowly
    wandering offsets, one common to the whole array and one per readout channel.

    The array is split into [detector_systematics_params] oneoverf_n_readout_channels
    equal stripes of columns (the readout channels). Each readout, every pixel gets
        common offset (rms oneoverf_sigma_e)
        + its readout channel's own offset (rms oneoverf_readout_channel_sigma_e),
    the readout channels' offsets being independent of each other and of the common one.

    Each offset is a sum of Ornstein-Uhlenbeck (damped random walk) processes, one per
    decade of timescale from t_frame up to oneoverf_timescale (s), each with the same
    variance. Each process has a Lorentzian power spectrum; equal variance per decade
    adds up to a ~1/f spectrum between 1/oneoverf_timescale and 1/t_frame (white below
    that band, 1/f^2 above it). If oneoverf_timescale <= t_frame there is a single
    process, and the offsets are close to white from one readout to the next.

    The offsets are sampled once per readout (readouts back to back, t_frame apart).
    The processes' state carries over from one readout to the next, per output
    channel and dark-current value, and starts from a random draw of the stationary
    distribution (no ramp-up) at the first readout, and again at each angle if
    reset_each_angle. Only the output channels in oneoverf_channels (comma-separated,
    pipeline or FITS names; default output_4_dark) get the noise; the others get
    nothing.

    NB: the stripes are cut from the columns of the frames this effect is given; for
    a cutout these are not the full detector's columns.
    """

    # readout stage, after the realization: it is read noise, so it gets no shot noise
    # of its own
    order = 110

    illum_history_length = 0  # doesn't depend on the light: no previous frames needed

    def __init__(self, config: ConfigLike) -> None:
        # imported here: channels imports detector, which imports this module
        from .channels import FITS_CHANNEL_NAMES

        super().__init__(config)
        self.timescale_s = float(
            _config_get(config, PARAMS_SECTION, "oneoverf_timescale", 0.0)
        )
        self.sigma_e = float(_config_get(config, PARAMS_SECTION, "oneoverf_sigma_e", 0.0))
        self.channel_sigma_e = float(
            _config_get(config, PARAMS_SECTION, "oneoverf_readout_channel_sigma_e", 0.0)
        )
        self.n_readout_channels = int(
            _config_get(config, PARAMS_SECTION, "oneoverf_n_readout_channels", 1)
        )
        if self.timescale_s <= 0:
            raise ValueError("oneoverf_timescale must be > 0")
        if self.sigma_e < 0 or self.channel_sigma_e < 0:
            raise ValueError(
                "oneoverf_sigma_e and oneoverf_readout_channel_sigma_e must be >= 0"
            )
        if self.n_readout_channels < 1:
            raise ValueError("oneoverf_n_readout_channels must be >= 1")

        # the output channels that get the noise (FITS names such as CH4DK translated)
        fits_to_name = {fits: name for name, fits in FITS_CHANNEL_NAMES.items()}
        raw = _config_get(config, PARAMS_SECTION, "oneoverf_channels", "output_4_dark")
        self.channels = {
            fits_to_name.get(ch.strip(), ch.strip())
            for ch in str(raw).split(",")
            if ch.strip()
        }
        unknown = self.channels - set(FITS_CHANNEL_NAMES)
        if unknown:
            raise ValueError(
                f"oneoverf_channels: unknown channel(s) {sorted(unknown)}; "
                f"use {list(FITS_CHANNEL_NAMES)} or {list(FITS_CHANNEL_NAMES.values())}"
            )

        # each process's current value (e-), per (output channel, dark-current value):
        # array (1 + n_readout_channels, n_timescales); row 0 is the common offset
        self._state: Dict[tuple[str, int], np.ndarray] = {}

    def reset(self) -> None:
        """Forget the processes' values (they restart from a fresh random draw)."""
        self._state.clear()

    def timescales_s(self, t_frame_s: float) -> np.ndarray:
        """One timescale per decade from t_frame to oneoverf_timescale (at least one)."""
        t_min = min(t_frame_s, self.timescale_s)
        n = max(1, int(np.ceil(np.log10(self.timescale_s / t_min))) + 1)
        return np.geomspace(t_min, self.timescale_s, n)

    def additive_e(self, frames: DetectorFrames, readout_index: int):
        if frames.channel_name not in self.channels:
            return 0.0  # this output channel has no 1/f noise

        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        key = self.state_key(frames)
        t_frame = float(frames.t_frame_s)
        taus = self.timescales_s(t_frame)
        # rms of each process: equal variance per timescale; row 0 common, the rest
        # one row per readout channel
        sigma_rows = np.array(
            [self.sigma_e] + [self.channel_sigma_e] * self.n_readout_channels
        )
        sigma_each = (sigma_rows / np.sqrt(len(taus)))[:, None]  # (rows, 1)
        shape = (1 + self.n_readout_channels, len(taus))

        x = self._state.get(key)
        if x is None:
            # first readout: start in the stationary state (no ramp-up)
            x = sigma_each * rng.standard_normal(shape)
        else:
            # exact OU step over one readout: decay toward 0, plus fresh noise that
            # keeps the variance at sigma_each^2
            decay = np.exp(-t_frame / taus)[None, :]  # (1, n_timescales)
            x = decay * x + sigma_each * np.sqrt(1.0 - decay**2) * rng.standard_normal(
                shape
            )
        self._state[key] = x

        offsets_e = x.sum(axis=1)  # (1 + n_readout_channels,): common, then each channel
        ny, nx = frames.systematics_e.shape
        # readout channel of each column: equal stripes (the last ones one column
        # narrower if nx doesn't divide)
        col_channel = np.repeat(
            np.arange(self.n_readout_channels),
            [len(s) for s in np.array_split(np.arange(nx), self.n_readout_channels)],
        )
        row_e = offsets_e[0] + offsets_e[1:][col_channel]  # (nx,)
        return np.broadcast_to(row_e, (ny, nx)).copy()


@register_effect("additive_stateless_read_noise_white")
class AdditiveReadNoiseWhite(AdditiveEffect):
    """
    White read noise: a zero-mean Gaussian draw, sigma = [detector]
    read_noise_white_sigma_e (e- rms, the first value if several), independently in
    every pixel of every readout. Additive, so the draw goes into ``systematics_e``
    (the expected frame) and into ``measured_e`` if shot_noise has realized it.
    """

    order = 120

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        self.read_noise_white_sigma_e = read_noise_white_e_from_config(config)

    def additive_e(self, frames: DetectorFrames, readout_index: int):
        if self.read_noise_white_sigma_e <= 0:
            return 0.0
        rng = self.rng(frames)  # reproducible per (seed, angle, channel, DC value)
        return rng.normal(
            0.0, self.read_noise_white_sigma_e, size=np.shape(frames.systematics_e)
        )


@register_effect("multiplicative_stateless_bad_pixels")
class MultiplicativeStatelessBadPixels(MultiplicativeEffect):
    """
    Bad (dead) pixels: a fixed random fraction [detector_systematics_params]
    bad_pixels_fraction of
    each channel's pixels reads NaN. Applied last, so every
    array (sources, systematics, measured) is NaN there. The mask depends only on
    the seed and the channel, so it is the same in every readout, angle and
    dark-current value.
    """

    order = 130

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        self.fraction = float(
            _config_get(config, PARAMS_SECTION, "bad_pixels_fraction", 0.0)
        )
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(
                f"[{PARAMS_SECTION}] bad_pixels_fraction must be in [0, 1]; "
                f"got {self.fraction}"
            )
        self._masks: Dict[tuple[str, tuple], np.ndarray] = {}

    def factor(self, frames: DetectorFrames, readout_index: int) -> np.ndarray:
        shape = np.shape(frames.systematics_e)
        key = (frames.channel_name, shape)
        if key not in self._masks:
            name_hash = zlib.crc32(f"{self.name}/{frames.channel_name}".encode())
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, name_hash]))
            bad = rng.random(shape) < self.fraction
            self._masks[key] = np.where(bad, np.nan, 1.0)
        return self._masks[key]


@register_effect("additive_stateless_hot_pixels")
class AdditiveStatelessHotPixels(AdditiveEffect):
    """
    Hot pixels: a fixed random fraction [detector_systematics_params]
    hot_pixels_fraction (0-1) of each channel's pixels gets
    [detector_systematics_params] hot_pixels_value_e (e-, default 1e5) added in every
    readout; the other pixels get nothing. Additive, so the charge goes into
    ``systematics_e`` (and ``measured_e`` if already realized). The hot pixels depend
    only on the seed and the channel, so they are the same in every readout, angle
    and dark-current value.
    """

    # charge generation, before shot_noise (50), so the extra charge gets Poisson noise
    order = 30

    def __init__(self, config: ConfigLike) -> None:
        super().__init__(config)
        self.hot_val = float(
            _config_get(config, PARAMS_SECTION, "hot_pixels_value_e", 1e5)
        )
        self.fraction = float(
            _config_get(config, PARAMS_SECTION, "hot_pixels_fraction", 0.0)
        )
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(
                f"[{PARAMS_SECTION}] hot_pixels_fraction must be in [0, 1]; "
                f"got {self.fraction}"
            )
        self._maps_e: Dict[tuple[str, tuple], np.ndarray] = {}

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> np.ndarray:
        shape = np.shape(frames.systematics_e)
        key = (frames.channel_name, shape)
        if key not in self._maps_e:
            name_hash = zlib.crc32(f"{self.name}/{frames.channel_name}".encode())
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, name_hash]))
            hot = rng.random(shape) < self.fraction
            # e- added: hot_val in the hot pixels, nothing elsewhere
            self._maps_e[key] = np.where(hot, self.hot_val, 0.0)
        return self._maps_e[key]


def effect_order_table() -> List[tuple[float, str]]:
    """(order, name) of every registered effect with an order, in chain order."""
    return sorted(
        (cls.order, name)
        for name, cls in EFFECT_REGISTRY.items()
        if cls.order is not None
    )


def build_detector_effects(config: ConfigLike) -> List[DetectorEffect]:
    """
    Instantiate the effects switched on in [detector_systematics_switchboard] (one
    boolean per registered effect name; unset = False), in signal-chain order (each
    class's ``order``).

    [detector_systematics_switchboard] holds only on/off flags: every key must be a
    registered effect name with a True/False value, ``seed`` or ``reset_each_angle``.
    Parameters and ``*_file`` map paths go in [detector_systematics_params].

    Raises ValueError for a config that still has the old [detector_systematics]
    section, for the old ``enabled = <list>`` key, for any other key in
    [detector_systematics_switchboard] (an effect parameter, a map path, or a typo in an
    effect name), for a flag that is not True/False, and for an effect switched on that
    has no ``order``.
    """
    if _config_keys(config, _OLD_SYSTEMATICS_SECTION):
        raise ValueError(
            f"[{_OLD_SYSTEMATICS_SECTION}] has been split in two: put the on/off flags, "
            f"seed and reset_each_angle in [{SYSTEMATICS_SECTION}], and the effect "
            f"parameters and *_file map paths in [{PARAMS_SECTION}]"
        )
    if _config_get(config, SYSTEMATICS_SECTION, "enabled") is not None:
        raise ValueError(
            f"[{SYSTEMATICS_SECTION}] enabled = <list> is no longer used: switch each "
            "effect on with its own boolean, e.g. shot_noise = True (valid names: "
            + ", ".join(name for _, name in effect_order_table())
            + "); they run in a fixed signal-chain order"
        )
    unknown = []
    for key in _config_keys(config, SYSTEMATICS_SECTION):
        if key in _NON_FLAG_KEYS:
            continue
        if key in EFFECT_REGISTRY:
            effect_flag(config, key)  # raises unless True/False
            continue
        unknown.append(f"{key} = {_config_get(config, SYSTEMATICS_SECTION, key)}")
    if unknown:
        raise ValueError(
            f"[{SYSTEMATICS_SECTION}] holds only on/off flags (True/False), seed "
            "and reset_each_angle; not "
            + "; ".join(unknown)
            + f". Move effect parameters and *_file map paths to [{PARAMS_SECTION}]; "
            "a flag must name a "
            "registered effect: "
            + ", ".join(name for _, name in effect_order_table())
        )

    chosen = []
    for name, cls in EFFECT_REGISTRY.items():
        if not effect_flag(config, name):
            continue
        if cls.order is None:
            raise ValueError(
                f"Detector effect {name!r} has no 'order' (its place in the signal "
                "chain); set one on the class before switching it on"
            )
        chosen.append(cls)
    chosen.sort(key=lambda cls: cls.order)
    effects = [cls(config) for cls in chosen]

    off = [name for _, name in effect_order_table() if not effect_flag(config, name)]
    logger.info(
        "Detector effects on (in signal-chain order): %s; off: %s; seeds %s; "
        "reset_each_angle = %s",
        ", ".join(effect.name for effect in effects) or "none",
        ", ".join(off) or "none",
        ", ".join(str(effect.seed) for effect in effects) or "-",
        reset_each_angle_from_config(config),
    )
    if not any(effect.name in NOISE_EFFECT_NAMES for effect in effects):
        logger.warning(
            "No readout noise is drawn (shot_noise and "
            "additive_stateless_read_noise_white are off in "
            f"[{SYSTEMATICS_SECTION}]): the readouts are noiseless expectations"
        )
    return effects


def _copy_frames(frames: DetectorFrames) -> DetectorFrames:
    """A copy of exposed frames whose arrays effects may change freely."""
    out = copy.copy(frames)
    out.source_e = {name: np.array(arr, copy=True) for name, arr in frames.source_e.items()}
    out.systematics_e = np.array(frames.systematics_e, copy=True)
    out.measured_e = None if frames.measured_e is None else frames.measured_e.copy()
    out.effect_maps = dict(frames.effect_maps)
    out.effect_kinds = dict(frames.effect_kinds)
    return out


def apply_and_record(
    effect: DetectorEffect, frames: DetectorFrames, readout_index: int
) -> None:
    """Apply one effect and record what it did in frames.effect_maps /
    effect_kinds: a multiplicative effect's factor map (set by
    MultiplicativeEffect.apply), else the change in the recorded frame (e-/pix: the
    charge or offset added, or the noise drawn)."""
    before = np.array(frames.recorded_e, dtype=float, copy=True)
    frames.effect_maps.pop(effect.name, None)
    effect.apply(frames, readout_index)
    if effect.name not in frames.effect_maps:
        frames.effect_maps[effect.name] = frames.recorded_e - before
    frames.effect_kinds[effect.name] = effect.kind


@pipeline_stage(depends_on=("disperse_astro_signals",))
def expose_plus_detector_effects(
    output_channels: dict,
    effects: List[DetectorEffect],
    t_frame: u.Quantity,
    n_readouts: int,
    angle_index: int = 0,
    dc_rates: Sequence[float] | np.ndarray | None = None,
) -> None:
    """
    For each channel and readout: expose the detector (the noiseless dispersed
    signal), then, once per dark-current value, stamp the frames' timing, pixel
    wavelengths and dark-current value and run every effect on them (each
    dark-current value gets its own noise draws).

    dc_rates: dark-current values (e-/pix/s); default the channel detector's
    [detector] dark_current values ([0.0] if none).

    Stores ``channel.readout_frames[i_dc][i_readout]`` (DetectorFrames, with each
    effect's 2D contribution in ``effect_maps``; for ``write_detector_readouts`` /
    ``write_true_readouts``).
    """
    t_frame_s = float(t_frame.to_value(u.s))
    for output_channel in output_channels.values():
        det = output_channel.detector
        rates = dc_rates_for_detector(det) if dc_rates is None else dc_rates
        rates = np.atleast_1d(np.asarray(rates, dtype=float))
        if rates.size == 0:
            rates = np.array([0.0])
        bin_centers = getattr(output_channel, "bin_centers", None)
        wavel_um = (
            det.wavelength_map(bin_centers)
            if bin_centers is not None and hasattr(det, "wavelength_map")
            else None
        )
        frames_by_dc: List[List[DetectorFrames]] = [[] for _ in rates]
        for readout_index in range(n_readouts):
            exposed = det.expose(output_channel.astroph_signal, t_frame)
            for i_dc, dc_rate in enumerate(rates):
                frames = _copy_frames(exposed)
                frames.channel_name = output_channel.name
                frames.t_frame_s = t_frame_s
                frames.time_s = (angle_index * n_readouts + readout_index) * t_frame_s
                frames.angle_index = angle_index
                frames.readout_index = readout_index
                frames.wavel_um = wavel_um
                frames.dc_index = i_dc
                frames.dc_rate_e_pix_s = float(dc_rate)
                for effect in effects:
                    apply_and_record(effect, frames, readout_index)
                frames_by_dc[i_dc].append(frames)
        output_channel.readout_frames = frames_by_dc
        logger.info(
            "Applied %d detector effect(s) (%s) over %d readout(s) x %d dark-current "
            "value(s) for %s",
            len(effects),
            ", ".join(effect.name for effect in effects) or "none",
            n_readouts,
            len(rates),
            output_channel.name,
        )


def dc_rates_for_detector(det: Any) -> np.ndarray:
    """A detector's [detector] dark-current values (e-/pix/s), [0.0] if none."""
    rates = getattr(det, "dark_current_rate_e_pix_sec", None)
    if rates is None:
        return np.array([0.0])
    values = np.atleast_1d(
        np.asarray(
            rates.to_value(u.electron / (u.pix * u.s))
            if hasattr(rates, "to_value")
            else rates,
            dtype=float,
        )
    )
    return values if values.size else np.array([0.0])
