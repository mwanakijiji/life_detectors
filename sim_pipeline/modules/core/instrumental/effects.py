"""Detector effects acting on 2D readout frames, and the stage that runs them.

Writing a new effect (see dev_notebooks/systematics_stubs/ for worked stubs):

    @register_effect("my_effect")
    class MyEffect(AdditiveEffect):          # or MultiplicativeEffect
        history_length = 0                   # > 0: remember previous readouts
        def additive_e(self, frames, readout_index):   # (factor() if multiplicative)
            return ...                       # scalar or (ny, nx) e-/pix

then list ``my_effect`` in [detector_systematics] enabled.

Effects run after Detector.expose, so ``frames.source_e`` / ``frames.total_e`` are
already the dispersed signal on the pixel grid (e-/pix in one readout); dark current
and noise are not in them (they are handled downstream).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import logging
import zlib
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

import astropy.units as u
import numpy as np
from astropy.io import fits

from ...pipeline_registry import pipeline_stage
from ...utils.types import ConfigLike

logger = logging.getLogger(__name__)

# names that used to be effects but are now always-on Detector noise parameters
_DETECTOR_NOISE_PARAMS = ("readnoise", "dark_current")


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


def _enabled_effect_names(config: ConfigLike) -> List[str]:
    raw = _config_get(config, "detector_systematics", "enabled", "") or ""
    return [name.strip() for name in str(raw).split(",") if name.strip()]


def reset_each_angle_from_config(config: ConfigLike) -> bool:
    """[detector_systematics] reset_each_angle (default True): clear effect state at
    the start of each angle. False carries it over (angles run back to back)."""
    raw = _config_get(config, "detector_systematics", "reset_each_angle", "True")
    return str(raw).strip().lower() not in ("false", "0", "no", "off")


def seed_from_config(config: ConfigLike) -> int | None:
    """[detector_systematics] seed as an int, or None if blank/unset."""
    raw = _config_get(config, "detector_systematics", "seed", "")
    if raw is None or not str(raw).strip():
        return None
    return int(raw)


@dataclass
class DetectorFrames:
    """One readout of one channel, as plain ndarrays in e-/pix."""

    source_e: Dict[str, np.ndarray]  # per-source illumination (n_pix, n_pix)
    systematics_e: np.ndarray  # non-astrophysical charge (n_pix, n_pix)
    channel_name: str = ""  # lets stateful effects keep per-channel state
    t_frame_s: float = 0.0  # integration time of this readout (s)
    time_s: float = 0.0  # start time since readout 0 of angle 0 (frames back to back)
    angle_index: int = 0  # index of the observing angle
    readout_index: int = 0  # index of this readout within the angle
    wavel_um: np.ndarray | None = None  # (n_pix, n_pix) pixel wavelength, NaN off-trace

    @property
    def total_e(self) -> np.ndarray:
        """Total charge per pixel: systematics plus every source."""
        return self.systematics_e + sum(self.source_e.values())


class DetectorEffect:
    """
    Base class for optional detector systematics applied per readout.

    ``apply`` mutates the frames in place, the way the physics requires:
    additive light-independent effects add to ``systematics_e``; multiplicative
    effects scale every array in ``source_e`` and ``systematics_e``;
    light-dependent effects read ``total_e``. Prefer subclassing AdditiveEffect or
    MultiplicativeEffect, which do the bookkeeping.

    State:
      - ``history_length`` > 0 (None: unbounded) keeps, per channel, the previous
        readouts' ``total_e`` as each frame looked when it reached this effect;
        read it with ``self.history(frames)``
      - ``begin_angle(angle_index)`` is called by the pipeline at the start of each
        angle: it clears the history and calls ``reset()`` if reset_each_angle is on
      - ``self.rng(frames)`` is a reproducible generator per (seed, angle, channel)
    """

    name: str = "detector_effect"
    history_length: int | None = 0

    def __init__(self, config: ConfigLike) -> None:
        self.config = config
        self.reset_each_angle = reset_each_angle_from_config(config)
        seed = seed_from_config(config)
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**63))
            logger.info(
                "Detector effect %r: no [detector_systematics] seed set; drew %d",
                self.name,
                seed,
            )
        self.seed = seed
        self._history: Dict[str, deque] = {}
        self._rngs: Dict[tuple[int, str], np.random.Generator] = {}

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

    def rng(self, frames: DetectorFrames) -> np.random.Generator:
        """Generator for this effect, angle and channel (same draws however the angles
        are scheduled)."""
        key = (frames.angle_index, frames.channel_name)
        if key not in self._rngs:
            name_hash = zlib.crc32(f"{self.name}/{frames.channel_name}".encode())
            self._rngs[key] = np.random.default_rng(
                np.random.SeedSequence([self.seed, frames.angle_index, name_hash])
            )
        return self._rngs[key]

    def history(self, frames: DetectorFrames) -> List[np.ndarray]:
        """Previous readouts' total_e for this channel, oldest first."""
        return list(self._history.get(frames.channel_name, ()))

    def _remember(self, total_e: np.ndarray, frames: DetectorFrames) -> None:
        if self.history_length == 0:
            return
        if frames.channel_name not in self._history:
            self._history[frames.channel_name] = deque(maxlen=self.history_length)
        self._history[frames.channel_name].append(np.array(total_e, copy=True))


class AdditiveEffect(DetectorEffect):
    """Adds non-astrophysical charge: write ``additive_e`` (scalar or (ny, nx) e-/pix
    for this readout); it is added to ``systematics_e`` only."""

    def additive_e(
        self, frames: DetectorFrames, readout_index: int
    ) -> np.ndarray | float:
        raise NotImplementedError

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        total_in_e = frames.total_e if self.history_length != 0 else None
        frames.systematics_e += self.additive_e(frames, readout_index)
        if total_in_e is not None:
            self._remember(total_in_e, frames)


class MultiplicativeEffect(DetectorEffect):
    """Scales the charge: write ``factor`` (scalar or (ny, nx), dimensionless); every
    array in ``source_e`` and ``systematics_e`` is multiplied by it."""

    def factor(self, frames: DetectorFrames, readout_index: int) -> np.ndarray | float:
        raise NotImplementedError

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        total_in_e = frames.total_e if self.history_length != 0 else None
        scale = self.factor(frames, readout_index)
        for source_name in frames.source_e:
            frames.source_e[source_name] = frames.source_e[source_name] * scale
        frames.systematics_e = frames.systematics_e * scale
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
        file_path = _config_get(config, "detector_systematics", self.file_key)
        if not file_path:
            raise ValueError(
                f"Detector effect {self.name!r} needs [detector_systematics] "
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


@register_effect("hot_pixels")
class HotPixelsEffect(AdditiveMapEffect):
    """Hot pixels: static additive map from
    [detector_systematics] hot_pixels_2d_file.
    """

    file_key = "hot_pixels_2d_file"


@register_effect("cosmic_rays")
class CosmicRaysEffect(AdditiveMapEffect):
    """Cosmic rays: additive map from [detector_systematics] cosmic_rays_2d_file."""

    file_key = "cosmic_rays_2d_file"


@register_effect("read_pattern")
class ReadPatternEffect(AdditiveMapEffect):
    """Read pattern: additive map from [detector_systematics] read_noise_2d_file."""

    file_key = "read_noise_2d_file"


@register_effect("bias")
class BiasEffect(AdditiveMapEffect):
    """Bias: additive map from [detector_systematics] dc_2d_file."""

    file_key = "dc_2d_file"


@register_effect("persistence")
class PersistenceEffect(AdditiveEffect):
    """Light-dependent, additive: will add charge left over from the previous
    readouts (``self.history(frames)``). Placeholder: adds nothing.
    """

    history_length = 1

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> float:
        return 0.0


@register_effect("gain_variability")
class GainVariabilityEffect(MultiplicativeEffect):
    """Multiplicative: will scale every array in ``source_e`` and ``systematics_e``.
    Placeholder: factor 1.
    """

    def factor(self, frames: DetectorFrames, readout_index: int) -> float:
        return 1.0


@register_effect("one_over_f")
class OneOverFNoiseEffect(AdditiveEffect):
    """Additive, light-independent: will add correlated noise to ``systematics_e``.
    Placeholder: adds nothing.
    """

    def additive_e(self, frames: DetectorFrames, readout_index: int) -> float:
        return 0.0


@register_effect("transfer_function")
class TransferFunctionEffect(DetectorEffect):
    """
    Light-dependent: will redistribute ``source_e`` and ``systematics_e`` (e.g. IPC).

    Relevant for avoiding aliasing with the chop frequency and spacecraft rotation
    harmonics)
    """

    def apply(self, frames: DetectorFrames, readout_index: int) -> None:
        pass


@register_effect("aging_pixels")
class AgingPixelsEffect(MultiplicativeEffect):
    """Multiplicative: will scale ``source_e`` and ``systematics_e`` pixel by pixel.
    Placeholder: factor 1.
    """

    def factor(self, frames: DetectorFrames, readout_index: int) -> float:
        return 1.0


def build_detector_effects(config: ConfigLike) -> List[DetectorEffect]:
    """Instantiate effects in the order listed in ``[detector_systematics] enabled``."""
    effects: List[DetectorEffect] = []
    for effect_name in _enabled_effect_names(config):
        if effect_name in _DETECTOR_NOISE_PARAMS:
            logger.warning(
                "Ignoring %r in [detector_systematics] enabled: read noise and dark "
                "current are always-on [detector] parameters",
                effect_name,
            )
            continue
        if effect_name not in EFFECT_REGISTRY:
            raise ValueError(f"Detector effect {effect_name!r} not found in registry")
        effects.append(EFFECT_REGISTRY[effect_name](config))
    if effects:
        logger.info(
            "Detector effects (in order): %s; seeds %s; reset_each_angle = %s",
            ", ".join(effect.name for effect in effects),
            ", ".join(str(effect.seed) for effect in effects),
            reset_each_angle_from_config(config),
        )
    return effects


@pipeline_stage(depends_on=("disperse_astro_signals",))
def expose_plus_detector_effects(
    output_channels: dict,
    effects: List[DetectorEffect],
    t_frame: u.Quantity,
    n_readouts: int,
    angle_index: int = 0,
) -> None:
    """
    For each channel and readout: expose the detector, stamp the frame's timing and
    pixel wavelengths, and run every effect on the frames. Stores the frames on
    ``channel.readout_frames`` (for ``write_detector_readouts``).
    """
    t_frame_s = float(t_frame.to_value(u.s))
    for output_channel in output_channels.values():
        det = output_channel.detector
        bin_centers = getattr(output_channel, "bin_centers", None)
        wavel_um = (
            det.wavelength_map(bin_centers)
            if bin_centers is not None and hasattr(det, "wavelength_map")
            else None
        )
        output_channel.readout_frames = []
        for readout_index in range(n_readouts):
            frames = det.expose(output_channel.astroph_signal, t_frame)
            frames.channel_name = output_channel.name
            frames.t_frame_s = t_frame_s
            frames.time_s = (angle_index * n_readouts + readout_index) * t_frame_s
            frames.angle_index = angle_index
            frames.readout_index = readout_index
            frames.wavel_um = wavel_um
            for effect in effects:
                effect.apply(frames, readout_index)
            output_channel.readout_frames.append(frames)
        logger.info(
            "Applied %d detector effect(s) over %d readout(s) for %s",
            len(effects),
            n_readouts,
            output_channel.name,
        )
