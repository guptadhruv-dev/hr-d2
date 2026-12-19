from __future__ import annotations

import dataclasses
import os
import tomllib
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[2]

Focus = Literal["behavioural", "motivation", "resume", "mixed"]
Tone = Literal["warm", "neutral", "formal"]
Strictness = Literal["gentle", "balanced", "tough"]


class ConfigError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class InterviewSettings:
    question_count: int
    focus: Focus
    tone: Tone
    followups_per_question: int
    warmup: bool
    candidate_questions: bool
    role: str
    reasoning: bool
    auto_continue: bool = True
    answer_silence_s: float = 0.0
    audio_source: Literal["robot", "phone"] = "robot"
    strictness: Strictness = "balanced"

    def __post_init__(self) -> None:
        if not 1 <= self.question_count <= 12:
            raise ConfigError(f"interview.question_count must be 1–12, got {self.question_count}")
        if not 0 <= self.followups_per_question <= 2:
            raise ConfigError(
                f"interview.followups_per_question must be 0–2, got {self.followups_per_question}"
            )
        if self.answer_silence_s != 0 and not 0.5 <= self.answer_silence_s <= 15:
            raise ConfigError("interview.answer_silence_s must be between 0.5 and 15")


@dataclass(frozen=True, slots=True)
class FollowUpConfig:
    timeout_s: float
    reasoning_timeout_s: float
    too_short_words: int


@dataclass(frozen=True, slots=True)
class MetricsConfig:
    target_answer_s: tuple[float, float]
    fast_wpm: float
    slow_wpm: float
    max_fillers_per_min: float
    long_thinking_s: float
    filler_words: tuple[str, ...]

    def __post_init__(self) -> None:
        lo, hi = self.target_answer_s
        if not 0 < lo < hi:
            raise ConfigError("metrics.target_answer_s must be [low, high] with 0 < low < high")


@dataclass(frozen=True, slots=True)
class PathsConfig:
    questions_dir: Path
    data_dir: Path


@dataclass(frozen=True, slots=True)
class BrainConfig:
    mac_enabled: bool
    mac_url: str
    mac_model: str
    npu_enabled: bool
    npu_url: str
    npu_model: str
    reasoning_effort: str
    reasoning_on_effort: str
    reasoning_extra_tokens: int
    temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    reasoning_temperature: float
    reasoning_top_p: float
    probe_timeout_s: float
    probe_interval_s: float
    tailor_timeout_s: float
    report_timeout_s: float
    request_timeout_s: float = 180.0
    connect_timeout_s: float = 3.0
    keep_warm_s: float = 420.0


@dataclass(frozen=True, slots=True)
class AsrConfig:
    mac_enabled: bool
    mac_url: str
    mac_timeout_s: float
    local_model_dir: Path
    local_threads: int
    mac_wait_s: float = 20.0


@dataclass(frozen=True, slots=True)
class SpeechConfig:
    input_device: str
    input_gain_db: float
    output_device: str
    vad_model: Path
    vad_threshold: float
    end_of_turn_s: float
    no_speech_timeout_s: float
    max_answer_s: float
    tts_model: Path
    tts_voices: Path
    tts_voice: str
    tts_speed: float
    tts_cache_dir: Path
    pronunciations: tuple[tuple[str, str], ...]
    mac_voice_enabled: bool
    mac_voice_url: str
    mac_voice_first_audio_s: float
    quick_ack: bool = True
    join_lines: bool = True
    max_turn_s: float = 540.0

    def __post_init__(self) -> None:
        if not -20 <= self.input_gain_db <= 40:
            raise ConfigError("speech.input_gain_db must be between -20 and 40")
        if not 60 <= self.max_turn_s <= 570:
            raise ConfigError("speech.max_turn_s must be between 60 and 570 (oMLX unloads at 600)")
        if self.max_answer_s > self.max_turn_s:
            raise ConfigError("speech.max_answer_s must not exceed speech.max_turn_s")


@dataclass(frozen=True, slots=True)
class RobotConfig:
    voice: Literal["kokoro", "console"]
    ears: Literal["mic", "console"]
    face: Literal["pygame", "none"]
    body: Literal["pca9685", "sim", "none"]
    brain: Literal["auto", "rules"]
    fullscreen: bool
    api_enabled: bool
    api_host: str
    api_port: int
    web_dir: Path
    wifi_ssid: str
    wifi_password: str
    site_url: str
    api_tls_cert: str = ""
    api_tls_key: str = ""

    def __post_init__(self) -> None:
        if bool(self.api_tls_cert) != bool(self.api_tls_key):
            raise ConfigError("robot.api_tls_cert and robot.api_tls_key must be set together")


@dataclass(frozen=True, slots=True)
class BodyConfig:
    i2c_bus: int
    address: int
    frequency_hz: float
    calibration: Path
    follow: bool = True
    neck_gain: float = 0.8
    torso_speed: float = 0.2


@dataclass(frozen=True, slots=True)
class VisionConfig:
    enabled: bool
    device: int
    width: int
    height: int
    fps: float
    model: Path
    min_score: float
    min_face_px: int
    lost_after_s: float
    mirror: bool


@dataclass(frozen=True, slots=True)
class Config:
    interview: InterviewSettings
    followups: FollowUpConfig
    metrics: MetricsConfig
    paths: PathsConfig
    brain: BrainConfig
    asr: AsrConfig
    speech: SpeechConfig
    robot: RobotConfig
    body: BodyConfig
    vision: VisionConfig


def load_config(
    root: Path = REPO_ROOT,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    data = _read_toml(root / "config" / "default.toml")
    for local in (root / "config/local.toml", root / "data/https/robot.toml"):
        if local.exists():
            data = _deep_merge(data, _read_toml(local))
    brain = {
        key: value
        for key, name in (("mac_url", "OMLX_BASE_URL"), ("mac_model", "OMLX_MODEL"))
        if (value := env(name, root))
    }
    if brain:
        data = _deep_merge(data, {"brain": brain})
    if overrides:
        data = _deep_merge(data, overrides)
    return _resolve_paths(build(Config, data, "config"), root)


def env(name: str, root: Path = REPO_ROOT) -> str:
    value = os.environ.get(name, "").strip()
    return value or read_env_file(root / ".env").get(name, "")


def read_env_file(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text().splitlines()
    except (FileNotFoundError, UnicodeDecodeError):
        return {}
    values = {}
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def _resolve_paths(obj: Any, root: Path) -> Any:
    changes = {}
    for f in dataclasses.fields(obj):
        value = getattr(obj, f.name)
        if isinstance(value, Path):
            changes[f.name] = _resolve(root, value)
        elif dataclasses.is_dataclass(value):
            changes[f.name] = _resolve_paths(value, root)
    return dataclasses.replace(obj, **changes)


def settings_with(base: InterviewSettings, changes: Mapping[str, Any]) -> InterviewSettings:
    merged = {f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    merged.update(changes)
    return build(InterviewSettings, merged, "settings")


T = typing.TypeVar("T")


def build(cls: type[T], data: Any, where: str) -> T:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected a table, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    fields = dataclasses.fields(cls)
    names = [f.name for f in fields]
    unknown = sorted(set(data) - set(names))
    missing = [
        f.name
        for f in fields
        if f.name not in data
        and f.default is dataclasses.MISSING
        and f.default_factory is dataclasses.MISSING
    ]
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {unknown}")
    if missing:
        raise ConfigError(f"{where}: missing key(s) {missing}")
    values = {n: _coerce(hints[n], data[n], f"{where}.{n}") for n in names if n in data}
    return cls(**values)


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)

    if dataclasses.is_dataclass(tp):
        return build(tp, value, where)
    if origin is Literal:
        if value not in args:
            raise ConfigError(f"{where}: must be one of {list(args)}, got {value!r}")
        return value
    if origin is tuple:
        if not isinstance(value, list | tuple):
            raise ConfigError(f"{where}: expected a list, got {type(value).__name__}")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(args[0], v, f"{where}[{i}]") for i, v in enumerate(value))
        if len(value) != len(args):
            raise ConfigError(f"{where}: expected {len(args)} items, got {len(value)}")
        return tuple(
            _coerce(a, v, f"{where}[{i}]") for i, (a, v) in enumerate(zip(args, value, strict=True))
        )
    if origin in (typing.Union, types.UnionType):
        raise ConfigError(f"{where}: optional values are not supported in config")
    if tp is Path:
        if not isinstance(value, str | Path):
            raise ConfigError(f"{where}: expected a path string")
        return Path(value)
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ConfigError(f"{where}: expected a number, got {value!r}")
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{where}: expected an integer, got {value!r}")
        return value
    if tp in (str, bool):
        if not isinstance(value, tp):
            raise ConfigError(f"{where}: expected {tp.__name__}, got {value!r}")
        return value
    raise ConfigError(f"{where}: unsupported type {tp!r}")


def _read_toml(path: Path) -> dict[str, Any]:
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve(root: Path, p: Path) -> Path:
    return p if p.is_absolute() else (root / p).resolve()
