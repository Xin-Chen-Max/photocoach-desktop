"""Non-destructive reusable look presets stored separately from settings and projects."""
from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Iterable
from uuid import uuid4

from .safe_io import atomic_write, is_supported_raw_suffix

if TYPE_CHECKING:
    from .state import EditValues

PRESETS_SCHEMA_VERSION = 1
MAX_PRESETS = 64
MAX_PRESET_NAME_LENGTH = 80
MAX_PRESETS_BYTES = 2 * 1024 * 1024
BUILTIN_PRESET_ID_PREFIX = "builtin:"
PRESET_BUNDLE_FORMAT = "photocoach-preset-bundle"
PRESET_BUNDLE_SCHEMA_VERSION = 1
MAX_PRESET_BUNDLE_BYTES = MAX_PRESETS_BYTES
_PRESET_FIELDS = frozenset(("id", "name", "created_utc", "values"))
_DOCUMENT_FIELDS = frozenset(("schema_version", "presets"))
_BUNDLE_FIELDS = frozenset(("format", "schema_version", "exported_utc", "presets"))

LOOK_PRESET_FIELDS: tuple[str, ...] = (
    "base_rendering",
    "exposure_ev",
    "contrast",
    "highlights",
    "shadows",
    "whites",
    "blacks",
    "vibrance",
    "saturation",
    "rgb_curve",
    "color_mixer",
    "color_grading",
    "detail",
)


class PresetError(RuntimeError):
    """Fixed messages only: filesystem paths and user preset text stay private."""

    def __init__(self, code: str = "invalid") -> None:
        messages = {
            "invalid": "Saved look presets are invalid or use an unsupported version.",
            "location": "The local presets folder is unavailable.",
            "read": "Saved look presets could not be read.",
            "save": "Look presets could not be saved. Existing saved presets were preserved.",
            "clear": "Saved look presets could not be removed.",
            "bundle_invalid": "The preset bundle file is invalid or uses an unsupported version.",
            "bundle_read": "The preset bundle file could not be read.",
            "bundle_write": "The preset bundle could not be exported.",
            "bundle_exists": "The destination preset file already exists. Choose a new filename.",
            "bundle_raw": "Original RAW files (.ARW, .NEF) are read-only and cannot be overwritten.",
        }
        self.code = code if code in messages else "invalid"
        super().__init__(messages[self.code])


def is_builtin_preset_id(preset_id: object) -> bool:
    """Return True when an ID belongs to a read-only built-in starter look preset."""
    return isinstance(preset_id, str) and preset_id.startswith(BUILTIN_PRESET_ID_PREFIX)


def _require(condition: bool, code: str = "invalid") -> None:
    if not condition:
        raise PresetError(code)


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def validate_preset_name(name: str) -> str:
    """Validate and trim a human-readable preset name (1..80 characters)."""
    if not isinstance(name, str):
        raise ValueError("Preset name must be text.")
    cleaned = name.strip()
    if not cleaned or len(cleaned) > MAX_PRESET_NAME_LENGTH:
        raise ValueError(f"Preset name must be 1–{MAX_PRESET_NAME_LENGTH} characters.")
    if _has_control_chars(cleaned):
        raise ValueError("Preset name cannot contain control characters.")
    return cleaned


def _validate_preset_id(preset_id: str) -> str:
    if not isinstance(preset_id, str):
        raise ValueError("Preset ID must be text.")
    cleaned = preset_id.strip()
    if not cleaned or cleaned != preset_id or len(cleaned) > 128 or _has_control_chars(cleaned):
        raise ValueError("Invalid preset ID.")
    return cleaned


def _validate_utc(timestamp: str) -> str:
    if not isinstance(timestamp, str) or not timestamp or len(timestamp) > 64 or _has_control_chars(timestamp):
        raise ValueError("Invalid preset timestamp.")
    try:
        datetime.fromisoformat(timestamp)
    except ValueError as error:
        raise ValueError("Invalid preset timestamp.") from error
    return timestamp


def sanitize_preset_values(values: EditValues) -> EditValues:
    """Strip photo-specific geometry, spots, lens distortion/CA, and goal from a preset."""
    from .composition import Composition
    from .lens import LensCorrections
    from .state import EditValues

    if not isinstance(values, EditValues):
        raise ValueError("Preset values must be an EditValues instance.")
    return replace(
        values,
        composition=Composition(),
        spots=(),
        goal="",
        lens_corrections=LensCorrections(vignetting_ev=values.lens_corrections.vignetting_ev),
    )


@dataclass(frozen=True)
class EditPreset:
    """Immutable reusable look preset serialized separately from projects and API settings."""

    id: str
    name: str
    created_utc: str
    values: EditValues

    def __post_init__(self) -> None:
        from .state import EditValues

        object.__setattr__(self, "id", _validate_preset_id(self.id))
        object.__setattr__(self, "name", validate_preset_name(self.name))
        object.__setattr__(self, "created_utc", _validate_utc(self.created_utc))
        if not isinstance(self.values, EditValues):
            raise ValueError("Preset values must be an EditValues instance.")
        object.__setattr__(self, "values", sanitize_preset_values(self.values))

    @property
    def is_builtin(self) -> bool:
        return is_builtin_preset_id(self.id)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "created_utc": self.created_utc,
            "values": self.values.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> EditPreset:
        from .state import EditValues

        if type(data) is not dict or set(data) != _PRESET_FIELDS:
            raise ValueError("Invalid preset record.")
        return cls(
            data["id"],
            data["name"],
            data["created_utc"],
            EditValues.from_dict(data["values"]),
        )


def validate_presets(presets) -> tuple[EditPreset, ...]:
    """Validate user preset collection bounds, unique IDs, and case-insensitive unique names."""
    if not isinstance(presets, (list, tuple)):
        raise ValueError("Invalid preset collection.")
    if len(presets) > MAX_PRESETS:
        raise ValueError(f"At most {MAX_PRESETS} look presets are supported.")
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    result: list[EditPreset] = []
    for item in presets:
        if not isinstance(item, EditPreset):
            raise ValueError("Preset collection contains an invalid item.")
        if item.is_builtin:
            raise ValueError("Built-in starter presets are read-only and cannot be stored in user presets.")
        if item.id in seen_ids:
            raise ValueError("Duplicate preset ID.")
        name_key = item.name.casefold()
        if name_key in seen_names:
            raise ValueError(f"Preset '{item.name}' already exists.")
        seen_ids.add(item.id)
        seen_names.add(name_key)
        result.append(item)
    return tuple(result)


def create_preset(
    existing,
    name: str,
    values: EditValues,
    *,
    created_utc: str | None = None,
    preset_id: str | None = None,
) -> tuple[EditPreset, tuple[EditPreset, ...]]:
    """Create a validated sanitized preset and return (created, updated_tuple)."""
    current_list = validate_presets(existing)
    if len(current_list) >= MAX_PRESETS:
        raise ValueError(f"At most {MAX_PRESETS} look presets are supported.")
    if preset_id is not None and is_builtin_preset_id(preset_id):
        raise ValueError("Preset ID uses a reserved built-in prefix.")
    cleaned_name = validate_preset_name(name)
    if any(item.name.casefold() == cleaned_name.casefold() for item in current_list):
        raise ValueError(f"Preset '{cleaned_name}' already exists. Choose a new name or delete the old one.")
    stamp = created_utc if created_utc is not None else datetime.now(timezone.utc).isoformat()
    pid = preset_id if preset_id is not None else str(uuid4())
    preset = EditPreset(pid, cleaned_name, stamp, sanitize_preset_values(values))
    updated = validate_presets((*current_list, preset))
    return preset, updated


def rename_preset(
    existing,
    preset_id: str,
    new_name: str,
) -> tuple[EditPreset, tuple[EditPreset, ...]]:
    """Rename an existing preset while rejecting built-ins and case-insensitive collisions."""
    current_list = validate_presets(existing)
    if is_builtin_preset_id(preset_id):
        raise ValueError("Built-in starter presets are read-only and cannot be modified.")
    cleaned_name = validate_preset_name(new_name)
    target = next((item for item in current_list if item.id == preset_id), None)
    if target is None:
        raise ValueError("Preset not found.")
    if any(item.id != preset_id and item.name.casefold() == cleaned_name.casefold() for item in current_list):
        raise ValueError(f"Preset '{cleaned_name}' already exists.")
    renamed = replace(target, name=cleaned_name)
    updated = validate_presets(tuple(renamed if item.id == preset_id else item for item in current_list))
    return renamed, updated


def delete_preset(existing, preset_id: str) -> tuple[EditPreset, tuple[EditPreset, ...]]:
    """Remove an existing user preset by ID while rejecting read-only built-ins."""
    current_list = validate_presets(existing)
    if is_builtin_preset_id(preset_id):
        raise ValueError("Built-in starter presets are read-only and cannot be modified.")
    target = next((item for item in current_list if item.id == preset_id), None)
    if target is None:
        raise ValueError("Preset not found.")
    remaining = tuple(item for item in current_list if item.id != preset_id)
    return target, remaining


def apply_preset_values(
    current: EditValues,
    preset: EditPreset,
    *,
    include_white_balance: bool = False,
    include_local_masks: bool = False,
) -> EditValues:
    """Merge a look preset onto target EditValues while preserving photo-specific edits."""
    from .state import EditValues

    if not isinstance(current, EditValues):
        raise ValueError("Current values must be an EditValues instance.")
    if not isinstance(preset, EditPreset):
        raise ValueError("Preset must be an EditPreset instance.")
    if type(include_white_balance) is not bool or type(include_local_masks) is not bool:
        raise ValueError("Preset apply toggles must be booleans.")

    updates: dict = {field: getattr(preset.values, field) for field in LOOK_PRESET_FIELDS}
    updates["lens_corrections"] = replace(
        current.lens_corrections,
        vignetting_ev=preset.values.lens_corrections.vignetting_ev,
    )
    if include_white_balance:
        updates["raw_options"] = preset.values.raw_options
    if include_local_masks:
        updates["local_gradients"] = preset.values.local_gradients
    return replace(current, **updates)


def preset_summary_text(preset: EditPreset, *, lang: str = "en") -> str:
    """Return a concise EN/ZH summary of the look components stored in a preset."""
    from .imaging import RawOptions
    from .state import IDENTITY_CURVE

    zh = str(lang).lower().startswith("zh")
    values = preset.values
    parts: list[str] = []
    if values.base_rendering != "legacy_v1":
        parts.append("基础渲染" if zh else "Base")
    if any(
        getattr(values, name) != 0.0
        for name in ("exposure_ev", "contrast", "highlights", "shadows", "whites", "blacks")
    ):
        parts.append("影调" if zh else "Tone")
    if values.vibrance != 0.0 or values.saturation != 1.0:
        parts.append("色彩" if zh else "Color")
    if values.rgb_curve != IDENTITY_CURVE:
        parts.append("曲线" if zh else "Curve")
    if not values.color_mixer.neutral:
        parts.append("混色器" if zh else "HSL")
    if not values.color_grading.is_identity:
        parts.append("色彩分级" if zh else "Grading")
    if values.detail.active:
        parts.append("细节" if zh else "Detail")
    if values.lens_corrections.vignetting_ev != 0.0:
        parts.append("暗角" if zh else "Vignette")
    if values.raw_options != RawOptions():
        parts.append("含白平衡" if zh else "has WB")
    if values.local_gradients:
        n = len(values.local_gradients)
        parts.append(f"含{n}个蒙版" if zh else f"{n} mask" + ("s" if n != 1 else ""))
    if not parts:
        return "中性默认参数" if zh else "Neutral look defaults"
    return " · ".join(parts)


def _reject_duplicate_fields(pairs):
    result = {}
    for name, value in pairs:
        _require(name not in result)
        result[name] = value
    return result


def _reject_json_constant(_value):
    raise PresetError()


def format_preset_error(error: Exception, *, lang: str = "en") -> str:
    """Format PresetError and preset validation ValueError in English or Chinese."""
    zh = str(lang).lower().startswith("zh")
    if not zh:
        return str(error)
    if isinstance(error, PresetError):
        zh_codes = {
            "invalid": "已保存调色预设格式无效或版本不受支持。",
            "location": "本机预设存储目录不可用。",
            "read": "无法读取已保存的调色预设文件。",
            "save": "调色预设保存失败，原有预设文件已完整保留。",
            "clear": "无法移除本地预设文件。",
            "bundle_invalid": "预设包文件格式无效或版本不受支持。",
            "bundle_read": "无法读取所选预设包文件。",
            "bundle_write": "预设包文件导出失败。",
            "bundle_exists": "目标预设文件已存在，请更换新文件名。",
            "bundle_raw": "原始 RAW 文件（.ARW、.NEF）为只读保护文件，禁止覆盖。",
        }
        return zh_codes.get(error.code, zh_codes["invalid"])
    msg = str(error)
    if "Built-in starter presets are read-only" in msg:
        return "内置起步预设为只读，无法修改、删除或直接写入用户预设库。"
    if "reserved built-in prefix" in msg:
        return "预设 ID 使用了内置保留前缀。"
    if "At least one look preset is required" in msg:
        return "请先保存或导入至少一个自定义调色预设后再导出。"
    if "Preset bundle contains no presets" in msg:
        return "预设包文件中未包含任何调色预设。"
    if "Cannot import" in msg and "slots remain" in msg:
        return f"剩余可用槽位不足，无法完整导入该预设包（最多支持 {MAX_PRESETS} 个用户预设）。"
    if "already exists" in msg:
        return "同名预设已存在，请更换名称或先删除旧预设。"
    if "not found" in msg:
        return "未找到该预设。"
    if "control characters" in msg:
        return "预设名称不能包含控制字符。"
    if "Preset name must be 1" in msg:
        return f"预设名称需为 1–{MAX_PRESET_NAME_LENGTH} 个字符且不能为空。"
    if "Preset name must be text" in msg:
        return "预设名称必须为文本。"
    if f"At most {MAX_PRESETS}" in msg:
        return f"最多支持保存 {MAX_PRESETS} 个调色预设。"
    return f"预设操作失败：{msg}"


def parse_presets(raw: bytes) -> tuple[EditPreset, ...]:
    """Parse strict schema-1 presets.json bytes without mutating disk or settings."""
    try:
        _require(len(raw) <= MAX_PRESETS_BYTES)
        data = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_fields,
            parse_constant=_reject_json_constant,
        )
        _require(type(data) is dict and data.keys() == _DOCUMENT_FIELDS)
        _require(type(data["schema_version"]) is int and data["schema_version"] == PRESETS_SCHEMA_VERSION)
        _require(type(data["presets"]) is list and len(data["presets"]) <= MAX_PRESETS)
        return validate_presets([EditPreset.from_dict(item) for item in data["presets"]])
    except PresetError:
        raise
    except (UnicodeError, ValueError, TypeError, KeyError, RecursionError):
        raise PresetError() from None


class PresetStore:
    """Atomic schema-1 JSON store for reusable local look presets (``app_data_dir()/presets.json``)."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from .platform_support import AppDataLocationError, app_data_dir
            try:
                path = app_data_dir() / "presets.json"
            except AppDataLocationError:
                raise PresetError("location") from None
        self.path = Path(path)

    def _atomic_write(self, destination: Path, raw: bytes) -> None:
        temporary = None
        descriptor = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(
                prefix=".photocoach-presets-",
                suffix=".tmp",
                dir=destination.parent,
            )
            temporary = Path(name)
            with os.fdopen(descriptor, "wb") as stream:
                descriptor = None
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            temporary = None
        except (OSError, ValueError):
            raise PresetError("save") from None
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

    def load(self) -> tuple[EditPreset, ...]:
        """Load saved presets or return an empty tuple when presets.json does not exist."""
        try:
            with self.path.open("rb") as stream:
                raw = stream.read(MAX_PRESETS_BYTES + 1)
        except FileNotFoundError:
            return ()
        except (OSError, ValueError):
            raise PresetError("read") from None
        return parse_presets(raw)

    def save(self, presets) -> None:
        """Validate, preserve any damaged existing file, and atomically persist presets.json."""
        try:
            validated = validate_presets(presets)
            document = {
                "schema_version": PRESETS_SCHEMA_VERSION,
                "presets": [preset.to_dict() for preset in validated],
            }
            raw = (
                json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
            ).encode("utf-8")
        except (ValueError, TypeError, UnicodeError):
            raise PresetError("invalid") from None
        _require(len(raw) <= MAX_PRESETS_BYTES, "save")

        try:
            with self.path.open("rb") as stream:
                existing = stream.read(MAX_PRESETS_BYTES + 1)
        except FileNotFoundError:
            existing = None
        except (OSError, ValueError):
            raise PresetError("read") from None

        if existing is not None:
            if len(existing) > MAX_PRESETS_BYTES:
                raise PresetError("save")
            try:
                parse_presets(existing)
            except PresetError:
                damaged = self.path.with_name(self.path.name + ".damaged-" + uuid4().hex[:12])
                self._atomic_write(damaged, existing)

        self._atomic_write(self.path, raw)

    def clear(self) -> None:
        """Remove only presets.json without touching sibling settings or directories."""
        try:
            self.path.unlink(missing_ok=True)
        except (OSError, ValueError):
            raise PresetError("clear") from None


_BUILTIN_TIMESTAMP = "2026-01-01T00:00:00+00:00"

BUILTIN_PRESET_METADATA: dict[str, dict[str, str]] = {
    "builtin:warm_film": {
        "name_en": "Warm Film",
        "name_zh": "暖调胶片",
        "desc_en": "Golden highlights, gentle slate shadows, and soft film contrast.",
        "desc_zh": "暖金高光与微冷青灰阴影，柔和胶片反差。",
    },
    "builtin:crisp_editorial": {
        "name_en": "Crisp Editorial",
        "name_zh": "清透纪实",
        "desc_en": "Clean midtone snap, deep blues, and crisp detail clarity.",
        "desc_zh": "明快对比与清澈蓝色层次，强化细节质感。",
    },
    "builtin:muted_matte": {
        "name_en": "Muted Matte",
        "name_zh": "柔和雾感",
        "desc_en": "Lifted blacks, calmed saturation, and soft fade.",
        "desc_zh": "轻提黑位与低饱和雾面过渡，柔和耐看。",
    },
    "builtin:high_contrast_bw": {
        "name_en": "High-Contrast B&W",
        "name_zh": "高反差黑白",
        "desc_en": "Punchy monochrome S-curve with zero color cast.",
        "desc_zh": "强对比度纯黑白影调，严格中性无偏色。",
    },
    "builtin:cool_twilight": {
        "name_en": "Cool Twilight",
        "name_zh": "冷调蓝时",
        "desc_en": "Deep blue twilight shadows with controlled highlights.",
        "desc_zh": "冷调蓝时阴影与柔和暖高光平衡，抑制过曝。",
    },
}

_BUILTIN_NAME_EN_TO_ZH: dict[str, str] = {
    meta["name_en"]: meta["name_zh"] for meta in BUILTIN_PRESET_METADATA.values()
}


@lru_cache(maxsize=1)
def builtin_presets() -> tuple[EditPreset, ...]:
    """Return curated, read-only built-in starter look presets (never stored in presets.json)."""
    from .color_grading import ColorGrading, ColorWheel
    from .color_mixer import ColorMixer
    from .detail import DetailControls
    from .lens import LensCorrections
    from .state import EditValues

    return (
        EditPreset(
            "builtin:warm_film",
            "Warm Film",
            _BUILTIN_TIMESTAMP,
            EditValues(
                base_rendering="natural_v1",
                exposure_ev=0.14,
                contrast=0.16,
                highlights=-0.24,
                shadows=0.24,
                whites=0.08,
                blacks=-0.06,
                vibrance=0.18,
                saturation=0.98,
                rgb_curve=((0.0, 0.03), (0.25, 0.245), (0.75, 0.785), (1.0, 0.985)),
                color_mixer=ColorMixer(
                    (
                        (4.0, 10.0, 0.0),
                        (4.0, 16.0, 0.0),
                        (-4.0, 12.0, 0.0),
                        (-8.0, -10.0, 0.0),
                        (0.0, -8.0, 0.0),
                        (-4.0, -6.0, 0.0),
                        (0.0, -4.0, 0.0),
                        (0.0, -4.0, 0.0),
                    )
                ),
                color_grading=ColorGrading(
                    shadows=ColorWheel(212.0, 0.14, -0.02),
                    midtones=ColorWheel(38.0, 0.24, 0.02),
                    highlights=ColorWheel(44.0, 0.34, 0.02),
                    blend=0.55,
                    balance=0.12,
                ),
                detail=DetailControls(sharpening=25.0, masking=20.0, luminance_nr=0.0, chroma_nr=20.0),
                lens_corrections=LensCorrections(vignetting_ev=-0.22),
            ),
        ),
        EditPreset(
            "builtin:crisp_editorial",
            "Crisp Editorial",
            _BUILTIN_TIMESTAMP,
            EditValues(
                base_rendering="natural_v1",
                exposure_ev=0.05,
                contrast=0.22,
                highlights=-0.28,
                shadows=0.18,
                whites=0.14,
                blacks=-0.12,
                vibrance=0.16,
                saturation=1.02,
                rgb_curve=((0.0, 0.0), (0.28, 0.255), (0.72, 0.755), (1.0, 1.0)),
                color_mixer=ColorMixer(
                    (
                        (0.0, 4.0, 0.0),
                        (-2.0, 6.0, 4.0),
                        (0.0, -4.0, 2.0),
                        (4.0, 6.0, 0.0),
                        (0.0, 10.0, 0.0),
                        (-2.0, 14.0, -6.0),
                        (0.0, 0.0, 0.0),
                        (0.0, 0.0, 0.0),
                    )
                ),
                color_grading=ColorGrading(
                    shadows=ColorWheel(210.0, 0.08, 0.0),
                    highlights=ColorWheel(48.0, 0.08, 0.02),
                    blend=0.50,
                    balance=0.0,
                ),
                detail=DetailControls(sharpening=45.0, masking=30.0, luminance_nr=0.0, chroma_nr=25.0),
                lens_corrections=LensCorrections(vignetting_ev=-0.12),
            ),
        ),
        EditPreset(
            "builtin:muted_matte",
            "Muted Matte",
            _BUILTIN_TIMESTAMP,
            EditValues(
                base_rendering="neutral_v1",
                exposure_ev=0.08,
                contrast=-0.08,
                highlights=-0.30,
                shadows=0.26,
                whites=-0.12,
                blacks=0.18,
                vibrance=-0.10,
                saturation=0.82,
                rgb_curve=((0.0, 0.065), (0.22, 0.215), (0.78, 0.775), (1.0, 0.945)),
                color_mixer=ColorMixer(
                    (
                        (0.0, -10.0, 4.0),
                        (2.0, -6.0, 6.0),
                        (-6.0, -14.0, 4.0),
                        (-10.0, -22.0, 0.0),
                        (0.0, -16.0, 2.0),
                        (-6.0, -18.0, 4.0),
                        (0.0, -14.0, 0.0),
                        (0.0, -12.0, 0.0),
                    )
                ),
                color_grading=ColorGrading(
                    shadows=ColorWheel(220.0, 0.14, 0.04),
                    midtones=ColorWheel(40.0, 0.08, 0.0),
                    highlights=ColorWheel(45.0, 0.12, -0.02),
                    blend=0.65,
                    balance=-0.10,
                ),
                detail=DetailControls(sharpening=18.0, masking=25.0, luminance_nr=8.0, chroma_nr=20.0),
                lens_corrections=LensCorrections(vignetting_ev=-0.18),
            ),
        ),
        EditPreset(
            "builtin:high_contrast_bw",
            "High-Contrast B&W",
            _BUILTIN_TIMESTAMP,
            EditValues(
                base_rendering="natural_v1",
                exposure_ev=0.0,
                contrast=0.32,
                highlights=-0.35,
                shadows=-0.08,
                whites=0.12,
                blacks=-0.22,
                vibrance=0.0,
                saturation=0.0,
                rgb_curve=((0.0, 0.0), (0.22, 0.165), (0.50, 0.50), (0.78, 0.81), (1.0, 1.0)),
                color_mixer=ColorMixer(),
                color_grading=ColorGrading(),
                detail=DetailControls(sharpening=40.0, masking=25.0, luminance_nr=6.0, chroma_nr=0.0),
                lens_corrections=LensCorrections(vignetting_ev=-0.35),
            ),
        ),
        EditPreset(
            "builtin:cool_twilight",
            "Cool Twilight",
            _BUILTIN_TIMESTAMP,
            EditValues(
                base_rendering="natural_v1",
                exposure_ev=-0.25,
                contrast=0.20,
                highlights=-0.24,
                shadows=0.08,
                whites=0.02,
                blacks=-0.20,
                vibrance=0.14,
                saturation=0.90,
                rgb_curve=((0.0, 0.01), (0.30, 0.24), (0.74, 0.72), (1.0, 0.96)),
                color_mixer=ColorMixer(
                    (
                        (0.0, -6.0, 0.0),
                        (4.0, 4.0, 0.0),
                        (-4.0, -8.0, 0.0),
                        (6.0, -10.0, 0.0),
                        (-4.0, 12.0, 0.0),
                        (4.0, 16.0, -2.0),
                        (0.0, 10.0, 0.0),
                        (0.0, 0.0, 0.0),
                    )
                ),
                color_grading=ColorGrading(
                    shadows=ColorWheel(220.0, 0.48, -0.04),
                    midtones=ColorWheel(212.0, 0.34, -0.02),
                    highlights=ColorWheel(34.0, 0.16, -0.02),
                    blend=0.55,
                    balance=-0.25,
                ),
                detail=DetailControls(sharpening=35.0, masking=25.0, luminance_nr=10.0, chroma_nr=25.0),
                lens_corrections=LensCorrections(vignetting_ev=-0.30),
            ),
        ),
    )


def __getattr__(name: str):
    if name == "BUILTIN_STARTER_PRESETS":
        return builtin_presets()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def find_preset(
    user_presets,
    preset_id: str,
    *,
    include_builtin: bool = True,
) -> EditPreset | None:
    """Resolve a preset by ID across user presets and optional built-in starter looks."""
    if not isinstance(preset_id, str) or not preset_id:
        return None
    if include_builtin and is_builtin_preset_id(preset_id):
        return next((item for item in builtin_presets() if item.id == preset_id), None)
    return next((item for item in user_presets if item.id == preset_id), None)


def preset_display_name(preset: EditPreset, *, lang: str = "en") -> str:
    """Return the localized display name for built-ins, or the verbatim user preset name."""
    zh = str(lang).lower().startswith("zh")
    if preset.is_builtin and preset.id in BUILTIN_PRESET_METADATA:
        return BUILTIN_PRESET_METADATA[preset.id]["name_zh" if zh else "name_en"]
    return preset.name


def preset_description(preset: EditPreset, *, lang: str = "en") -> str:
    """Return a concise EN/ZH look note for built-in starter presets, or empty for user presets."""
    zh = str(lang).lower().startswith("zh")
    if preset.is_builtin and preset.id in BUILTIN_PRESET_METADATA:
        return BUILTIN_PRESET_METADATA[preset.id]["desc_zh" if zh else "desc_en"]
    return ""


def localize_preset_name(name: str, *, lang: str = "en") -> str:
    """Localize canonical English starter preset names in History when ZH UI is active."""
    if str(lang).lower().startswith("zh"):
        return _BUILTIN_NAME_EN_TO_ZH.get(name, name)
    return name


@dataclass(frozen=True)
class PresetImportResult:
    """Outcome of merging a portable preset bundle into the local user preset library."""

    imported: tuple[EditPreset, ...]
    updated: tuple[EditPreset, ...]
    renamed: tuple[tuple[str, str], ...]


def serialize_preset_bundle(presets, *, exported_utc: str | None = None) -> bytes:
    """Serialize validated user presets into strict portable photocoach-preset-bundle JSON."""
    validated = validate_presets(presets)
    if not validated:
        raise ValueError("At least one look preset is required to export a bundle.")
    stamp = (
        _validate_utc(exported_utc)
        if exported_utc is not None
        else datetime.now(timezone.utc).isoformat()
    )
    document = {
        "format": PRESET_BUNDLE_FORMAT,
        "schema_version": PRESET_BUNDLE_SCHEMA_VERSION,
        "exported_utc": stamp,
        "presets": [preset.to_dict() for preset in validated],
    }
    try:
        raw = (
            json.dumps(document, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2) + "\n"
        ).encode("utf-8")
    except (ValueError, TypeError, UnicodeError):
        raise PresetError("bundle_write") from None
    _require(len(raw) <= MAX_PRESET_BUNDLE_BYTES, "bundle_write")
    return raw


def parse_preset_bundle(raw: bytes) -> tuple[EditPreset, ...]:
    """Parse strict schema-1 portable preset bundle bytes without mutating disk or state."""
    try:
        if not isinstance(raw, (bytes, bytearray)) or len(raw) > MAX_PRESET_BUNDLE_BYTES:
            raise PresetError("bundle_invalid")
        data = json.loads(
            bytes(raw).decode("utf-8"),
            object_pairs_hook=_reject_duplicate_fields,
            parse_constant=_reject_json_constant,
        )
        if type(data) is not dict or data.keys() != _BUNDLE_FIELDS:
            raise PresetError("bundle_invalid")
        if data["format"] != PRESET_BUNDLE_FORMAT:
            raise PresetError("bundle_invalid")
        if type(data["schema_version"]) is not int or data["schema_version"] != PRESET_BUNDLE_SCHEMA_VERSION:
            raise PresetError("bundle_invalid")
        _validate_utc(data["exported_utc"])
        if type(data["presets"]) is not list or not (1 <= len(data["presets"]) <= MAX_PRESETS):
            raise PresetError("bundle_invalid")
        return validate_presets([EditPreset.from_dict(item) for item in data["presets"]])
    except PresetError:
        raise PresetError("bundle_invalid") from None
    except (UnicodeError, ValueError, TypeError, KeyError, RecursionError):
        raise PresetError("bundle_invalid") from None


def export_preset_bundle(
    path: str | Path,
    presets,
    *,
    exported_utc: str | None = None,
    overwrite: bool = False,
    forbidden_paths: Iterable[str | Path] = (),
) -> Path:
    """Atomically write a portable preset bundle without clobbering existing files or RAW sources."""
    raw = serialize_preset_bundle(presets, exported_utc=exported_utc)
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean.")
    destination = Path(path)
    if is_supported_raw_suffix(destination):
        raise PresetError("bundle_raw")
    forbidden_tuple = tuple(Path(item) for item in forbidden_paths)
    if destination.is_symlink():
        resolved_link = destination.expanduser().resolve(strict=False)
        if is_supported_raw_suffix(resolved_link) or any(
            is_supported_raw_suffix(item)
            and (
                resolved_link == item.expanduser().resolve(strict=False)
                or (destination.exists() and item.exists() and os.path.samefile(destination, item))
            )
            for item in forbidden_tuple
        ):
            raise PresetError("bundle_raw")
        raise PresetError("bundle_write")
    if destination.is_dir():
        raise PresetError("bundle_write")
    try:
        return atomic_write(
            destination,
            lambda tmp: tmp.write_bytes(raw),
            forbidden_paths=forbidden_tuple,
            overwrite=overwrite,
        )
    except FileExistsError:
        raise PresetError("bundle_exists") from None
    except ValueError as error:
        message = str(error)
        if "read-only" in message:
            raise PresetError("bundle_raw") from None
        if "original photo" in message:
            resolved_dest = destination.expanduser().resolve(strict=False)
            for forbidden in forbidden_tuple:
                if is_supported_raw_suffix(forbidden) and (
                    resolved_dest == forbidden.expanduser().resolve(strict=False)
                    or (destination.exists() and forbidden.exists() and os.path.samefile(destination, forbidden))
                ):
                    raise PresetError("bundle_raw") from None
        raise PresetError("bundle_write") from None
    except OSError:
        raise PresetError("bundle_write") from None


def read_preset_bundle(path: str | Path) -> tuple[EditPreset, ...]:
    """Read and validate a portable JSON preset bundle file (bounded to MAX_PRESET_BUNDLE_BYTES)."""
    try:
        with Path(path).open("rb") as stream:
            raw = stream.read(MAX_PRESET_BUNDLE_BYTES + 1)
    except (OSError, ValueError):
        raise PresetError("bundle_read") from None
    return parse_preset_bundle(raw)


def resolve_unique_preset_name(name: str, existing_names_cf: set[str]) -> str:
    """Return a validated unique preset name (appending ' (2)', ' (3)', ... within 80 chars)."""
    cleaned = validate_preset_name(name)
    if cleaned.casefold() not in existing_names_cf:
        return cleaned
    counter = 2
    while True:
        suffix = f" ({counter})"
        max_base = MAX_PRESET_NAME_LENGTH - len(suffix)
        prefix = cleaned[:max_base].rstrip() or "Preset"[:max_base]
        candidate = f"{prefix}{suffix}"
        if candidate.casefold() not in existing_names_cf:
            return candidate
        counter += 1


def merge_imported_presets(existing, incoming) -> PresetImportResult:
    """Atomically merge imported presets into the local library with fresh IDs and collision resolution."""
    current_list = validate_presets(existing)
    incoming_list = validate_presets(incoming)
    if not incoming_list:
        raise ValueError("Preset bundle contains no presets.")
    remaining = MAX_PRESETS - len(current_list)
    if len(incoming_list) > remaining:
        raise ValueError(
            f"Cannot import {len(incoming_list)} preset"
            + ("s" if len(incoming_list) != 1 else "")
            + f": only {remaining} of {MAX_PRESETS} slots remain."
        )
    used_names = {item.name.casefold() for item in current_list}
    used_ids = {item.id for item in current_list}
    imported: list[EditPreset] = []
    renamed: list[tuple[str, str]] = []
    for item in incoming_list:
        pid = str(uuid4())
        while pid in used_ids or is_builtin_preset_id(pid):
            pid = str(uuid4())
        resolved_name = resolve_unique_preset_name(item.name, used_names)
        created = EditPreset(pid, resolved_name, item.created_utc, item.values)
        imported.append(created)
        used_names.add(resolved_name.casefold())
        used_ids.add(pid)
        if resolved_name != item.name:
            renamed.append((item.name, resolved_name))
    updated = validate_presets((*current_list, *imported))
    return PresetImportResult(
        imported=tuple(imported),
        updated=updated,
        renamed=tuple(renamed),
    )
