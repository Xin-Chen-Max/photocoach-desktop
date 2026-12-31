"""Versioned local projects with audit replay and source-content verification."""
from __future__ import annotations

import copy
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from uuid import uuid4

from . import __version__
from .imaging import dependency_versions
from .safe_io import atomic_write, is_supported_raw_suffix, sha256_file
from .state import EDIT_PIPELINE_VERSION, EditState, EditValues, HistoryEntry, StateStore
from .gradients import LinearGradient, RadialGradient, gradient_from_dict
from .snapshots import EditSnapshot, validate_snapshots

MAX_PROJECT_BYTES = 64 * 1024 * 1024
# Each event can repeat a brush mask's complete point list before and after an edit.
_HISTORY_BATCH = 4
SCHEMA_VERSION = 15
_V14_MASK_KEYS = frozenset(("luma_min", "luma_max", "luma_feather", "edge_aware"))
_LEGACY_LENS_KEYS = frozenset(("distortion", "vignetting_ev"))
_V15_LENS_KEYS = frozenset(("ca_red", "ca_blue"))


class SourceMissing(FileNotFoundError):
    """The UI can offer to locate the same source by its stored hash."""


@dataclass(frozen=True, repr=False)
class ProjectCapture:
    """Save-time state and membership of the history lists, independent of the live store."""

    state: EditState
    project_id: str
    created_utc: str
    saved_utc: str
    snapshots: tuple[EditSnapshot, ...]
    undo: tuple[HistoryEntry, ...]
    redo: tuple[HistoryEntry, ...]
    _events: tuple[dict, ...]

    def to_dict(self) -> dict:
        """Return a detached document that the caller may edit."""
        document = self._for_write()
        document["history"]["events"] = copy.deepcopy(document["history"]["events"])
        return document

    def _for_write(self) -> dict:
        """Only validation and encoding may borrow the append-only event records."""
        state = self.state
        return {"format": "photocoach-project", "schema_version": SCHEMA_VERSION,
                "pipeline_version": EDIT_PIPELINE_VERSION, "project_id": self.project_id,
                "created_utc": self.created_utc, "saved_utc": self.saved_utc,
                "source": {"path": str(state.source_path), "sha256": state.photo_id},
                "state": {"revision": state.revision, "parameters": state.values.to_dict(),
                          "compare_baseline": state.compare_baseline,
                          "compare_snapshot_id": state.compare_snapshot_id},
                "snapshots": [snapshot.to_dict() for snapshot in self.snapshots],
                "history": {"events": list(self._events),
                            "undo": [entry.to_dict() for entry in self.undo],
                            "redo": [entry.to_dict() for entry in self.redo]},
                "provenance": {"application_version": __version__, "dependencies": dependency_versions()},
                "coach": {"mode": "mock", "automatic": False}}


def capture_project(store: StateStore) -> ProjectCapture:
    """Finish the gesture and pin this photo's records without serializing them."""
    store.end_drag()
    state = store.current
    if state is None:
        raise ValueError("Open a photo before saving a project.")
    # Pin a caller-relative RAW before the worker runs. On disk, relative paths
    # instead start at the project directory, just as they do in read_project.
    if not state.source_path.is_absolute():
        state = replace(state, source_path=state.source_path.absolute())
    # StateStore appends complete events and never edits them in place. New events,
    # stack changes and photo switches cannot change the captured sequences.
    return ProjectCapture(
        state, store.project_id, store.created_utc, store._now(),
        tuple(store.snapshots), tuple(store.undo_stack), tuple(store.redo_stack),
        tuple(store.events[store._event_start:]),
    )


def snapshot_project(store: StateStore) -> dict:
    """Return a detached, editable document for synchronous callers."""
    return capture_project(store).to_dict()


def _require(condition: bool, message="Project state and operation history disagree.") -> None:
    if not condition:
        raise ValueError(message)


def upgrade_project(data: dict) -> dict:
    """Normalize only known v1–v14 contracts, without writing the source project.

    Old history is enriched with neutral defaults for newer controls. The rest is still validated
    by full audit replay. New-schema files never get missing parameters filled in.
    """
    _require(isinstance(data, dict), "Invalid project document.")
    version = data.get("schema_version")
    if version not in range(1, SCHEMA_VERSION) or type(version) is not int:
        return data
    expected_pipeline = "phase1-sdr-srgb-v10" if version in (10, 11) else f"phase1-sdr-srgb-v{version}"
    _require(data.get("format") == "photocoach-project" and
             data.get("pipeline_version") == expected_pipeline, "Unsupported legacy rendering pipeline.")
    if version <= 10:
        _require("snapshots" not in data, "Legacy project cannot already carry v11 snapshots.")
        _require(isinstance(data.get("state"), dict) and "compare_snapshot_id" not in data["state"],
                 "Legacy project cannot already carry v11 snapshot comparison.")
    else:
        _require("snapshots" in data and isinstance(data["snapshots"], list), "Missing project snapshots.")
        _require(isinstance(data.get("state"), dict) and "compare_snapshot_id" in data["state"],
                 "Missing snapshot comparison state.")
    data = copy.deepcopy(data)
    additions: dict = {}
    if version <= 12:
        additions["spots"] = []
    if version <= 9:
        additions["color_grading"] = EditValues().color_grading.to_dict()
    if version <= 8:
        additions["base_rendering"] = "legacy_v1"
    if version <= 7:
        additions["lens_corrections"] = EditValues().lens_corrections.to_dict()
    if version <= 5:
        additions["local_gradients"] = []
    if version <= 4:
        additions.update(whites=0.0,blacks=0.0,vibrance=0.0)
    if version <= 3:
        additions["color_mixer"] = EditValues().color_mixer.to_dict()
    if version <= 2:
        additions["composition"] = EditValues().composition.to_dict()
    if version == 1:
        additions.update(highlights=0.0, shadows=0.0)
    legacy_keys = set(EditValues().to_dict()) - set(additions)

    def upgrade_lens(lens_dict):
        _require(isinstance(lens_dict, dict), "Invalid legacy lens correction parameters.")
        if _V15_LENS_KEYS & set(lens_dict):
            raise ValueError("Legacy project cannot carry v15 chromatic aberration fields.")
        _require(set(lens_dict) == _LEGACY_LENS_KEYS, "Invalid legacy lens correction parameters.")
        return {**lens_dict, "ca_red": 0.0, "ca_blue": 0.0}

    def parameters(value):
        _require(isinstance(value, dict) and legacy_keys <= set(value) <= (legacy_keys | ({"detail"} if version in range(8, SCHEMA_VERSION) else set())), "Invalid legacy editing parameters.")
        if version <= 13 and isinstance(value.get("local_gradients"), list):
            if any(isinstance(gradient, dict) and (_V14_MASK_KEYS & set(gradient)) for gradient in value["local_gradients"]):
                raise ValueError("Legacy project cannot carry v14 mask range/edge fields.")
        if version == 6:
            _require(isinstance(value['local_gradients'], list), 'Invalid legacy gradient collection.')
            for gradient in value['local_gradients']:
                LinearGradient.from_dict(gradient)
        elif version in (7, 8, 9, 10, 11):
            _require(isinstance(value['local_gradients'], list), 'Invalid legacy gradient collection.')
            for gradient in value['local_gradients']:
                if isinstance(gradient, dict) and gradient.get('kind') == 'radial':
                    RadialGradient.from_dict(gradient)
                else:
                    LinearGradient.from_dict(gradient)
        elif version in (12, 13, 14):
            _require(isinstance(value['local_gradients'], list), 'Invalid legacy gradient collection.')
            for gradient in value['local_gradients']:
                gradient_from_dict(gradient)
        upgraded = dict(value, **copy.deepcopy(additions))
        if version >= 8:
            upgraded["lens_corrections"] = upgrade_lens(value["lens_corrections"])
        return upgraded
    def entry(item):
        item["before"] = parameters(item["before"])
        item["after"] = parameters(item["after"])
    try:
        data["state"]["parameters"] = parameters(data["state"]["parameters"])
        if version <= 10:
            data["state"]["compare_snapshot_id"] = None
            data["snapshots"] = []
        else:
            for snap in data["snapshots"]:
                _require(isinstance(snap, dict) and "values" in snap, "Malformed legacy snapshot.")
                snap["values"] = parameters(snap["values"])
        for event in data["history"]["events"]:
            event["edit_before"] = parameters(event["edit_before"])
            event["edit_after"] = parameters(event["edit_after"])
            if event["parameter"] == "all":
                event["before"], event["after"] = parameters(event["before"]), parameters(event["after"])
            elif version >= 8 and event["parameter"] == "lens_corrections":
                event["before"] = upgrade_lens(event["before"])
                event["after"] = upgrade_lens(event["after"])
            if event["history_entry"] is not None:
                entry(event["history_entry"])
        for item in data["history"]["undo"] + data["history"]["redo"]:
            entry(item)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Malformed legacy project.") from error
    data["schema_version"] = SCHEMA_VERSION
    data["pipeline_version"] = EDIT_PIPELINE_VERSION
    return data


def validate_project(data: dict) -> tuple[list[HistoryEntry], list[HistoryEntry]]:
    """Reconstruct undo/redo from audit events instead of trusting stored stacks."""
    data = upgrade_project(data)
    _require(data.get("format") == "photocoach-project" and type(data.get("schema_version")) is int
             and data["schema_version"] == SCHEMA_VERSION, "Unsupported project format or schema version. Newer projects require a newer PhotoCoach.")
    _require(data.get("pipeline_version") == EDIT_PIPELINE_VERSION, "This project uses an unsupported rendering pipeline.")
    try:
        photo_id = data["source"]["sha256"]
        _require(isinstance(photo_id, str) and re.fullmatch("[0-9a-f]{64}", photo_id) is not None, "Invalid source SHA-256.")
        _require(isinstance(data["source"]["path"], str) and bool(data["source"]["path"]), "Invalid source reference.")
        _require(isinstance(data["project_id"], str) and bool(data["project_id"]), "Invalid project identity.")
        _require(isinstance(data["created_utc"], str), "Invalid project creation time.")
        target = EditValues.from_dict(data["state"]["parameters"])
        _require("snapshots" in data and isinstance(data["snapshots"], list), "Missing project snapshots.")
        snapshots = validate_snapshots([EditSnapshot.from_dict(item) for item in data["snapshots"]])
        snapshot_ids = {snap.id for snap in snapshots}
        _require("compare_snapshot_id" in data["state"], "Missing snapshot comparison state.")
        target_compare_snapshot = data["state"]["compare_snapshot_id"]
        _require(
            target_compare_snapshot is None or (isinstance(target_compare_snapshot, str) and bool(target_compare_snapshot)),
            "Invalid snapshot comparison reference.",
        )
        events = data["history"]["events"]
        _require(isinstance(events, list) and 1 <= len(events) <= 200000, "Invalid operation history length.")
        values = EditValues.from_dict(events[0]["edit_before"])
        _require(values == EditValues(base_rendering=values.base_rendering), "Invalid initial editing state.")
        revision, comparison, compared_snapshot = 0, False, None
        undo: list[HistoryEntry] = []
        redo: list[HistoryEntry] = []
        gesture = None
        gesture_before = None
        ids, entry_ids = set(), set()
        previous_sequence = events[0]["sequence"] - 1
        for index, event in enumerate(events):
            _require(type(event["sequence"]) is int and event["sequence"] == previous_sequence + 1)
            previous_sequence = event["sequence"]
            _require(isinstance(event["event_id"], str) and event["event_id"] not in ids)
            ids.add(event["event_id"])
            _require(event["photo_id"] == photo_id and isinstance(event["timestamp"], str))
            _require(type(event["state_version"]) is int and type(event["state_version_before"]) is int)
            _require(event["state_version_before"] == revision)
            before = EditValues.from_dict(event["edit_before"])
            after = EditValues.from_dict(event["edit_after"])
            _require(before == values)
            kind = event["type"]
            entry_before = None
            if index == 0:
                _require(kind == "photo_switch" and event["after"] == photo_id and after == EditValues(base_rendering=before.base_rendering))
            elif kind in ("parameter", "reset", "cancel", "undo", "redo", "snapshot_restore"):
                _require(after != before)
                revision += 1
                if kind in ("parameter", "cancel"):
                    parameter = event["parameter"]
                    _require(parameter in EditValues.__dataclass_fields__)
                    _require(event["before"] == StateStore._parameter_value(before, parameter))
                    _require(event["after"] == StateStore._parameter_value(after, parameter))
                    _require(replace(before, **{parameter: getattr(after, parameter)}) == after)
                else:
                    _require(event["parameter"] == "all" and event["before"] == before.to_dict() and event["after"] == after.to_dict())
                if kind == "reset":
                    _require(after == EditValues(goal=before.goal, base_rendering=before.base_rendering) and gesture is None)
                    entry_before = before
                elif kind == "snapshot_restore":
                    _require(gesture is None and event["transaction_id"] is None and event["phase"] == "end")
                    entry_before = before
                elif kind == "parameter":
                    if gesture is None:
                        _require(event["transaction_id"] is None and event["phase"] == "end")
                        entry_before = before
                    else:
                        _require(event["transaction_id"] == gesture and event["phase"] == "update")
                elif kind == "cancel":
                    _require(gesture is not None and after == gesture_before)
                elif kind == "undo":
                    _require(gesture is None and bool(undo))
                    entry = undo.pop()
                    _require(event["undo_of"] == entry.id and before == entry.after and after == entry.before)
                    redo.append(entry)
                elif kind == "redo":
                    _require(gesture is None and bool(redo))
                    entry = redo.pop()
                    _require(event["redo_of"] == entry.id and before == entry.before and after == entry.after)
                    undo.append(entry)
            elif kind == "compare":
                _require(gesture is None and before == after and type(event["after"]) is bool)
                _require(event["before"] == comparison and event["after"] != comparison)
                _require(not event["after"] or compared_snapshot is None)
                comparison = event["after"]
                revision += 1
            elif kind == "compare_snapshot":
                _require(gesture is None and before == after and event["parameter"] == "compare_snapshot_id")
                _require(event["before"] == compared_snapshot and event["after"] != compared_snapshot)
                _require(event["after"] is None or (isinstance(event["after"], str) and bool(event["after"])))
                _require(event["after"] is None or not comparison)
                compared_snapshot = event["after"]
                revision += 1
            elif kind in ("snapshot_save", "snapshot_delete"):
                _require(gesture is None and before == after and event["parameter"] == "snapshots")
                meta = event["after"] if kind == "snapshot_save" else event["before"]
                other = event["before"] if kind == "snapshot_save" else event["after"]
                _require(
                    other is None
                    and isinstance(meta, dict)
                    and set(meta) == {"id", "name"}
                    and isinstance(meta["id"], str)
                    and bool(meta["id"])
                    and isinstance(meta["name"], str)
                    and bool(meta["name"])
                )
            elif kind == "gesture":
                _require(before == after)
                if event["phase"] == "begin":
                    _require(gesture is None and isinstance(event["transaction_id"], str))
                    gesture, gesture_before = event["transaction_id"], before
                else:
                    _require(gesture is not None and event["transaction_id"] == gesture)
                    _require(event["phase"] in ("end", "cancel"))
                    if event["phase"] == "cancel":
                        _require(after == gesture_before)
                    elif after != gesture_before:
                        entry_before = gesture_before
                    gesture, gesture_before = None, None
            elif kind in ("preview_ready", "project_open"):
                _require(before == after)
                if kind == "preview_ready":
                    _require(event["after"] == revision)
            else:
                raise ValueError("Unknown operation in project history.")
            _require(event["state_version"] == revision and event["requested_preview_version"] == revision)
            shown = event["displayed_preview_version"]
            _require(shown is None or (type(shown) is int and 0 <= shown <= revision))
            if entry_before is not None:
                entry_data = event["history_entry"]
                _require(isinstance(entry_data, dict) and isinstance(entry_data["id"], str) and entry_data["id"] not in entry_ids)
                entry_ids.add(entry_data["id"])
                entry = HistoryEntry(entry_data["id"], entry_data["label"],
                                     EditValues.from_dict(entry_data["before"]), EditValues.from_dict(entry_data["after"]))
                _require(entry.before == entry_before and entry.after == after)
                undo.append(entry)
                redo.clear()
            else:
                _require(event["history_entry"] is None)
            values = after
        _require(gesture is None, "Project contains an unfinished editing gesture.")
        _require(type(data["state"]["revision"]) is int and data["state"]["revision"] == revision and target == values)
        _require(type(data["state"]["compare_baseline"]) is bool and data["state"]["compare_baseline"] == comparison)
        _require(target_compare_snapshot == compared_snapshot)
        _require(not (comparison and compared_snapshot is not None))
        _require(compared_snapshot is None or compared_snapshot in snapshot_ids)
        _require(data["history"]["undo"] == [entry.to_dict() for entry in undo])
        _require(data["history"]["redo"] == [entry.to_dict() for entry in redo])
        return undo, redo
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError("Malformed or inconsistent project data.") from error


def _encode_project(data: dict) -> bytes:
    """Bound each history encoding call so the GUI can run between batches."""
    encode = json.JSONEncoder(ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode
    history = data["history"]
    if len(history["events"]) <= _HISTORY_BATCH:
        return encode(data).encode("utf-8")

    def fragments(mapping):
        yield b"{"
        for index, (key, value) in enumerate(mapping.items()):
            if index:
                yield b","
            if mapping is data and key == "history":
                yield b'"history":'
                yield from fragments(history)
            elif mapping is history and key in ("events", "undo", "redo"):
                yield encode(key).encode("ascii") + b":["
                for start in range(0, len(value), _HISTORY_BATCH):
                    if start:
                        yield b","
                    # Strip only the outer brackets of each complete JSON array.
                    yield encode(value[start:start + _HISTORY_BATCH])[1:-1].encode("utf-8")
                yield b"]"
            else:
                yield encode({key: value})[1:-1].encode("utf-8")
        yield b"}"

    return b"".join(fragments(data))


def write_project(path: Path, data: dict | ProjectCapture, *, overwrite: bool = False) -> Path:
    """Run in a worker. Overwrite is permitted only after explicit UI consent."""
    if path.suffix.lower() not in (".photocoach", ".json"):
        raise ValueError("Projects use .photocoach or .json files.")
    data = data._for_write() if isinstance(data, ProjectCapture) else upgrade_project(copy.deepcopy(data))
    project_dir = path.expanduser().parent.resolve(strict=True)
    source = (project_dir / data["source"]["path"]).resolve(strict=True)
    _require(sha256_file(source) == data["source"]["sha256"], "The original photo has changed; project save stopped.")
    data["source"]["byte_length"] = source.stat().st_size
    validate_project(data)
    # Keep a folder portable without recording its parents or introducing ../ links.
    if source.is_relative_to(project_dir):
        data["source"]["path"] = source.relative_to(project_dir).as_posix()
    # Check the bytes we publish. Text-mode newline conversion on Windows
    # could otherwise push an accepted project over the reader's size limit.
    content = _encode_project(data)
    if len(content) > MAX_PROJECT_BYTES:
        raise ValueError("Project history exceeds the 64 MiB format limit.")
    return atomic_write(project_dir / path.name, lambda temporary: temporary.write_bytes(content),
                        forbidden_paths=(source,), overwrite=overwrite)


def read_project(path: Path, *, source_override: Path | None = None) -> StateStore:
    """Read, replay, and authenticate a project before it can replace UI state."""
    if path.stat().st_size > MAX_PROJECT_BYTES:
        raise ValueError("Project exceeds the 64 MiB format limit.")
    def invalid_constant(value):
        raise ValueError(f"Invalid JSON number: {value}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=invalid_constant)
    legacy = isinstance(data, dict) and type(data.get("schema_version")) is int and data.get("schema_version") in range(1, SCHEMA_VERSION)
    data = upgrade_project(data)
    undo, redo = validate_project(data)
    snapshots = list(validate_snapshots([EditSnapshot.from_dict(item) for item in data["snapshots"]]))
    compare_snapshot = next((snap for snap in snapshots if snap.id == data["state"]["compare_snapshot_id"]), None)
    source = source_override or Path(data["source"]["path"])
    if not source.is_absolute():
        source = path.parent / source
    if not source.is_file():
        raise SourceMissing("The project's original RAW could not be found. Locate the same original photo.")
    source = source.resolve(strict=True)
    _require(is_supported_raw_suffix(source), "The project must reference a Sony .ARW or Nikon .NEF photo.")
    _require(sha256_file(source) == data["source"]["sha256"], "The selected RAW does not match this project's source hash.")
    _require(data["source"].get("byte_length") == source.stat().st_size, "The source file size does not match the project.")
    store = StateStore()
    if legacy:
        store.load_warnings.append(
            f"Legacy project restored; existing edits are preserved. Saving uses format v{SCHEMA_VERSION}, which older PhotoCoach versions cannot open."
        )
    recorded = data.get("provenance", {}).get("dependencies", {})
    current_versions = dependency_versions()
    changed = [name for name in ("rawpy", "libraw", "numpy") if recorded.get(name) != current_versions.get(name)]
    if changed:
        store.load_warnings.append("Rendering dependencies differ: " + ", ".join(changed) +
                                   ". Parameters were restored; pixel-identical rendering across versions is not guaranteed.")
    store.project_id = data["project_id"]
    store.created_utc = data["created_utc"]
    store.snapshots = snapshots
    store._saved_snapshots = tuple(snapshots)
    store.current = EditState(data["source"]["sha256"], source, str(uuid4()),
                              revision=data["state"]["revision"], compare_baseline=data["state"]["compare_baseline"],
                              compare_snapshot=compare_snapshot)
    store.current = store.current.with_values(EditValues.from_dict(data["state"]["parameters"]))
    store.events = copy.deepcopy(data["history"]["events"])
    store.undo_stack, store.redo_stack = undo, redo
    store._saved_revision = store.current.revision
    store._record("project_open", None, None, None)
    return store
