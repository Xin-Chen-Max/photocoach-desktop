"""Local AI (Ollama) runtime lifecycle, first-run Existing-mode detection, and dialog wiring.

Keeps ``window.local_runtime``, ``window.local_config``, and ``window._local_dialog`` directly
on ``MainWindow`` so existing callers and test monkeypatches remain 100% compatible while
keeping ``app.py`` focused on workspace coordination.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from .api_coach import ApiConfig
from .connections import ConnectionBook, connection_from_settings
from .local_runtime import (
    LocalConfig,
    LocalRuntime,
    LocalSettingsStore,
    probe_existing_ollama,
    suggest_initial_service,
)
from .ollama_client import ENDPOINT
from .platform_support import device_label
from .settings import ApiSettings


def local_status_texts(config: ApiConfig, *, zh: bool) -> tuple[str, str]:
    """Return ``(connection_text, coach_hint_text)`` for an active local Ollama connection."""
    device_en, _device_zh = device_label()
    device_cap = device_en[0].upper() + device_en[1:]
    if zh:
        return (
            f"本机 AI · {config.model}\n无需 API 密钥 · 仅限本机",
            "照片仅在本机分析 · 手动触发",
        )
    return (
        f"Local AI · {config.model}\nNo API key · {device_cap} only",
        f"Photo analysis on {device_en} only · Manual",
    )


class LocalAIController:
    """Coordinates ``LocalRuntime`` and ``LocalModelsDialog`` for a ``MainWindow``."""

    def __init__(self, window) -> None:
        self._window = window

    def initialize(self, local_path: Path) -> str:
        """Create ``LocalRuntime``, load ``local_ai.json``, and sync budget/endpoint state."""
        window = self._window
        window.local_runtime = LocalRuntime(LocalSettingsStore(local_path))
        notice = ""
        try:
            window.local_config = window.local_runtime.store.load()
        except ValueError:
            window.local_config = LocalConfig()
            notice = " Local AI settings need to be configured again."
        window.local_budget.configure(call_limit=window.local_config.call_limit)
        if window.api_settings is not None and window.api_settings.config.protocol == "ollama":
            try:
                synced_cfg = replace(
                    window.api_settings.config,
                    endpoint=window.local_config.endpoint,
                    model=window.local_config.model,
                )
                window.api_settings = replace(window.api_settings, config=synced_cfg)
            except Exception:
                pass
        return notice

    def open_dialog(self) -> None:
        window = self._window
        if window._network_active is not None or window._reviewing or window._closing:
            return
        if window._local_dialog and window._local_dialog.isVisible():
            window._local_dialog.raise_()
            return
        from .local_models_ui import LocalModelsDialog

        config = window.local_config
        if (
            not window.local_runtime.store.path.exists()
            and config.service_mode == "managed"
            and not config.verified_digest
            and not config.engine_path
        ):
            config = suggest_initial_service(
                config,
                settings_saved=False,
                probe=lambda port: probe_existing_ollama(port, timeout=0.15),
            )
            window.local_config = config
        dialog = LocalModelsDialog(window, window.local_runtime, config)
        window._local_dialog = dialog
        dialog.selected.connect(window._use_local_config)

        def _sync_local_on_close() -> None:
            window.local_config = dialog.config
            if window.api_settings is not None and window.api_settings.config.protocol == "ollama":
                try:
                    synced_cfg = replace(
                        window.api_settings.config,
                        endpoint=window.local_config.endpoint,
                        model=window.local_config.model,
                    )
                    window.api_settings = replace(window.api_settings, config=synced_cfg)
                except Exception:
                    pass
            window._update_coach_status()

        dialog.finished.connect(_sync_local_on_close)
        dialog.show()

    def use_config(self, config: LocalConfig) -> None:
        window = self._window
        if window._network_active is not None or window._reviewing or window._closing:
            return
        window.local_config = config
        window.local_budget.configure(call_limit=config.call_limit)
        endpoint = getattr(config, "endpoint", ENDPOINT)
        settings = ApiSettings(
            ApiConfig(endpoint, config.model, "ollama", 300, 0),
            {"call_limit": config.call_limit},
            key_environment="",
            remember_settings=True,
        )
        book = window.connection_book or ConnectionBook()
        if window.api_settings and book.active:
            window._session_settings[book.active] = window.api_settings
        existing = book.connection_for_provider("ollama")
        connection = connection_from_settings(settings, connection_id=existing.id if existing else None)
        window.connection_book = book.with_connection(connection)
        window.api_settings = settings
        window._session_settings[connection.id] = settings
        window._review_settings = None
        window.coach_mode.setCurrentIndex(1)
        window._invalidate_coach(
            "Local AI selected. Analysis is manual; no photo has been sent.",
            keep_reference=True,
            coach_changed=True,
        )
        window._persist_connection_book()
        window._update_coach_status()
        if window._local_dialog:
            window._local_dialog.accept()

    def sync_selected_model(self, model: str) -> None:
        window = self._window
        if hasattr(window.local_config, "with_active_model"):
            try:
                window.local_config = window.local_config.with_active_model(model)
                window.local_runtime.store.save(window.local_config)
            except Exception:
                pass

    def refresh_dialog_if_visible(self) -> None:
        dialog = self._window._local_dialog
        if dialog and dialog.isVisible():
            dialog.refresh()

    def is_dialog_busy(self) -> bool:
        dialog = self._window._local_dialog
        return bool(dialog and dialog.busy)

    def build_batch_preparer(self, api_cfg: ApiConfig):
        if getattr(api_cfg, "protocol", "") != "ollama":
            return None
        window = self._window
        local_cfg = window.local_config
        return lambda cancel, cfg=local_cfg: window.local_runtime.ensure_ready(cfg, cancel)

    def stop(self) -> None:
        self._window.local_runtime.stop()
