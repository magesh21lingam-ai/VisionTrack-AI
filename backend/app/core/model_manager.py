"""Thread-safe lazy model registry enforcing CPU thread limits and LRU memory eviction."""

from __future__ import annotations

import gc
import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

from fastapi import Depends, Request

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class _RegisteredModel:
    loader: Callable[[], Any]
    unloader: Callable[[Any], None] | None = None


@dataclass
class _ActiveModel:
    model: Any
    unloader: Callable[[Any], None] | None = None
    config_key: Any = None
    last_used: float = field(default_factory=time.monotonic)


class ModelManager:
    """Lazy on-demand model registry bounded by `max_active_models` and idle timeout."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.RLock()
        self._registry: dict[str, _RegisteredModel] = {}
        self._active: OrderedDict[str, _ActiveModel] = OrderedDict()
        self._inference_locks: dict[str, threading.Lock] = {}
        self._torch_threads_configured = False

    def register(
        self,
        key: str,
        loader: Callable[[], Any],
        unloader: Callable[[Any], None] | None = None,
    ) -> None:
        """Register a lazy loader/unloader pair for a model key without loading it."""
        with self._lock:
            self._registry[key] = _RegisteredModel(loader=loader, unloader=unloader)
            self._inference_locks.setdefault(key, threading.Lock())

    def ensure_torch_cpu_threads(self) -> None:
        """Configure PyTorch CPU thread count once when a PyTorch-backed model is lazily loaded."""
        with self._lock:
            if self._torch_threads_configured:
                return
            import torch

            torch.set_num_threads(self._settings.cpu_threads)
            self._torch_threads_configured = True
            logger.info(
                "Configured PyTorch CPU threads",
                extra={"cpu_threads": self._settings.cpu_threads},
            )

    def get_inference_lock(self, key: str) -> threading.Lock:
        """Return a per-model lock to serialize CPU inference safely."""
        with self._lock:
            return self._inference_locks.setdefault(key, threading.Lock())

    def get_or_load(
        self,
        key: str,
        loader: Callable[[], Any] | None = None,
        unloader: Callable[[Any], None] | None = None,
        *,
        config_key: Any = None,
    ) -> Any:
        """Return an active model instance, lazily loading or reloading on config changes."""
        with self._lock:
            if loader is not None:
                self._registry[key] = _RegisteredModel(loader=loader, unloader=unloader)
            self._inference_locks.setdefault(key, threading.Lock())

            if key in self._active:
                entry = self._active[key]
                if entry.config_key == config_key:
                    entry.last_used = time.monotonic()
                    self._active.move_to_end(key)
                    return entry.model
                evicted = self._active.pop(key)
                self._dispose_entry(key, evicted)
                gc.collect()

            registered = self._registry.get(key)
            if registered is None:
                raise KeyError(f"Model '{key}' is not registered with ModelManager.")

            self._unload_idle_locked()

            while len(self._active) >= self._settings.max_active_models:
                evicted_key, evicted_entry = self._active.popitem(last=False)
                self._dispose_entry(evicted_key, evicted_entry)
                gc.collect()

            logger.info("Lazily loading model", extra={"model_key": key})
            model_instance = registered.loader()
            self._active[key] = _ActiveModel(
                model=model_instance,
                unloader=registered.unloader,
                config_key=config_key,
                last_used=time.monotonic(),
            )
            return model_instance

    def loaded_models(self) -> list[str]:
        """Return currently active model keys in LRU-to-MRU order."""
        with self._lock:
            return list(self._active.keys())

    def unload_idle(self) -> list[str]:
        """Unload models that have exceeded `idle_model_unload_seconds`."""
        with self._lock:
            return self._unload_idle_locked()

    def unload_all(self) -> list[str]:
        """Unload every active model and run garbage collection."""
        with self._lock:
            unloaded: list[str] = []
            while self._active:
                key, entry = self._active.popitem(last=False)
                self._dispose_entry(key, entry)
                unloaded.append(key)
            if unloaded:
                gc.collect()
            return unloaded

    def _unload_idle_locked(self) -> list[str]:
        timeout = self._settings.idle_model_unload_seconds
        if timeout <= 0 or not self._active:
            return []

        now = time.monotonic()
        expired = [
            key
            for key, entry in self._active.items()
            if (now - entry.last_used) >= timeout
        ]
        for key in expired:
            entry = self._active.pop(key)
            self._dispose_entry(key, entry)
        if expired:
            gc.collect()
        return expired

    @staticmethod
    def _dispose_entry(key: str, entry: _ActiveModel) -> None:
        try:
            if entry.unloader is not None:
                entry.unloader(entry.model)
        finally:
            logger.info("Unloaded model from memory", extra={"model_key": key})


_STATE_INIT_LOCK = threading.Lock()


def get_model_manager(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> ModelManager:
    """Return the app-scoped lazy ModelManager, creating it safely on first access."""
    manager: ModelManager | None = getattr(request.app.state, "model_manager", None)
    if manager is None:
        with _STATE_INIT_LOCK:
            manager = getattr(request.app.state, "model_manager", None)
            if manager is None:
                manager = ModelManager(settings)
                request.app.state.model_manager = manager
    return manager
