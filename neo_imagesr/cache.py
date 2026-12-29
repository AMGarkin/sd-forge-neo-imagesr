# SPDX-FileCopyrightText: 2026 AMGarkin
# SPDX-License-Identifier: AGPL-3.0-only

"""Bound the lifetime of model resources across Forge callbacks."""

from contextlib import ExitStack, contextmanager
from threading import Timer


class ModelCache(ExitStack):
    """Own one panel's resources for a single image, batch or video."""

    def __init__(self, *, single=False):
        """Initialize a resource cache for one image, batch or video."""
        super().__init__()
        self.single = single
        self.values = {}
        self.owner = None
        self.disabled = False

    def load(self, key, factory, *args):
        """Create a resource on first use and return it for subsequent requests with the same key."""
        if key not in self.values:
            self.values[key] = factory(*args)
        return self.values[key]

    def checkpoint(self, path):
        """Keep a memory-mapped checkpoint open until the cache is closed."""
        from safetensors import safe_open

        if path not in self.values:
            self.values[path] = self.enter_context(safe_open(str(path), framework="pt", device="cpu"))
        return self.values[path]

    def close(self):
        """Release cached models and close all checkpoint handles."""
        self.values.clear()
        self.owner = None
        super().close()


# Forge serializes GPU jobs. A skipped last input can leave the batch unfinished.
_pending = {}


def _expire(slot):
    """Close an idle batch cache unless the next image has already claimed it."""
    cache = slot.pop("cache", None)
    if cache is not None:
        cache.close()


@contextmanager
def image_cache(batch, more, tiled):
    """Only keep resources while waiting for the next image of the same batch."""
    cache = None
    if _pending:
        previous, (slot, timer) = _pending.popitem()
        timer.cancel()
        if previous == batch:
            cache = slot.pop("cache", None)
        else:
            _expire(slot)
    if cache is None and (more or tiled):
        cache = ModelCache(single=not more)
    try:
        yield cache
        if more and cache is not None:
            slot = {"cache": cache}
            timer = Timer(30, _expire, (slot,))
            timer.daemon = True
            timer.start()
            _pending[batch] = slot, timer
            cache = None
    finally:
        if cache is not None:
            cache.close()
