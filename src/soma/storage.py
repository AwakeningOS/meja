"""Atomic writes on the destination filesystem."""

from contextvars import ContextVar
import errno
import json
import os
from pathlib import Path
import tempfile

import torch


_PORTABLE_CHECKPOINT = ContextVar("soma_portable_checkpoint", default=False)


def _checkpoint_storage_tag(_storage):
    if _PORTABLE_CHECKPOINT.get():
        return "cpu"
    return None


def _default_deserialization(_storage, _location):
    return None


torch.serialization.register_package(-1, _checkpoint_storage_tag, _default_deserialization)


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    except OSError as err:
        # Some Colab Drive mounts implement only file fsync.
        if err.errno not in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP, errno.EBADF):
            raise
    finally:
        os.close(fd)


def atomic_replace(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{path.name}.", dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        write(temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        sync_directory(path.parent)


def atomic_json(path, value, *, compact=False):
    def write(temporary):
        options = {"separators": (",", ":")} if compact else {"indent": 2}
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, allow_nan=False, ensure_ascii=False, **options)
            stream.write("\n")

    atomic_replace(path, write)


def atomic_checkpoint(path, state):
    """Serialize CPU location tags while PyTorch streams each live storage."""
    token = _PORTABLE_CHECKPOINT.set(True)
    try:
        atomic_replace(path, lambda temporary: torch.save(state, temporary))
    finally:
        _PORTABLE_CHECKPOINT.reset(token)
