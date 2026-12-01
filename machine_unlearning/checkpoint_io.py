import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import is_zipfile

import torch


def saved_checkpoint_exists(path):
    try:
        with open(path, "rb") as stream:
            header = stream.read(4)
            if header == b"PK\x03\x04":
                return is_zipfile(stream)
            # Older PyTorch checkpoints can use a non-ZIP format.
            return bool(header)
    except FileNotFoundError:
        return False


def save_checkpoint(value, path):
    path = Path(path)
    temporary = NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    try:
        with temporary:
            torch.save(value, temporary)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)
