"""File publication and reads for MobileGym episode results."""

import json
import logging
import os
import tempfile
from pathlib import Path


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with staged:
            json.dump(value, staged, ensure_ascii=False)
        os.replace(staged.name, path)
    finally:
        Path(staged.name).unlink(missing_ok=True)


def read_rollout_row(path: Path) -> dict | None:
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        logging.getLogger(__name__).warning("Incomplete rollout result %s: %s", path, error)
        return None
    if not isinstance(row, dict):
        logging.getLogger(__name__).warning("Expected a rollout object in %s", path)
        return None
    return row
