"""Install and verify the dataset snapshot accompanying this checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    bundle = json.loads((ROOT / "data-bundle.json").read_text())
    if args.archive.stat().st_size != bundle["bytes"] or sha256(args.archive) != bundle["sha256"]:
        parser.error("data archive size or SHA-256 does not match data-bundle.json")

    seen = set()
    with tarfile.open(args.archive, "r|gz") as archive:
        for member in archive:
            target = ROOT / member.name
            if (
                not member.isfile()
                or not target.resolve().is_relative_to(ROOT / "cua")
                or target.is_symlink()
                or target in seen
            ):
                raise ValueError(f"Unexpected data archive entry {member.name}")
            seen.add(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source:
                if target.exists():
                    incoming = hashlib.file_digest(source, "sha256").hexdigest()
                    if sha256(target) != incoming:
                        raise ValueError(f"Existing file differs from the data archive: {target}")
                else:
                    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as staged:
                        try:
                            shutil.copyfileobj(source, staged)
                            staged.close()
                            os.chmod(staged.name, 0o644)
                            os.replace(staged.name, target)
                        finally:
                            Path(staged.name).unlink(missing_ok=True)
    if len(seen) != bundle["members"]:
        raise ValueError(f"Expected {bundle['members']} members, installed {len(seen)}")
    print(f"Verified {len(seen)} dataset and frontend asset files")


if __name__ == "__main__":
    main()
