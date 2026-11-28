"""Verify the extracted benchmark files against their SHA-256 manifest."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=root / "data", help="extracted study data")
    args = parser.parse_args()
    manifest = json.loads((root / "data-manifest.json").read_text(encoding="utf-8"))

    for name, expected in manifest["files"].items():
        path = args.data / name
        if not path.is_file():
            parser.exit(1, f"Missing {path}\n")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.stat().st_size != expected["bytes"] or digest != expected["sha256"]:
            parser.exit(1, f"Checksum mismatch for {path}\n")
    print(f"Verified {len(manifest['files'])} data files")


if __name__ == "__main__":
    main()
