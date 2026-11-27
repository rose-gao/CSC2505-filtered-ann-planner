
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 checksum for a file."""

    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def write_manifest(
    config: dict,
    raw_dir: str | Path,
    processed_dir: str | Path,
) -> dict:
    """Record dataset provenance and reproducibility information."""

    raw_dir = Path(raw_dir)
    processed_dir = Path(processed_dir)

    raw_files = [
        raw_dir / "sift_base.fvecs",
        raw_dir / "sift_query.fvecs",
    ]

    processed_files = sorted(
        path
        for path in processed_dir.iterdir()
        if path.is_file()
        and path.suffix in {".npy", ".npz", ".csv"}
    )

    manifest = {
        "dataset": {
            "name": "SIFT1M",
            "source": "http://corpus-texmex.irisa.fr/",
        },
        "configuration": config,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "raw_files": {
            path.name: sha256_file(path)
            for path in raw_files
        },
        "processed_files": {
            path.name: sha256_file(path)
            for path in processed_files
        },
    }

    with (processed_dir / "manifest.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            indent=2,
            sort_keys=True,
        )

    return manifest
