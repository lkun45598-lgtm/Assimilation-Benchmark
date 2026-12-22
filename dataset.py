"""Read an indexed release of prepared inputs. Paths are relative to the release."""

import csv
from pathlib import Path

from omegaconf import OmegaConf


def select(root, split, sample=None):
    release = OmegaConf.load(root / "dataset.yaml")
    with (root / "samples.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids, owners, selected = set(), {}, []
    for row in rows:
        key = row["sample_id"]
        if not key or Path(key).name != key or key == ".." or key in ids:
            raise ValueError(f"Invalid or duplicate sample_id {key}")
        ids.add(key)
        if row["split"] not in ("example", "train", "validation", "test"):
            raise ValueError(f"Invalid split for {key}")
        # All windows, resolutions and sensor variants of one trajectory stay together.
        for field in ("trajectory_id", "input_id"):
            source = row[field]
            if (
                not source
                or owners.setdefault((field, source), row["split"]) != row["split"]
            ):
                raise ValueError(f"Missing or cross-split {field} for {key}")
        if row["split"] != split or (sample is not None and key != str(sample)):
            continue
        if row["task"] not in ("cycle", "replay"):
            raise ValueError(f"Invalid task for {key}")
        info = dict(
            dataset_name=release.name,
            dataset_version=release.version,
            **{k: row[k] for k in ("sample_id", "trajectory_id", "split", "scenario")},
        )
        selected.append(
            dict(
                inputs=str(root / row["inputs"]),
                input_id=row["input_id"],
                reference=str(root / row["reference"]) if row["reference"] else None,
                task=row["task"],
                forecast_origin=int(row["forecast_origin"])
                if row["forecast_origin"]
                else None,
                sample_info=info,
            )
        )
    if not selected:
        raise ValueError("No matching samples in this split")
    return selected
