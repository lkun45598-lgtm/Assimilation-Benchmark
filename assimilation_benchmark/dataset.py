"""Read an indexed release of prepared inputs. Paths are relative to the release."""

import csv
from math import isfinite
from pathlib import Path

from omegaconf import OmegaConf


def select(root, split, sample=None):
    release = OmegaConf.load(root / "dataset.yaml")
    calibration = release.get("calibration", {})
    if calibration:
        if calibration.get("split") not in ("train", "independent") or not calibration.get(
            "source"
        ):
            raise ValueError("Calibration needs a train or independent source")
        values = [*calibration.get("scales", {}).values(), calibration.get("tau", 1)]
        if not all(isfinite(v) and v > 0 for v in values):
            raise ValueError("Calibration scales and tau must be finite and positive")
    with (root / "samples.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ids, owners, selected = set(), {}, []
    parents, inputs = {}, {}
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
        trajectory = row["trajectory_id"]
        parent = row.get("parent_id") or trajectory
        if (
            parents.setdefault(trajectory, parent) != parent
            or owners.setdefault(("parent", parent), row["split"]) != row["split"]
        ):
            raise ValueError(f"Inconsistent or cross-split parent_id for {key}")
        if inputs.setdefault(row["input_id"], trajectory) != trajectory:
            raise ValueError(f"Conflicting trajectory for input_id in {key}")
        if not row["scenario"] or (
            "scenarios" in release and row["scenario"] not in release.scenarios
        ):
            raise ValueError(f"Unknown scenario for {key}")
        if row["task"] not in ("cycle", "replay"):
            raise ValueError(f"Invalid task for {key}")
        if row["task"] == "replay" and row["forecast_origin"]:
            raise ValueError("A replay has no forecast_origin")
        frame, source = row.get("frame"), row.get("background_run")
        if row["task"] == "cycle" and (frame or source):
            raise ValueError("Only replay samples can set frame or background_run")
        if row["split"] != split or (sample is not None and key != str(sample)):
            continue
        info = dict(
            dataset_name=release.name,
            dataset_version=release.version,
            system=release.get("system", release.name),
            metrics_version=release.get("metrics_version", "1"),
            parent_id=parent,
            **{k: row[k] for k in ("sample_id", "trajectory_id", "split", "scenario")},
        )
        selected.append(
            dict(
                inputs=str(root / row["inputs"]),
                input_id=row["input_id"],
                reference=str(root / row["reference"]) if row["reference"] else None,
                task=row["task"],
                frame=int(frame) if frame else None,
                background_run=str(root / source) if source else None,
                forecast_origin=int(row["forecast_origin"])
                if row["forecast_origin"]
                else None,
                sample_info=info,
                calibration=OmegaConf.to_container(calibration) if calibration else {},
            )
        )
    if not selected:
        raise ValueError("No matching samples in this split")
    return selected
