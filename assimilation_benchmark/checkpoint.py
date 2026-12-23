"""One local restart point per method. Only load checkpoints from trusted runs."""

import json
import pickle
import random

import numpy as np


def state(obj):
    return obj.state_dict() if hasattr(obj, "state_dict") else None


def restore(obj, values):
    if values is not None:
        obj.load_state_dict(values)


def commit(path, analysis, index, method, case, branch, costs):
    folder = path.parent
    pending = folder / "pending.npy"
    np.save(pending, analysis)
    # Append only this update and its preceding forecast, even on long trajectories.
    with (folder / "steps.jsonl").open("ab" if index > 1 else "wb") as log:
        log.write((json.dumps(costs[-2:] if index > 1 else costs[-1:]) + "\n").encode())
        offset = log.tell()
    data = (
        index,
        offset,
        state(method),
        state(case),
        branch,
        random.getstate(),
        np.random.get_state(),
    )
    tmp = folder / "checkpoint.tmp"
    with tmp.open("wb") as out:
        pickle.dump(data, out, protocol=5)
    tmp.replace(folder / "checkpoint.pkl")
    pending.replace(path)


def restart(folder, method, case, costs, frames):
    with (folder / "checkpoint.pkl").open("rb") as f:
        index, offset, algorithm, solver, branch, python_rng, numpy_rng = pickle.load(f)
    path = folder / f"analysis_{frames[index]}.npy"
    if not path.exists():
        # The process stopped after committing the state but before publishing its array.
        (folder / "pending.npy").replace(path)
    with (folder / "steps.jsonl").open("r+b") as log:
        log.truncate(offset)
        for line in log:
            costs.extend(json.loads(line))
    restore(method, algorithm)
    restore(case, solver)
    random.setstate(python_rng)
    np.random.set_state(numpy_rng)
    return index, branch, np.load(path)
