"""Spatial scores for one physical variable at one verification time."""

import numpy as np


def improvement(value, baseline):
    if value is None or not baseline:
        return None
    return 100 * (1 - value / baseline)


def field_scores(channel, members, reference, regions=None, *, weights=None, norm_floor=0):
    """Yield scores on positive-weight cells. Members are [member, *space]."""
    reference = np.asarray(reference, dtype=float)
    members = np.asarray(members, dtype=float)
    if (
        members.ndim != reference.ndim + 1
        or members.shape[1:] != reference.shape
        or not len(members)
    ):
        raise ValueError("Expected one or more fields on the reference grid")
    w = np.broadcast_to(1.0 if weights is None else weights, reference.shape)
    if not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError("Expected finite nonnegative spatial weights")
    valid = w > 0
    if not np.isfinite(reference[valid]).all() or not np.isfinite(members[:, valid]).all():
        raise ValueError("Nonfinite field on a positive-weight cell")

    error = members.mean(0) - reference
    ensemble = len(members) > 1
    if ensemble:
        from dapper.stats import crps_ens

        spread = members.std(0, ddof=1)
        crps = crps_ens(reference, members)

    for region, mask in (regions or {"all": True}).items():
        active = valid & np.broadcast_to(np.asarray(mask, dtype=bool), reference.shape)
        count = int(active.sum())
        weight = w[active] if weights is not None else None

        def rms(field):
            if count:
                return float(np.sqrt(np.average(field[active] ** 2, weights=weight)))

        rmse = rms(error)
        norm = rms(reference)
        yield dict(
            channel=channel,
            region=region,
            count=count,
            rmse=rmse,
            relative_error=rmse / norm if count and norm > norm_floor else None,
            spread=rms(spread) if ensemble else None,
            crps=float(np.average(crps[active], weights=weight))
            if ensemble and count
            else None,
        )
