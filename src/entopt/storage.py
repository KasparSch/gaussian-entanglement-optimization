"""Saving and loading results.

The original code wrote bare ``np.savez`` archives, so everything came back as
``arr_0``, ``arr_1``, ... and the only record of what those meant was the order
of arguments at the call site.  Results here are saved with **named** arrays plus
a metadata header, and :func:`load_result` refuses to silently hand back an
archive whose contents it does not recognise.

:func:`load_legacy_npz` reads the old positional archives, given the names the
positions stood for.
"""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

__all__ = [
    "save_result",
    "load_result",
    "load_legacy_npz",
    "run_metadata",
    "git_revision",
    "LEGACY_LAYOUTS",
]

_METADATA_KEY = "__metadata__"


def _jsonable(value: Any) -> Any:
    """Best-effort conversion of metadata values to something JSON can hold."""
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def save_result(
    path: str | Path,
    arrays: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, Any] | None = None,
    compress: bool = True,
) -> Path:
    """Write named arrays plus a JSON metadata header to an ``.npz`` file.

    Parameters
    ----------
    arrays
        Name -> array.  Names must be valid identifiers so they survive the
        round trip unambiguously.
    metadata
        Anything describing the run: parameter sets, solver options, git commit.
        Dataclasses are converted automatically.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    for name in arrays:
        if not name.isidentifier():
            raise ValueError(f"array name {name!r} is not a valid identifier")
        if name == _METADATA_KEY:
            raise ValueError(f"{_METADATA_KEY!r} is reserved")

    payload = {name: np.asarray(value) for name, value in arrays.items()}
    payload[_METADATA_KEY] = np.array(json.dumps(_jsonable(metadata or {}), indent=2))

    writer = np.savez_compressed if compress else np.savez
    writer(path, **payload)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def load_result(path: str | Path, *, require: Sequence[str] = ()) -> tuple[dict, dict]:
    """Read an archive written by :func:`save_result`.

    Returns
    -------
    ``(arrays, metadata)``

    Raises
    ------
    KeyError
        If any name in ``require`` is missing -- so a renamed field fails loudly
        instead of yielding an array of the wrong quantity.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        names = [name for name in archive.files if name != _METADATA_KEY]
        arrays = {name: archive[name] for name in names}
        metadata = (
            json.loads(str(archive[_METADATA_KEY])) if _METADATA_KEY in archive.files else {}
        )

    missing = [name for name in require if name not in arrays]
    if missing:
        raise KeyError(
            f"{path} is missing required arrays {missing}; it contains {sorted(arrays)}"
        )
    return arrays, metadata


def git_revision(repository: str | Path | None = None) -> str:
    """Current commit hash, or ``"unknown"`` outside a git checkout.

    Recorded in every archive so a number can be traced back to the code that
    produced it.
    """
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repository) if repository else None,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def run_metadata(model, horizon=None, **extra: Any) -> dict:
    """Everything needed to reproduce a run, ready to pass to :func:`save_result`.

    Captures the parameter set, the model's structural flags, the horizon and the
    git revision; anything else you pass as a keyword is merged in.

    >>> metadata = run_metadata(model, horizon, nu_max=0.3, note="scan A")
    """
    metadata: dict[str, Any] = {
        "git_revision": git_revision(),
        "parameters": getattr(model, "parameters", None),
        "model": {
            "type": type(model).__name__,
            "normalise": getattr(model, "normalise", None),
            "single_control": getattr(model, "single_control", None),
            "differential_measurement": getattr(model, "differential_measurement", None),
            "dynamic_measurement_noise": getattr(model, "dynamic_measurement_noise", None),
            "vacuum_level": model.vacuum_level,
            "mode_frequencies": model.mode_frequencies(),
        },
    }
    if horizon is not None:
        metadata["horizon"] = {
            "period": horizon.period,
            "n_steps": horizon.n_steps,
            "dt": horizon.dt,
        }
    metadata.update(extra)
    return metadata


#: What the positional ``arr_N`` entries of the pre-1.0 data files meant.
#: Used by :func:`load_legacy_npz` so the archives already on disk stay readable.
LEGACY_LAYOUTS: dict[str, tuple[str, ...]] = {
    "conditional_modulation_log_neg": ("nu_bounds", "xi_bounds", "log_negativity"),
    "cond_log_neg_mass_inbalance": ("log_negativity", "mass_ratio"),
    "max_log_neg_init_list": ("log_negativity", "excess_trace"),
    "unc_single_traj": ("time", "state", "modulation", "gains"),
}


def load_legacy_npz(path: str | Path, names: Sequence[str] | str) -> dict[str, np.ndarray]:
    """Read an old positional archive, attaching names to ``arr_0, arr_1, ...``.

    Parameters
    ----------
    names
        Either an explicit sequence of names or a key of :data:`LEGACY_LAYOUTS`.
    """
    if isinstance(names, str):
        try:
            names = LEGACY_LAYOUTS[names]
        except KeyError:
            raise KeyError(
                f"unknown legacy layout {names!r}; known: {sorted(LEGACY_LAYOUTS)}"
            ) from None

    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        stored = [name for name in archive.files if name.startswith("arr_")]
        stored.sort(key=lambda name: int(name.split("_")[1]))
        if len(stored) != len(names):
            raise ValueError(
                f"{path} holds {len(stored)} arrays but {len(names)} names were given: "
                f"{list(names)}"
            )
        return {name: archive[key] for name, key in zip(names, stored)}
