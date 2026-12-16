"""Variable registry: what each variable *is*, instead of comparing variable names in the code.

The code asks the registry ("is this a temperature?", "which unit?", "which lapse rate?")
and never compares against a literal such as ``"tas"``. A variable that is not registered
can be declared from the settings module without touching this file::

    VARIABLE_OVERRIDES = {
        "tdps": {"kind": "temperature", "unit": "K", "lapse_rate": 0.0065},
        "tas_min": {"lapse_rate": None},   # partial override of a registered variable
    }

``ibicus_name`` is the name the ibicus library knows the variable by, when it differs from ours
(``tas_min`` is ``tasmin`` there); it defaults to the variable name itself.

``lapse_rate`` is in K/m. One value is applied to every temperature variable: the true rate
depends on quantities we do not have (season, stability, minimum versus maximum), so the same
approximation is used for all of them, as for the sea-level pressure that models diagnose.
"""

from __future__ import annotations

import importlib
from copy import deepcopy

DEFAULT_LAPSE_RATE = 0.0065  # K/m, standard atmosphere

_TEMPERATURE = {"kind": "temperature", "unit": "K", "lapse_rate": DEFAULT_LAPSE_RATE}

DEFAULT_VARIABLES = {
    "tas": dict(_TEMPERATURE),
    "tasmin": dict(_TEMPERATURE),
    "tasmax": dict(_TEMPERATURE),
    "tas_min": {**_TEMPERATURE, "ibicus_name": "tasmin"},
    "tas_max": {**_TEMPERATURE, "ibicus_name": "tasmax"},
    "tas_mean": {**_TEMPERATURE, "ibicus_name": "tas"},
    "pr": {"kind": "precipitation", "unit": "mm/day", "lapse_rate": None},
    "sfcWind": {"kind": "wind", "unit": "m/s", "lapse_rate": None},
    "psl": {"kind": "pressure", "unit": "Pa", "lapse_rate": None},
}

_REQUIRED_FOR_NEW = ("kind", "unit")


def _settings_overrides() -> dict:
    # Resolved at call time: iriscc.settings may itself import modules that use the registry.
    settings = importlib.import_module("iriscc.settings")
    return getattr(settings, "VARIABLE_OVERRIDES", {}) or {}


def get_variable_spec(var: str, *, strict: bool = True) -> dict | None:
    """Return the spec of ``var`` (defaults merged with settings overrides).

    With ``strict=False`` an unknown variable returns ``None`` instead of raising, for code
    paths that must let unregistered variables through untouched.
    """
    spec = deepcopy(DEFAULT_VARIABLES.get(var))
    override = _settings_overrides().get(var)
    if override:
        spec = {**(spec or {}), **override}
        missing = [key for key in _REQUIRED_FOR_NEW if key not in spec]
        if missing:
            msg = f"VARIABLE_OVERRIDES[{var!r}] must define {', '.join(missing)} for a variable that is not registered"
            raise ValueError(msg)
        spec.setdefault("lapse_rate", None)
    if spec is None:
        if not strict:
            return None
        msg = f"Unknown variable: {var}. Declare it in VARIABLE_OVERRIDES in the settings module."
        raise ValueError(msg)
    return spec


def is_temperature(var: str) -> bool:
    spec = get_variable_spec(var, strict=False)
    return bool(spec) and spec["kind"] == "temperature"


def is_precipitation(var: str) -> bool:
    spec = get_variable_spec(var, strict=False)
    return bool(spec) and spec["kind"] == "precipitation"


def get_unit(var: str) -> str:
    return get_variable_spec(var)["unit"]


def get_lapse_rate(var: str) -> float | None:
    """Lapse rate in K/m for the elevation correction, or None if ``var`` gets none."""
    spec = get_variable_spec(var, strict=False)
    return None if spec is None else spec.get("lapse_rate")


def get_ibicus_name(var: str) -> str:
    """Name of ``var`` in the ibicus library (``tas_min`` -> ``tasmin``); ``var`` itself when none is declared."""
    spec = get_variable_spec(var, strict=False)
    return var if spec is None else spec.get("ibicus_name", var)


INPUT_CHANNEL_SUFFIX = " input"


def log_transformed_channels(channels) -> list[int]:
    """Indices of the ``"<var> input"`` channels whose variable is a precipitation (log10(1 + x) is applied to them)."""
    return [
        index
        for index, name in enumerate(channels)
        if name.endswith(INPUT_CHANNEL_SUFFIX) and is_precipitation(name[: -len(INPUT_CHANNEL_SUFFIX)])
    ]


# kind -> (ibicus metric names, trend type). Other kinds get no metric and an additive trend.
_BC_DIAGNOSTICS = {
    "temperature": (("cold_days", "warm_days"), "additive"),
    "precipitation": (("dry_days", "wet_days"), "multiplicative"),
}


def get_bc_diagnostics(var: str) -> tuple[list[str], str]:
    """(ibicus metric names, trend type) used to evaluate the bias correction of ``var``."""
    spec = get_variable_spec(var, strict=False)
    metric_names, trend_type = _BC_DIAGNOSTICS.get(spec["kind"] if spec else None, ((), "additive"))
    return list(metric_names), trend_type
