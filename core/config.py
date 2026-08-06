"""Small, dependency-free validators shared by task construction and tests."""

from __future__ import annotations


VALID_MODES = ("cc-sim", "headless", "plain")
VALID_BACKENDS = ("docker", "daytona")


def is_truthy(value) -> bool:
    """Interpret Inspect CLI booleans without treating the string ``false`` as true."""

    return str(value).strip().lower() not in ("false", "0", "no", "off", "", "none")


def normalize_mode(mode: str) -> str:
    """Return a validated execution mode, normalized for CLI input."""

    value = str(mode).strip().lower()
    if value not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    return value


def normalize_backend(backend: str) -> str:
    """Return a validated sandbox backend, normalized for CLI input.

    Previously any unknown value (e.g. ``-T backend=Docker``) was forwarded verbatim into
    the sandbox spec and failed much later as an unregistered provider."""

    value = str(backend).strip().lower()
    if value not in VALID_BACKENDS:
        raise ValueError(f"backend must be one of {VALID_BACKENDS}, got {backend!r}")
    return value


def resolve_mode(mode: str | None, plain=False) -> str:
    """Resolve the mode once, with ``plain`` retained only as a legacy alias.

    An omitted mode follows the legacy flag. An explicit mode is authoritative; a
    contradictory legacy flag is rejected rather than producing mislabeled samples.
    """

    raw = str(mode or "").strip()
    legacy_plain = is_truthy(plain)
    if not raw:
        return "plain" if legacy_plain else "cc-sim"
    value = normalize_mode(raw)
    if legacy_plain and value != "plain":
        raise ValueError(f"mode={value!r} contradicts plain={plain!r}")
    return value


def normalize_choices(value, *, valid: set[str], label: str) -> list[str]:
    """Normalize a comma-list and reject empty or unknown experiment choices."""

    raw = value if isinstance(value, (list, tuple)) else str(value).split(",")
    choices = [str(item).strip().lower() for item in raw if str(item).strip()]
    unknown = sorted(set(choices) - valid)
    if not choices or unknown:
        raise ValueError(
            f"{label} must contain one or more of {sorted(valid)}; "
            f"got {value!r}"
        )
    return choices
