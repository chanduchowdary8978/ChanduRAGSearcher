
from dataclasses import dataclass


@dataclass(frozen=True)
class Principal:
    subject: str = "ChanduOnly"
    tenant: str = "ChanduWorkspace"
    groups: tuple[str, ...] = ("workspace",)
    admin: bool = True


def principal() -> Principal:
    """Return the default authenticated demo principal."""
    return Principal()
