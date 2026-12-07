from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

COMOVING_FLAG_ATTR = "is_comoving"
"""HDF5 column attribute indicating whether lengths in the unit are comoving.
Set it to False for proper (non-comoving) quantities. When absent, the unit
string decides: see ``opencosmo.units.get.known_unit_is_comoving`` and
``opencosmo.units.get.infer_is_comoving``."""


class UnitSpecDict(TypedDict):
    unit: str | None
    is_comoving: bool | None


@dataclass(frozen=True)
class UnitSpec:
    """Unit metadata for a single column, as stored in the file."""

    unit: str | None
    """``unit`` attribute of the column. None when the attribute is absent."""

    is_comoving: bool | None = None
    """Whether lengths in the unit are comoving and scale with the scale factor.
    None when the column carries no explicit flag."""


def unit_spec_to_dict(spec: UnitSpec) -> UnitSpecDict:
    return {"unit": spec.unit, "is_comoving": spec.is_comoving}


def unit_spec_from_dict(data: UnitSpecDict) -> UnitSpec:
    is_comoving = data["is_comoving"]
    return UnitSpec(
        unit=data["unit"],
        is_comoving=None if is_comoving is None else bool(is_comoving),
    )
