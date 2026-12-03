from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Any

import astropy.cosmology.units as cu
import astropy.units as u

# m_p is injected into astropy.constants at runtime, so no static tool can see it.

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    import h5py
    import numpy as np

    from opencosmo.dtypes.cosmology import FlrwCosmology
    from opencosmo.units.types import AnyUnit, UnitValue

from opencosmo.units.convention import UnitConvention
from opencosmo.units.converters import get_unit_transitions

KNOWN_UNITS = {
    "comoving Mpc/h": u.Mpc / cu.littleh,
    "comoving (Mpc/h)^2": (u.Mpc / cu.littleh) ** 2,
    "comoving (Mpc/h)^3": (u.Mpc / cu.littleh) ** 3,
    "comoving h/Mpc": cu.littleh / u.Mpc,
    "comoving km/s": u.km / u.s,
    "comoving (km/s)^2": (u.km / u.s) ** 2,
    "Msun/h": u.Msun / cu.littleh,
    "Msun/yr": u.Msun / u.yr,
    "K": u.K,
    "comoving (Msun/h * (km/s) * Mpc/h)": (u.Msun / cu.littleh)
    * (u.km / u.s)
    * (u.Mpc / cu.littleh),
    "log10(erg/s)": u.DexUnit("erg/s"),
    "h^2 keV / (comoving cm)^3": (cu.littleh**2) * u.keV / (u.cm**3),
    "keV * cm^2": u.keV * u.cm**2,
    "cm^-3": u.cm**-3,
    "Gyr": u.Gyr,
    "Msun/h / (comoving Mpc/h)^3": (u.Msun / cu.littleh) / (u.Mpc / cu.littleh) ** 3,
    "Msun/h * km/s": (u.Msun / cu.littleh) * (u.km / u.s),
    "H0^-1": (u.s * (1 * u.Mpc).to(u.km).value).to(u.Gyr) / (100 * cu.littleh),
    "Msun * (km/s)^2": (u.Msun) * (u.km / u.s) ** 2,
}

# Known unit strings are comoving when labeled "comoving", except for these.
__KNOWN_UNIT_COMOVING_EXCEPTIONS = {"Msun/h * km/s": True}


def known_unit_is_comoving(unit_string: str | None) -> bool | None:
    """
    Whether a unit string from ``KNOWN_UNITS`` is comoving, or None if the string
    is not a known unit.
    """
    if unit_string is None or unit_string not in KNOWN_UNITS:
        return None
    return __KNOWN_UNIT_COMOVING_EXCEPTIONS.get(unit_string, "comoving" in unit_string)


def infer_is_comoving(unit: AnyUnit) -> bool:
    """
    Infer whether a unit with no explicit comoving label is comoving. Units whose
    largest length is kpc or smaller describe small-scale physical quantities and
    are treated as non-comoving. Velocity factors (km^n s^-n) are ignored, since
    km/s is used for velocities at every scale.
    """
    base = unit.physical_unit if isinstance(unit, u.FunctionUnitBase) else unit
    if not isinstance(base, u.UnitBase):
        return True
    powers = dict(zip(base.bases, base.powers))
    km_power = powers.get(u.km, 0)
    s_power = powers.get(u.s, 0)
    if km_power * s_power < 0:
        sign = 1 if km_power > 0 else -1
        powers[u.km] = km_power - sign * min(abs(km_power), abs(s_power))
    lengths = [b for b, p in powers.items() if p != 0 and b.physical_type == "length"]
    return not lengths or max(b.to(u.kpc) for b in lengths) > 1


_PHYSICALITY_ORDER = (
    UnitConvention.SCALEFREE,
    UnitConvention.COMOVING,
    UnitConvention.PHYSICAL,
)


class UnitApplicator:
    def __init__(
        self,
        units: dict[UnitConvention, AnyUnit],
        base_convention: UnitConvention,
        converters: dict[UnitConvention, Callable],
        invserse_converters: dict[UnitConvention, Callable],
        prefactor: float | None = None,
        is_comoving: bool = True,
    ):
        self.__units = units
        self.__is_comoving = is_comoving
        self.__base_convention = base_convention
        self.__converters = converters
        self.__inv_converters = invserse_converters
        self.__prefactor = prefactor

    @classmethod
    def static(cls, base_unit: AnyUnit | None, base_convention: UnitConvention):
        """
        Unit applicator for a column that does not transform under changes in unit convention.
        This column CAN still be transformed explicitly to an equivalent unit.
        """
        if base_unit is None:
            return UnitApplicator({}, base_convention, {}, {})
        units = {base_convention: base_unit}
        if base_convention in [UnitConvention.COMOVING, UnitConvention.SCALEFREE]:
            units[UnitConvention.PHYSICAL] = base_unit
        if base_convention == UnitConvention.SCALEFREE:
            units[UnitConvention.COMOVING] = base_unit
        # Static columns never scale, so they are written as non-comoving.
        return UnitApplicator(units, base_convention, {}, {}, is_comoving=False)

    @classmethod
    def from_unit(
        cls,
        base_unit: UnitValue,
        base_convention: UnitConvention,
        cosmology: FlrwCosmology,
        is_comoving: bool | None = True,
    ):
        if base_unit is None:
            # Certain "units" are not actually units (e.g. m_p)
            return UnitApplicator({}, base_convention, {}, {})
        if isinstance(base_unit, u.Quantity):
            prefactor = base_unit.value
            base_unit = base_unit.unit
        else:
            prefactor = None
        if is_comoving is None:
            is_comoving = infer_is_comoving(base_unit)

        trans, inv_trans, units = get_unit_transitions(
            base_unit, base_convention, cosmology, is_comoving
        )

        return UnitApplicator(
            units,
            base_convention,
            trans,
            inv_trans,
            prefactor=prefactor,
            is_comoving=is_comoving,
        )

    @classmethod
    def pinned(
        cls,
        unit: UnitValue,
        convention: UnitConvention,
        cosmology: FlrwCosmology,
        is_comoving: bool,
    ):
        """
        Unit applicator for a column whose values are produced in ``convention``.
        Values convert normally towards physical, but are left unchanged in any
        convention that is less physical than ``convention``.
        """
        if unit is None:
            return UnitApplicator({}, convention, {}, {})
        if isinstance(unit, u.Quantity):
            unit = unit.unit
        if convention not in _PHYSICALITY_ORDER:
            # Unitless is treated as physical: the unit never changes.
            convention = UnitConvention.PHYSICAL
        position = _PHYSICALITY_ORDER.index(convention)
        if convention == UnitConvention.PHYSICAL:
            is_comoving = False
        trans, inv_trans, converted_units = get_unit_transitions(
            unit, convention, cosmology, is_comoving
        )
        more_physical = _PHYSICALITY_ORDER[position + 1 :]
        units = {c: unit for c in _PHYSICALITY_ORDER[: position + 1]} | {
            c: converted_units[c] for c in more_physical
        }
        return UnitApplicator(
            units,
            convention,
            {c: f for c, f in trans.items() if c in more_physical},
            {c: f for c, f in inv_trans.items() if c in more_physical},
            is_comoving=is_comoving,
        )

    @property
    def is_comoving(self) -> bool:
        return self.__is_comoving

    @property
    def base_unit(self):
        return self.unit_in_convention(self.__base_convention)

    def unit_in_convention(self, convention: UnitConvention):
        return self.__units.get(convention)

    def apply(
        self,
        value: np.ndarray | float,
        convention: UnitConvention,
        convert_to: u.UnitBase | None = None,
        unit_kwargs: dict[str, Any] | None = None,
    ) -> np.ndarray | float | u.Quantity:
        if unit_kwargs is None:
            unit_kwargs = {}
        if not self.__units or convention == UnitConvention.UNITLESS:
            return value
        if hasattr(value, "unit"):
            raise ValueError(
                "Units can only be applied to unitless scalars and numpy arrays"
            )
        new_value: u.Quantity = value * self.__units[self.__base_convention]
        if convention != self.__base_convention:
            new_value = self.__convert(new_value, convention, unit_kwargs)

        if convert_to is not None:
            new_value = new_value.to(convert_to)

        if self.__prefactor is not None:
            new_value *= self.__prefactor
        return new_value

    def can_convert(self, to_: u.UnitBase, convention: UnitConvention):
        unit_to_convert = self.__units.get(convention)
        if unit_to_convert is None:
            return False
        return to_.is_equivalent(unit_to_convert)

    def convert_to_base(
        self,
        value: np.ndarray | float,
        convention: UnitConvention,
        unit_kwargs: dict[str, Any] | None = None,
    ):
        if unit_kwargs is None:
            unit_kwargs = {}
        if not self.__units:
            return value

        if not isinstance(value, u.Quantity):
            value = value * self.__units[convention]

        converter = self.__inv_converters.get(convention)
        if converter is not None:
            return converter(value, **unit_kwargs)
        return value

    def convert_from_base(
        self,
        value: np.ndarray | u.Quantity,
        convention: UnitConvention,
        unit_kwargs: dict[str, Any] | None = None,
    ) -> np.ndarray | u.Quantity:
        """Convert a value in this applicator's base convention to ``convention``."""
        if not isinstance(value, u.Quantity):
            return value
        if convention == UnitConvention.UNITLESS:
            return value.value
        if convention == self.__base_convention:
            return value
        return self.__convert(value, convention, unit_kwargs or {})

    def __convert(
        self, value: u.Quantity, to_: UnitConvention, unit_kwargs: dict[str, Any]
    ) -> u.Quantity:
        converter = self.__converters.get(to_)
        if converter is not None:
            return converter(value, **unit_kwargs)
        return value


def get_unit_applicators_dict(
    units: Mapping[str, UnitValue],
    base_convention: UnitConvention | str,
    cosmology: FlrwCosmology,
    is_comoving: Mapping[str, bool | None] | None = None,
):
    # FileParameters sets use_enum_values=True, so header.file.unit_convention is
    # a plain str at runtime despite its annotation. UnitConvention is a bare Enum
    # with no str mixin, so the value patterns in get_unit_transitions never match
    # a raw string and it raises.
    base_convention = UnitConvention(base_convention)
    applicators = {}
    for name, base_unit in units.items():
        applicators[name] = UnitApplicator.from_unit(
            base_unit,
            base_convention,
            cosmology,
            None if is_comoving is None else is_comoving.get(name),
        )
    return applicators


@cache
def parse_unit_string(unit_string: str | None) -> UnitValue:
    """
    Parse a unit string captured from an HDF5 column's "unit" attribute.

    `None` (the attribute was absent) and the literal strings "None" and ""
    Memoized, because astropy can be slow.
    """
    if unit_string is None or unit_string == "None" or unit_string == "":
        return None
    if (unit := KNOWN_UNITS.get(unit_string)) is not None:
        return unit
    try:
        return u.Unit(unit_string)
    except ValueError:
        return None


def get_raw_units(column: h5py.Dataset) -> UnitValue:
    return parse_unit_string(column.attrs.get("unit"))
