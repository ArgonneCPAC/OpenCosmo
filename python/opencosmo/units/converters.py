from __future__ import annotations

from functools import cache, partial
from typing import TYPE_CHECKING

import astropy.units as u
import numpy as np
from astropy.cosmology import units as cu

from opencosmo.units import UnitConvention
from opencosmo.units.known import get_redshift_column, get_scale_factor_column

if TYPE_CHECKING:
    from collections.abc import Callable
    from fractions import Fraction

    from opencosmo.dataset.state import DatasetState
    from opencosmo.dtypes.cosmology import FlrwCosmology
    from opencosmo.units.types import AnyUnit

type Converter = Callable[..., u.Quantity]
type Transitions = dict[UnitConvention, Converter]


def get_unit_transitions(
    unit: AnyUnit,
    base_convention: UnitConvention,
    cosmology: FlrwCosmology,
    is_comoving: bool,
):
    match base_convention:
        case UnitConvention.PHYSICAL | UnitConvention.UNITLESS:
            return {}, {}, {}
        case UnitConvention.SCALEFREE:
            return get_scalefree_transitions(unit, cosmology, is_comoving)
        case UnitConvention.COMOVING:
            return get_comoving_transitions(unit, cosmology, is_comoving)
        case _:
            raise ValueError(f"Invalid unit convention {base_convention}")


def get_comoving_transitions(
    unit: AnyUnit, cosmology: FlrwCosmology, is_comoving: bool
):
    error = partial(
        raise_convert_error, from_=UnitConvention.COMOVING, to_=UnitConvention.SCALEFREE
    )

    transitions: Transitions = {UnitConvention.SCALEFREE: error}
    inv_transitions: Transitions = {UnitConvention.SCALEFREE: error}
    distance_power = get_unit_distance_power(unit)
    if distance_power is not None and is_comoving:
        transitions[UnitConvention.PHYSICAL] = partial(
            comoving_to_physical, power=distance_power
        )
        inv_transitions[UnitConvention.PHYSICAL] = partial(
            physical_to_comoving, power=distance_power
        )
    units = {UnitConvention.COMOVING: unit, UnitConvention.PHYSICAL: unit}
    return transitions, inv_transitions, units


def get_scalefree_transitions(
    unit: AnyUnit, cosmology: FlrwCosmology, is_comoving: bool
):
    hless_unit = get_unit_without_h(unit)
    transitions: Transitions = {}
    inv_transitions: Transitions = {}

    if hless_unit != unit:
        rem_h = partial(remove_littleh, cosmology=cosmology)
        add_h = partial(add_littleh, cosmology=cosmology, new_unit=unit)
        transitions[UnitConvention.COMOVING] = rem_h
        inv_transitions[UnitConvention.COMOVING] = add_h

    distance_power = get_unit_distance_power(unit)
    if distance_power is not None and is_comoving:
        transitions[UnitConvention.PHYSICAL] = partial(
            scalefree_to_physical, power=distance_power, cosmology=cosmology
        )
        inv_transitions[UnitConvention.PHYSICAL] = partial(
            physical_to_scalefree,
            power=distance_power,
            base_unit=unit,
            cosmology=cosmology,
        )
    elif transitions.get(UnitConvention.COMOVING) is not None:
        transitions[UnitConvention.PHYSICAL] = transitions[UnitConvention.COMOVING]
        inv_transitions[UnitConvention.PHYSICAL] = inv_transitions[
            UnitConvention.COMOVING
        ]

    units = {
        UnitConvention.SCALEFREE: unit,
        UnitConvention.COMOVING: hless_unit,
        UnitConvention.PHYSICAL: hless_unit,
    }

    return transitions, inv_transitions, units


@cache
def get_unit_without_h(unit: AnyUnit) -> AnyUnit:
    u_base = unit.physical_unit if isinstance(unit, u.LogUnit) else unit
    if not isinstance(u_base, u.UnitBase):
        return unit

    try:
        index = u_base.bases.index(cu.littleh)
    except ValueError:
        return unit
    power = u_base.powers[index]
    hless = u_base / cu.littleh**power
    if isinstance(unit, u.LogUnit):
        # Re-wrap so log-valued data is not exponentiated by Quantity.to
        return type(unit)(hless, unit.function_unit)
    return hless


@cache
def get_unit_distance_power(unit: AnyUnit) -> float | Fraction | None:
    """
    Total power of the explicit length units in ``unit``, or None if there are none.

    Only bases that are pure lengths (km, Mpc, cm, ...) count. Compound units are
    not decomposed, so the m^2 inside an energy such as keV or erg is ignored.
    Logarithmic units (e.g. dex(Mpc)) use the distance power of their physical unit.
    """
    u_base = unit.physical_unit if isinstance(unit, u.LogUnit) else unit
    if not isinstance(u_base, u.UnitBase):
        return None
    power = sum(
        (
            base_power * __length_power(base)
            for base, base_power in zip(u_base.bases, u_base.powers)
        ),
        start=0,
    )
    return power if power != 0 else None


def __length_power(base: u.UnitBase) -> float | Fraction:
    decomposed = base.decompose()
    if decomposed.bases == [u.m]:
        return decomposed.powers[0]
    return 0


def add_littleh(
    value: u.Quantity, cosmology: FlrwCosmology, new_unit: AnyUnit, **kwargs
):
    return value.to(
        new_unit,
        cu.with_H0(cosmology.H0),
    )


def physical_to_comoving(
    value: u.Quantity,
    scale_factor: float | np.ndarray,
    power: float | Fraction,
    **kwargs,
) -> u.Quantity:
    return __scale(value, scale_factor ** (-power))


def remove_littleh(value: u.Quantity, cosmology: FlrwCosmology, **kwargs) -> u.Quantity:
    """
    Remove little h from the units of the input table. For comoving
    coordinates, this is the second step after parsing the units themselves.
    """
    new_unit = get_unit_without_h(value.unit)
    if new_unit == value.unit:
        return value
    if isinstance(value.unit, u.UnitBase) and isinstance(new_unit, u.UnitBase):
        # Preserve Astropy's division rounding, but omit its final multiply by 1.
        # Attach the unit only to the newly allocated division result.
        equivalency_unit = cu.with_H0(cosmology.H0)[0][0]
        ratio = new_unit.decompose() / value.unit.decompose()
        scale = ratio.decompose([equivalency_unit]).scale
        return (value.value / scale) << new_unit
    return value.to(
        new_unit,
        cu.with_H0(cosmology.H0),
    )


def comoving_to_physical(
    value: u.Quantity,
    scale_factor: float | np.ndarray,
    power: float | Fraction,
    **kwargs,
) -> u.Quantity:
    """
    Convert a comoving quantity to physical by multiplying by the scale factor
    raised to the power of the comoving lengths in its unit.
    """
    return __scale(value, scale_factor**power)


def __scale(value: u.Quantity, factor: float | np.ndarray) -> u.Quantity:
    # Scaling the physical value of a log quantity is an addition in log space
    if isinstance(value.unit, u.LogUnit):
        log_factor = u.Dex(np.log10(u.Quantity(factor, u.one).value))
        return value + log_factor  # ty: ignore[invalid-explicit-return]  # astropy has no stubs; Quantity + Quantity is a Quantity
    return value * factor


def get_scale_factor(dataset: DatasetState, cosmology, redshift):
    from opencosmo.dataset import operations as dsops

    baseline = dsops.with_units(dataset, dataset.unit_handler.base_convention.value, {})
    if (a_column := get_scale_factor_column(baseline.columns)) is not None:
        return dsops.get_data(
            dsops.select(baseline, a_column), "numpy", wrap_single=True
        )[a_column]

    if (z_column := get_redshift_column(baseline.columns)) is not None:
        z = dsops.get_data(dsops.select(baseline, z_column), "numpy", wrap_single=True)[
            z_column
        ]
        return 1 / (1 + z)

    return cosmology.scale_factor(redshift)


def scalefree_to_physical(
    value: u.Quantity,
    scale_factor: float | np.ndarray,
    power: float | Fraction,
    cosmology: FlrwCosmology,
    **kwargs,
) -> u.Quantity:
    new_value = remove_littleh(value, cosmology)
    return comoving_to_physical(new_value, scale_factor, power)


def physical_to_scalefree(
    value: u.Quantity,
    scale_factor: float | np.ndarray,
    power: float | Fraction,
    base_unit: AnyUnit,
    cosmology: FlrwCosmology,
    **kwargs,
) -> u.Quantity:
    new_value = physical_to_comoving(value, scale_factor, power)
    return add_littleh(new_value, cosmology, base_unit)


def raise_convert_error(*args, from_: UnitConvention, to_: UnitConvention, **kwargs):
    raise ValueError(
        f"Units in convention {from_!s} cannot be converted to units in convention {to_!s}"
    )
