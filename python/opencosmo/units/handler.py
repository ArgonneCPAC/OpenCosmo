from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import astropy.units as u

from opencosmo.units import UnitConvention
from opencosmo.units.get import (
    UnitApplicator,
    get_unit_applicators_dict,
    known_unit_is_comoving,
    parse_unit_string,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    import numpy as np

    from opencosmo.dtypes.cosmology import FlrwCosmology
    from opencosmo.header import OpenCosmoHeader
    from opencosmo.units.spec import UnitSpec
    from opencosmo.units.types import AnyUnit, UnitValue


def make_unit_handler_from_units(
    columns: Mapping[str, UnitValue],
    header: OpenCosmoHeader,
    target_convention: UnitConvention | None = None,
    is_comoving: Mapping[str, bool | None] | None = None,
):
    applicators = get_unit_applicators_dict(
        columns, header.file.unit_convention, header.cosmology, is_comoving
    )
    if target_convention is None:
        target_convention = header.file.unit_convention
    if not isinstance(target_convention, UnitConvention):
        target_convention = UnitConvention(target_convention)

    return UnitHandler(
        UnitConvention(header.file.unit_convention),
        target_convention,
        header.cosmology,
        applicators,
    )


def make_unit_handler_from_unit_specs(
    unit_specs: dict[str, UnitSpec],
    header: OpenCosmoHeader,
    target_convention: UnitConvention | None = None,
):
    """
    Cached-metadata counterpart to `make_unit_handler_from_units`. Builds a
    `UnitHandler` from unit specs captured during discovery (e.g.
    `DatasetTarget.column_units`) rather than reading unit attributes
    from live h5py datasets.
    """
    units = {name: parse_unit_string(spec.unit) for name, spec in unit_specs.items()}
    is_comoving = {
        name: spec.is_comoving
        if spec.is_comoving is not None
        else known_unit_is_comoving(spec.unit)
        for name, spec in unit_specs.items()
    }
    return make_unit_handler_from_units(units, header, target_convention, is_comoving)


@dataclass(frozen=True)
class UnitContext:
    """The unit convention and explicit conversions a dataset is in."""

    convention: UnitConvention
    conversions: tuple[tuple[str, u.UnitBase], ...] = ()
    column_conversions: tuple[tuple[str, u.UnitBase], ...] = ()


class UnitHandler:
    def __init__(
        self,
        base_convention: UnitConvention,
        current_convention: UnitConvention,
        cosmology: FlrwCosmology,
        applicators: dict[str, UnitApplicator],
        conversions: dict[str, u.UnitBase] | None = None,
        column_conversions: dict[str, u.UnitBase] | None = None,
    ):
        if column_conversions is None:
            column_conversions = {}
        if conversions is None:
            conversions = {}
        if not isinstance(base_convention, UnitConvention):
            raise TypeError
        self.__base_convention = base_convention
        self.__current_convention = current_convention
        self.__cosmology = cosmology
        self.__applicators = applicators
        self.__conversions = conversions
        self.__column_conversions = column_conversions

    @property
    def current_convention(self):
        return self.__current_convention

    @property
    def base_convention(self):
        return self.__base_convention

    @property
    def context(self) -> UnitContext:
        return UnitContext(
            self.__current_convention,
            tuple(sorted(self.__conversions.items())),
            tuple(sorted(self.__column_conversions.items())),
        )

    def with_context(self, context: UnitContext):
        # Conversions in a context were verified when it was recorded. Columns that
        # no longer exist are skipped.
        return UnitHandler(
            self.__base_convention,
            context.convention,
            self.__cosmology,
            self.__applicators,
            dict(context.conversions),
            {
                name: unit
                for name, unit in context.column_conversions
                if name in self.__applicators
            },
        )

    @property
    def blanket_conversions(self) -> dict[u.UnitBase, u.UnitBase]:
        return {u.Unit(source): target for source, target in self.__conversions.items()}

    @property
    def columns_with_conversions(self):
        return {
            name
            for name, applicator in self.__applicators.items()
            if name in self.__column_conversions
            or str(applicator.unit_in_convention(self.current_convention))
            in self.__conversions
        }

    @cached_property
    def base_units(self):
        return {key: app.base_unit for key, app in self.__applicators.items()}

    @property
    def current_units(self):
        return {
            key: self.__conversions.get(
                str(app.unit_in_convention(self.__current_convention)),
                app.unit_in_convention(self.__current_convention),
            )
            for key, app in self.__applicators.items()
        } | self.__column_conversions

    @cached_property
    def comoving_flags(self) -> dict[str, bool]:
        """Whether the lengths in each unitful column's unit are comoving."""
        return {
            key: app.is_comoving
            for key, app in self.__applicators.items()
            if app.base_unit is not None
        }

    @cached_property
    def unitless_columns(self):
        return {key for key, app in self.__applicators.items() if app.base_unit is None}

    def with_static_columns(self, **columns: AnyUnit | None):
        new_applicators = {}
        for colname, unit in columns.items():
            new_applicators[colname] = UnitApplicator.static(
                unit, self.__base_convention
            )
        return UnitHandler(
            self.__base_convention,
            self.__current_convention,
            self.__cosmology,
            self.__applicators | new_applicators,
            self.__conversions,
            self.__column_conversions,
        )

    def with_new_columns(
        self, units: Mapping[str, UnitValue], is_comoving: Mapping[str, bool]
    ):
        new_applicators = {
            colname: UnitApplicator.from_unit(
                unit,
                self.__base_convention,
                self.__cosmology,
                is_comoving.get(colname, True),
            )
            for colname, unit in units.items()
        }
        return UnitHandler(
            self.__base_convention,
            self.__current_convention,
            self.__cosmology,
            self.__applicators | new_applicators,
            self.__conversions,
            self.__column_conversions,
        )

    def with_pinned_columns(
        self,
        units: Mapping[str, UnitValue],
        convention: UnitConvention,
        is_comoving: bool,
    ):
        new_applicators = {
            colname: UnitApplicator.pinned(
                unit, convention, self.__cosmology, is_comoving
            )
            for colname, unit in units.items()
        }
        return UnitHandler(
            self.__base_convention,
            self.__current_convention,
            self.__cosmology,
            self.__applicators | new_applicators,
            self.__conversions,
            self.__column_conversions,
        )

    def verify_conversions(
        self, conversions: dict[str, u.UnitBase], convention: UnitConvention
    ):
        conversion_keys = set(conversions.keys())
        unitless_columns = self.unitless_columns.intersection(conversion_keys)
        if unitless_columns:
            raise ValueError(f"Columns {unitless_columns} do not carry units!")

        for name, unit in conversions.items():
            if not self.__applicators[name].can_convert(unit, convention):
                raise ValueError(
                    f"Cannot convert values with units {self.__applicators[name].unit_in_convention(convention)} to value with units {unit}"
                )

    def with_convention(self, convention: str | UnitConvention):
        convention = UnitConvention(convention)
        return UnitHandler(
            self.__base_convention, convention, self.__cosmology, self.__applicators
        )

    def with_conversions(
        self, conversions: dict[u.UnitBase, u.UnitBase], columns: dict[str, u.UnitBase]
    ):
        if not conversions and not columns:
            return self

        self.verify_conversions(columns, self.__current_convention)
        new_column_conversions = self.__column_conversions | columns
        new_conversions = self.__conversions | {
            str(key): value for key, value in conversions.items()
        }
        return UnitHandler(
            self.__base_convention,
            self.__current_convention,
            self.__cosmology,
            self.__applicators,
            new_conversions,
            new_column_conversions,
        )

    def regularize(
        self,
        data: Mapping[str, float | np.ndarray | u.Quantity],
        unit_kwargs: dict | None = None,
    ):
        if unit_kwargs is None:
            unit_kwargs = {}
        return {
            name: self.__applicators[name].convert_to_base(
                val, self.__current_convention, unit_kwargs=unit_kwargs
            )
            if name in self.__applicators
            else val
            for name, val in data.items()
        }

    def apply_raw_units(self, data: dict[str, np.ndarray], unit_kwargs):
        if self.__current_convention == UnitConvention.UNITLESS:
            return data
        columns: dict[str, np.ndarray] = {}
        for colname, value in data.items():
            columns[colname] = value
            applicator = self.__applicators.get(colname)
            if applicator is not None and applicator.base_unit is not None:
                unitful = applicator.apply(
                    columns[colname], self.__current_convention, unit_kwargs=unit_kwargs
                )
                assert isinstance(unitful, u.Quantity)

                columns[colname] = unitful
        return columns

    def apply_unit_conversions(
        self,
        data: dict[UUID, dict[str, u.Quantity | np.ndarray]],
        unit_kwargs,
    ) -> dict[UUID, dict[str, u.Quantity | np.ndarray]]:
        # Only apply the unit CONVERSIONS. Useful for cached data.
        # Does not return data that was not updated.
        if not self.__conversions and not self.__column_conversions:
            return {}
        output: dict[UUID, dict[str, u.Quantity | np.ndarray]] = {}
        for uuid, uuid_data in data.items():
            for colname, column in uuid_data.items():
                if not isinstance(column, u.Quantity):
                    continue
                column_conversion = self.__column_conversions.get(colname)
                unit_conversion = self.__conversions.get(str(column.unit))
                if unit_conversion is not None and column_conversion is None:
                    output.setdefault(uuid, {})[colname] = column.to(unit_conversion)
                elif column_conversion is not None:
                    output.setdefault(uuid, {})[colname] = column.to(column_conversion)
        return output
