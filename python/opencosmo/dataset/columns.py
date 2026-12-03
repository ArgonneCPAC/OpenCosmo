from __future__ import annotations

from copy import copy
from typing import TYPE_CHECKING, Any

import astropy.units as u
import numpy as np

from opencosmo.column.column import (
    Column,
    DerivedScalarValue,
    EvaluatedColumn,
    RawColumn,
)
from opencosmo.dataset.graph import get_derived_comoving, get_derived_units
from opencosmo.uuid import get_raw_column_uuid

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from opencosmo.column.column import ConstructedColumn
    from opencosmo.handler.protocols import DataCache
    from opencosmo.units.handler import UnitHandler
    from opencosmo.units.types import AnyUnit

    ColumnMap = dict[str, UUID]


def resort(columns: dict[str, np.ndarray], sorted_index: np.ndarray | None):
    if sorted_index is None or not columns:
        return columns
    reverse_sort = np.argsort(sorted_index)
    return {name: data[reverse_sort] for name, data in columns.items()}


def validate_in_memory_columns(
    columns: dict[str, np.ndarray], unit_handler: UnitHandler, ds_length: int
) -> UnitHandler:
    new_units: dict[str, AnyUnit | None] = {}
    for colname, column in columns.items():
        if len(column) != ds_length:
            raise ValueError(f"Column {colname} is not the same length as the dataset!")
        if isinstance(column, u.Quantity):
            new_units[colname] = column.unit
        else:
            new_units[colname] = None

    return unit_handler.with_static_columns(**new_units)


def __categorize_columns(
    new_columns: Mapping[str, Any],
    name_to_uuid: dict[str, UUID],
    all_known_uuids: set[UUID],
    descriptions: dict[str, str],
    ds_length: int,
) -> tuple[dict[UUID, ConstructedColumn | RawColumn], dict, dict, list[str], dict]:
    """
    Classify incoming columns by type and build the UUID-keyed producers, in-memory column
    dicts, and static unit map needed by add_columns.

    Returns:
        new_derived_columns, new_in_memory_columns, new_in_memory_descriptions,
        new_column_names, new_static_units
    """
    new_derived_columns: dict[UUID, ConstructedColumn | RawColumn] = {}
    new_in_memory_columns: dict = {}
    new_in_memory_descriptions: dict = {}
    new_column_names: list[str] = []
    new_static_units: dict = {}

    for colname, column in new_columns.items():
        producer: ConstructedColumn | RawColumn
        match column:
            case Column() | DerivedScalarValue():
                producer = column.bind(
                    name_to_uuid,
                    all_known_uuids,
                    output_name=colname,
                    description=descriptions.get(colname, "None"),
                )
            case EvaluatedColumn():
                producer = column.bind(
                    name_to_uuid,
                    all_known_uuids,
                    description=descriptions.get(colname, "None"),
                )
            case np.ndarray():
                if len(column) != ds_length:
                    raise ValueError(
                        f"New column {colname} does not have the same length as this dataset!"
                    )
                uuid = get_raw_column_uuid(colname, all_known_uuids)
                new_in_memory_descriptions[colname] = descriptions.get(colname, "None")
                new_in_memory_columns[colname] = column
                new_static_units[colname] = (
                    column.unit if isinstance(column, u.Quantity) else None
                )
                producer = RawColumn(colname, None, uuid)
            case _:
                raise ValueError(f"Got an invalid new column of type {type(column)}")

        if producer.uuid is None:
            raise RuntimeError(f"Column {colname} was not assigned a UUID.")
        new_derived_columns[producer.uuid] = producer
        new_column_names.extend(producer.produces)
        for name_ in producer.produces:
            name_to_uuid[name_] = producer.uuid
        all_known_uuids.add(producer.uuid)

    return (
        new_derived_columns,
        new_in_memory_columns,
        new_in_memory_descriptions,
        new_column_names,
        new_static_units,
    )


def add_columns(
    producers: dict[UUID, ConstructedColumn | RawColumn],
    unit_handler: UnitHandler,
    cache: DataCache,
    name_to_uuid: ColumnMap,
    sorted_index: np.ndarray | None,
    descriptions: dict[str, str],
    new_columns: Mapping[str, Any],
    ds_length: int,
    allow_overwrite: bool,
) -> tuple[dict[UUID, ConstructedColumn | RawColumn], ColumnMap, UnitHandler]:
    name_to_uuid = copy(name_to_uuid)
    if (
        inter := set(name_to_uuid.keys()).intersection(new_columns.keys())
    ) and not allow_overwrite:
        raise ValueError(f"Some columns are already in the dataset: {inter}")

    all_known_uuids = set(producers) | cache.claimed_uuids

    (
        new_derived_columns,
        new_in_memory_columns,
        new_in_memory_descriptions,
        _new_column_names,
        new_static_units,
    ) = __categorize_columns(
        new_columns, name_to_uuid, all_known_uuids, descriptions, ds_length
    )

    cache.claim_uuids(new_derived_columns)
    new_unit_handler = unit_handler.with_static_columns(**new_static_units)
    new_producers = producers | new_derived_columns

    new_units = get_derived_units(new_producers, new_unit_handler.current_units)
    pinned_names = {
        name
        for name, uuid in name_to_uuid.items()
        if isinstance(producer := new_producers.get(uuid), EvaluatedColumn)
        and producer.convention is not None
    }
    inferred_units = {
        name: unit for name, unit in new_units.items() if name not in pinned_names
    }
    if inferred_units:
        new_comoving = get_derived_comoving(
            new_producers, new_unit_handler.comoving_flags, inferred_units
        )
        new_unit_handler = new_unit_handler.with_new_columns(
            inferred_units, new_comoving
        )
    for producer in new_derived_columns.values():
        if isinstance(producer, EvaluatedColumn) and producer.convention is not None:
            new_unit_handler = new_unit_handler.with_pinned_columns(
                producer.get_units({}), producer.convention, producer.is_comoving
            )

    if new_in_memory_columns:
        new_unit_handler = validate_in_memory_columns(
            new_in_memory_columns, new_unit_handler, ds_length
        )
        new_in_memory_columns = resort(new_in_memory_columns, sorted_index)
        # Build UUID-keyed data: each in-memory column is owned by its RawColumn producer.
        uuid_keyed = {
            producer.uuid: {producer.name: new_in_memory_columns[producer.name]}
            for producer in new_derived_columns.values()
            if isinstance(producer, RawColumn)
            and producer.name in new_in_memory_columns
        }
        cache.add_data(uuid_keyed, descriptions=new_in_memory_descriptions)

    updated_columns = dict(name_to_uuid)
    for uuid, producer in new_derived_columns.items():
        for name in producer.produces:
            updated_columns[name] = uuid
    return new_producers, updated_columns, new_unit_handler
