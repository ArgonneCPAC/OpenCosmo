from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING

import astropy.units as u

from opencosmo.column.column import EvaluatedColumn, RawColumn
from opencosmo.io.schema import (
    FileEntry,
    add_metadata,
    combine_with_cached_schema,
    make_schema,
)
from opencosmo.io.writer import ColumnCombineStrategy, ColumnWriter, NumpySource
from opencosmo.units.spec import COMOVING_FLAG_ATTR

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from opencosmo.column.column import ConstructedColumn
    from opencosmo.handler.protocols import DataCache, DataHandler
    from opencosmo.header import OpenCosmoHeader
    from opencosmo.index import DataIndex
    from opencosmo.instrument.messages import LogEntry
    from opencosmo.io.schema import Schema
    from opencosmo.spatial.protocols import Region, SpatialIndex


def get_derived_column_names(
    producers: list[ConstructedColumn | RawColumn], columns: set[str]
) -> set[str]:
    all_derived: set[str] = reduce(
        lambda acc, col: acc.union(
            col.produces if not isinstance(col, RawColumn) else set()
        ),
        producers,
        set(),
    )
    return all_derived.intersection(columns)


def build_derived_writers(
    producers: Sequence[ConstructedColumn | RawColumn],
    derived_data: dict,
    data_schema: Schema,
    cached_data_schema: Schema,
) -> None:
    """Add ColumnWriter entries to data_schema for each non-raw, non-cached producer."""
    for producer in producers:
        # Cached values of a pinned column may be in a convention other than the
        # one being written, so they are always rewritten from derived_data.
        is_pinned = (
            isinstance(producer, EvaluatedColumn) and producer.convention is not None
        )
        if (
            isinstance(producer, RawColumn)
            or (
                not is_pinned
                and producer.produces.issubset(cached_data_schema.columns.keys())
            )
            or not producer.produces.issubset(derived_data.keys())
        ):
            continue
        coldata = {name: derived_data[name] for name in producer.produces}
        units = {
            name: str(cd.unit) if isinstance(cd, u.Quantity) else ""
            for name, cd in coldata.items()
        }
        coldata = {
            name: cd.value if isinstance(cd, u.Quantity) else cd
            for name, cd in coldata.items()
        }
        for name, cd in coldata.items():
            attrs = {"unit": units[name], "description": producer.description or "None"}
            source = NumpySource(cd)
            writer = ColumnWriter([source], ColumnCombineStrategy.CONCAT, attrs=attrs)
            data_schema.columns[name] = writer


def __write_comoving_flags(data_schema: Schema, comoving_flags: dict[str, bool]):
    """
    Mark non-comoving columns. Comoving is the default, so the attribute is only
    written for comoving columns when a stale copied attribute must be overridden.
    """
    for name in sorted(set(comoving_flags).intersection(data_schema.columns)):
        writer = data_schema.columns[name]
        is_comoving = comoving_flags[name]
        if not is_comoving or COMOVING_FLAG_ATTR in writer.attrs:
            writer.update_attrs({COMOVING_FLAG_ATTR: is_comoving})


def make_dataset_schema(
    producers: Sequence[ConstructedColumn | RawColumn],
    raw_data_handler: DataHandler,
    cache: DataCache,
    columns_to_uuid: dict[str, UUID],
    header: OpenCosmoHeader,
    spatial_index: SpatialIndex | None,
    region: Region | None,
    raw_index: DataIndex,
    log: Sequence[LogEntry] | None,
    derived_data: dict,
    dataset_uuid: UUID,
    comoving_flags: dict[str, bool],
    name: str | None = None,
) -> Schema:
    columns = set(columns_to_uuid.keys())
    # header = header.with_region(region)
    raw_columns = columns.intersection(raw_data_handler.columns)
    data_schema = raw_data_handler.make_schema(raw_columns)

    cached_data_schema = cache.make_schema(columns_to_uuid)

    build_derived_writers(producers, derived_data, data_schema, cached_data_schema)

    data_schema = combine_with_cached_schema(
        data_schema,
        cached_data_schema,
    )
    __write_comoving_flags(data_schema, comoving_flags)

    new_data_attributes = data_schema.attributes | {
        "uuid": str(dataset_uuid),
        "main_uuid": str(dataset_uuid),
    }
    new_attributes = data_schema.attributes
    new_attributes |= new_data_attributes
    data_schema = data_schema._replace(attributes=new_attributes)

    children = {"data": data_schema}
    if name is None:
        name = ""

    if spatial_index is not None:
        from opencosmo.spatial.index import apply_index, make_tree_schema

        indexed_spatial_index = apply_index(spatial_index, raw_index)
        tree_schema = make_tree_schema(indexed_spatial_index)
        children["index"] = tree_schema
        if region is not None:
            header = header.with_region(region)

    header = header.append_log(log)
    header_schema = header.dump()
    children["header"] = header_schema

    schema = make_schema(name, FileEntry.DATASET, children=children, attributes={})
    if (load_conditions := raw_data_handler.load_conditions) is not None:
        schema = add_metadata("load/if", schema, load_conditions)
    return schema
