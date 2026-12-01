from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING, Any

from opencosmo._lib import graph as graphlib
from opencosmo.column.column import RawColumn

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from opencosmo._lib.graph import DependencyGraph
    from opencosmo.column.column import ConstructedColumn
    from opencosmo.units.types import UnitValue

# Bounded LRU so long sessions that keep deriving new columns do not grow without limit.
__GRAPH_CACHE_SIZE = 256
__GRAPH_CACHE: OrderedDict[frozenset[UUID], DependencyGraph] = OrderedDict()


def get_all_required_pairs(
    producers: Mapping[UUID, ConstructedColumn | RawColumn],
    columns_to_uuid: dict[str, UUID],
) -> set[tuple[UUID, str]]:
    """
    Return the full set of (producer_uuid, column_name) pairs needed to
    produce the requested columns, including all transitive dependencies.
    """
    required = get_dependency_graph(producers).order(set(columns_to_uuid.values()))
    pairs = {(uuid, name) for name, uuid in columns_to_uuid.items()}
    for uuid in required:
        pairs.update((uuid, name) for name in producers[uuid].produces)
    return pairs


def get_dependency_graph(
    producers: Mapping[UUID, ConstructedColumn | RawColumn],
) -> DependencyGraph:
    """
    Return the dependency graph for a set of producers, reusing a cached graph
    when one exists for the same producer UUIDs.

    A producer's UUID is derived from the UUIDs it depends on, so the set of
    producer UUIDs fully determines the graph's edges and is a safe cache key.
    """
    key = frozenset(producers)
    if (graph := __GRAPH_CACHE.get(key)) is not None:
        __GRAPH_CACHE.move_to_end(key)
        return graph
    graph = graphlib.make_dependency_graph(
        {uuid: producer.requires for uuid, producer in producers.items()}
    )
    __GRAPH_CACHE[key] = graph
    if len(__GRAPH_CACHE) > __GRAPH_CACHE_SIZE:
        __GRAPH_CACHE.popitem(last=False)
    return graph


def evaluate_producers(
    producers: Mapping[UUID, ConstructedColumn | RawColumn],
    inputs: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate a set of producers in topological order against a flat
    name-keyed input mapping, returning the produced columns by name.

    Each producer reads its dependencies by name from ``inputs`` (extended
    with what earlier producers in the graph have already produced). The
    flat-mapping form is intentional: callers that don't carry a full
    UUID-keyed cache (lightcone scope, ad-hoc evaluation against a
    materialized table) can just hand over the columns they have.

    Used by Lightcone.get_data to materialize scope-owned derived columns
    against the vstacked per-child data.
    """
    outputs: dict[str, Any] = {}
    for uuid in get_dependency_graph(producers).order():
        producer = producers[uuid]
        if isinstance(producer, RawColumn):
            continue
        # Scope producers evaluate over the stacked table, so there is no source index.
        result = producer.evaluate(inputs | outputs, None)
        if not isinstance(result, dict):
            result = {next(iter(producer.produces)): result}
        outputs.update(result)
    return outputs


def get_derived_comoving(
    producers: Mapping[UUID, ConstructedColumn | RawColumn],
    is_comoving: Mapping[str, bool],
    units: Mapping[str, UnitValue],
) -> dict[str, bool]:
    """
    Infer whether each unitful derived column is comoving. A derived column is
    non-comoving only when every unitful input is non-comoving. Mixed or unknown
    inputs fall back to comoving, since Astropy cannot tell the two apart.

    ``is_comoving`` holds the flags of existing unitful columns, and ``units`` the
    units of the derived columns.
    """
    known = dict(is_comoving)
    new_flags: dict[str, bool] = {}
    for uuid in get_dependency_graph(producers).order():
        producer = producers[uuid]
        if isinstance(producer, RawColumn):
            continue
        input_flags = [known[n] for n in sorted(producer.requires_names) if n in known]
        flag = not input_flags or any(input_flags)
        for name in producer.produces:
            if units.get(name) is not None:
                known[name] = flag
                new_flags[name] = flag
    return new_flags


def get_derived_units(
    producers: Mapping[UUID, ConstructedColumn | RawColumn],
    units: Mapping[str, UnitValue],
) -> dict[str, UnitValue]:
    known_units = dict(units)
    new_units: dict[str, UnitValue] = {}
    for uuid in get_dependency_graph(producers).order():
        producer = producers[uuid]
        if isinstance(producer, RawColumn):
            continue
        new_units |= producer.get_units(known_units | new_units)
    return new_units
