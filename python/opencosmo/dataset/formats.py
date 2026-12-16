from __future__ import annotations

from functools import reduce
from importlib import import_module
from operator import add, mul
from typing import TYPE_CHECKING, Any, cast

import astropy.units as u
import numpy as np
from astropy.table import Column, QTable

from opencosmo.dataset import operations as dsops

if TYPE_CHECKING:
    from collections.abc import Iterable

    from opencosmo.dataset.state import DatasetState


def verify_format(output_format: str):
    match output_format:
        case "astropy":
            return
        case "numpy":  # these two are core dependencies
            return
        case "pandas":
            import_name = "pandas"
        case "arrow":
            import_name = "pyarrow"
        case "polars":
            import_name = "polars"
        case "jax":
            import_name = "jax"
        case _:
            raise ValueError(f"Unknown data output format {output_format}")

    __verify_import(import_name, output_format)


def __verify_import(import_name: str, format_name: str):
    try:
        import_module(import_name)
    except ImportError as e:
        raise ImportError(
            f"Data was requested in {format_name} format but could not import {import_name} package. Got '{e}'"
        )


def convert_data(
    data: dict[str, np.ndarray], output_format: str, wrap_single: bool = False
):
    """
    If `wrap_single` is True, the result is always the format's natural
    multi-column container (QTable, DataFrame, dict[name, array], etc.) even
    when there is only one column, instead of collapsing to a bare array /
    Series. Used by callers (e.g. evaluate) that want a uniform
    `container[colname]` access pattern regardless of column count.
    """
    match output_format:
        case "astropy":
            return __convert_to_astropy(data, wrap_single)
        case "numpy":
            return convert_to_numpy(data, wrap_single)
        case "pandas":
            return __convert_to_pandas(data, wrap_single)
        case "polars":
            return __convert_to_polars(data, wrap_single)
        case "arrow":
            return __convert_to_arrow(data, wrap_single)
        case "jax":
            return __convert_to_jax(data, wrap_single)
        case _:
            raise ValueError(f"Unknown data output format {output_format}")


def fetch_as_dict(
    state: DatasetState,
    requires_names: Iterable[str],
    output_format: str,
    unpack: bool = True,
) -> dict[str, Any]:
    """
    Fetch the requested columns and return them as a {name: container} dict in
    the user's requested format. Routes through astropy so that Quantities (with
    units) survive into the conversion step; other formats then receive plain
    values via to_format_dict.
    """
    requires_names = list(requires_names)
    state = dsops.select(state, requires_names)
    raw = dsops.get_data(state, format="astropy", unpack=unpack)
    if isinstance(raw, QTable):
        raw = {name: raw[name] for name in raw.colnames}
    elif not isinstance(raw, dict):
        raw = {requires_names[0]: raw}
    if output_format == "astropy":
        return raw
    return to_format_dict(raw, output_format)


def to_format_dict(data: dict[str, np.ndarray], output_format: str) -> dict:
    """
    Convert each column of a numpy/astropy dict to the requested format,
    preserving the dict shape. Unlike convert_data, this never wraps the
    result in a higher-level container (DataFrame, QTable, ...). Used to
    feed user-supplied evaluate functions when the upstream data is
    numpy-shaped (e.g. when reading from the column cache).
    """
    if output_format == "astropy":
        return data

    def strip(value):
        return value.value if isinstance(value, (u.Quantity, Column)) else value

    match output_format:
        case "numpy":
            return {k: strip(v) for k, v in data.items()}
        case "jax":
            import jax.numpy as jnp

            return {k: jnp.asarray(strip(v)) for k, v in data.items()}
        case "pandas":
            import pandas as pd

            return {k: pd.Series(strip(v)) for k, v in data.items()}
        case "polars":
            import polars as pl

            return {k: pl.Series(values=strip(v)) for k, v in data.items()}
        case "arrow":
            import pyarrow as pa

            return {k: pa.array(strip(v)) for k, v in data.items()}
        case _:
            raise ValueError(f"Unknown data output format {output_format}")


def to_numpy_dict(data: dict) -> dict[str, np.ndarray]:
    """
    Convert each value in a dict-of-format-arrays back to a numpy array
    suitable for the column cache. Astropy Quantities are preserved so
    that downstream unit handling continues to work; other formats are
    converted to plain numpy with no unit information.
    """
    result: dict[str, np.ndarray] = {}
    for name, value in data.items():
        if isinstance(value, (u.Quantity, np.ndarray)):
            result[name] = value
        else:
            result[name] = np.asarray(value)
    return result


def stack_rows(values: list, output_format: str):
    """
    Stack a list of per-row values into a 1-D container in the target format.
    Used by row-wise evaluation strategies to assemble output without
    preallocation, which would break for formats with immutable arrays
    (e.g. jax).
    """
    match output_format:
        case "astropy":
            if values and isinstance(values[0], u.Quantity):
                return u.Quantity(values)
            return np.array(values)
        case "numpy":
            return np.array(values)
        case "jax":
            import jax.numpy as jnp

            return jnp.array(values)
        case "pandas":
            import pandas as pd

            return pd.Series(values)
        case "polars":
            import polars as pl

            return pl.Series(values=values)
        case "arrow":
            import pyarrow as pa

            return pa.array(values)
        case _:
            raise ValueError(f"Unknown data output format {output_format}")


def concat_chunks(chunks: list, output_format: str):
    """
    Concatenate a list of per-chunk arrays into a single container in the
    target format.
    """
    match output_format:
        case "astropy" | "numpy":
            return np.concatenate(chunks)
        case "jax":
            import jax.numpy as jnp

            return jnp.concatenate(chunks)
        case "pandas":
            import pandas as pd

            return pd.concat(chunks, ignore_index=True)
        case "polars":
            import polars as pl

            return pl.concat(chunks)
        case "arrow":
            import pyarrow as pa

            return pa.concat_arrays(chunks)
        case _:
            raise ValueError(f"Unknown data output format {output_format}")


def sum_chunks(chunks: list, output_format: str):
    """Sum a list of per-chunk arrays element-wise."""
    if output_format == "arrow":
        import pyarrow.compute as pc

        return reduce(lambda a, b: pc.add(a, b), chunks)
    return reduce(add, chunks)


def product_chunks(chunks: list, output_format: str):
    """Multiply a list of per-chunk arrays element-wise."""
    if output_format == "arrow":
        import pyarrow.compute as pc

        return reduce(lambda a, b: pc.multiply(a, b), chunks)
    return reduce(mul, chunks)


def average_chunks(chunks: list, weights: list[int], output_format: str):
    """Compute an element-wise average weighted by chunk row counts."""
    weighted = [
        (chunk, weight) for chunk, weight in zip(chunks, weights, strict=True) if weight
    ]
    if output_format == "arrow":
        import pyarrow as pa
        import pyarrow.compute as pc

        if not weighted:
            return pc.multiply(chunks[0], 0)
        total = sum(weight for _, weight in weighted)
        weighted_chunks = [
            pc.multiply(chunk, float(weight)) for chunk, weight in weighted
        ]
        # pyarrow-stubs infers a scalar/array/expression union for these overloads.
        numerator = reduce(
            lambda a, b: pc.add(a, b), cast("list[pa.Array]", weighted_chunks)
        )
        return pc.divide(numerator, pa.scalar(float(total)))

    if not weighted:
        return chunks[0] * 0
    total = sum(weight for _, weight in weighted)
    return reduce(add, [chunk * weight for chunk, weight in weighted]) / total


def __convert_to_astropy(
    data: dict[str, np.ndarray], wrap_single: bool = False
) -> QTable | dict[str, np.ndarray] | np.ndarray:
    if len(data) == 1 and not wrap_single:
        return next(iter(data.values()))
    if any(
        (isinstance(d, u.Quantity) and d.isscalar) or not isinstance(d, np.ndarray)
        for d in data.values()
    ):
        return data

    return QTable(data, copy=False)


def convert_to_numpy(
    data: dict[str, np.ndarray],
    wrap_single: bool = False,
) -> dict[str, np.ndarray] | np.ndarray:
    converted_data = {
        kv[0]: kv[1].value if isinstance(kv[1], (u.Quantity, Column)) else kv[1]
        for kv in data.items()
    }
    if len(converted_data) == 1 and not wrap_single:
        return next(iter(converted_data.values()))
    return converted_data


def __convert_to_pandas(data: dict[str, np.ndarray], wrap_single: bool = False):
    import pandas as pd

    numpy_data = convert_to_numpy(data, True)
    assert isinstance(numpy_data, dict)
    numpy_data = {
        key: value if value.ndim == 1 else list(value)
        for key, value in numpy_data.items()
    }

    if len(numpy_data) == 1 and not wrap_single:
        (name, arr) = next(iter(numpy_data.items()))

        return pd.Series(arr, name=name)

    return pd.DataFrame(numpy_data, copy=True)


def __convert_to_arrow(data: dict[str, np.ndarray], wrap_single: bool = False):
    numpy_data = convert_to_numpy(data, wrap_single)
    if isinstance(numpy_data, np.ndarray):
        return __to_arrow_array(numpy_data)

    converted_data = ((kv[0], __to_arrow_array(kv[1])) for kv in numpy_data.items())
    return dict(converted_data)


def __to_arrow_array(array: np.ndarray):
    import pyarrow as pa

    # Arrow arrays are 1-D; a 2-D array (e.g. a power spectrum's (n_steps, n_k)
    # values) becomes one fixed-size list per row.
    if array.ndim == 2:
        return pa.FixedSizeListArray.from_arrays(
            pa.array(array.ravel()), array.shape[1]
        )
    return pa.array(array)


def __convert_to_polars(data: dict[str, np.ndarray], wrap_single: bool = False):
    import polars as pl

    numpy_data = convert_to_numpy(data, wrap_single)
    if isinstance(numpy_data, np.ndarray):
        return pl.Series(name=next(iter(data.keys())), values=numpy_data)

    # polars types the values as Sequence | Series, but numpy arrays are accepted
    return pl.from_dict(data)  # ty: ignore[invalid-argument-type]


def __convert_to_jax(data: dict[str, np.ndarray], wrap_single: bool = False):
    import jax.numpy as jnp

    output_data = convert_to_numpy(data, wrap_single)
    if isinstance(output_data, np.ndarray):
        return jnp.asarray(output_data)
    return {key: jnp.asarray(value) for key, value in output_data.items()}
