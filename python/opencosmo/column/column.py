from __future__ import annotations

import operator as op
from collections.abc import Callable, Iterable
from copy import copy
from functools import partial, partialmethod, wraps
from inspect import currentframe, signature
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    Self,
)

import astropy.units as u
import numpy as np

from opencosmo.column.evaluate import (
    EvaluateStrategy,
    evaluate_chunks,
    evaluate_vectorized,
    function_name,
)
from opencosmo.units import UnitsError
from opencosmo.uuid import get_derived_column_uuid

if TYPE_CHECKING:
    from collections.abc import Mapping
    from uuid import UUID

    from opencosmo.column.reducer import Reducer
    from opencosmo.index import DataIndex
    from opencosmo.units import UnitConvention
    from opencosmo.units.handler import UnitContext
    from opencosmo.units.types import UnitValue

Comparison = Callable[[float, float], bool]
"""
The structures in this file are used both internally and user-facing.

The Column class represents a reference to a single column in the dataset. If
`is_raw` is set to true, we are requiring that this column is actually instantiated
from data originally in the hdf5 file. This is not intended to be set by the user,
and is only used internally.

A Column represents a combination of columns that produces a single new column. 
The columns it depends on may or may not be raw columns themselves, but eventually
the dependency graph always points back to raw columns, or columns that were provided
directly by the user as numpy arrays/astropy quantities.

An evaluted column takes an arbitrary number of columns as input and returns an arbitrary
number of columns as output. These columns HAVE NOT actually been evaluated yet. 

These combinations all form a dependency graph, which can easily be evaluated for validity.

Raw columns and columns that are in-memory are allowed to be sources. All other columns
must take input. The dependency graph must be a DAG, where only those two types of columns
have no inputs.
"""


def ident(col, _):
    return col


def col(name: str) -> Column:
    """
    Create a reference to a column with a given name. These references can be combined
    to produce new columns or express queries that operate on the values in a given
    dataset. For example:

    .. code-block:: python

        import opencosmo as oc
        ds = oc.open("haloproperties.hdf5")
        query = oc.col("fof_halo_mass") > 1e14
        px = oc.col("fof_halo_mass") * oc.col("fof_halo_com_vx")
        ds = ds.with_new_columns(fof_halo_com_px = px).filter(query)

    For more advanced usage, see :doc:`cols`

    """
    return Column(name, None, ident)


def render_op(operation):
    if isinstance(operation, partial):
        operation = operation.func
    match operation:
        case op.mul:
            return "*"
        case op.truediv:
            return "/"
        case op.add:
            return "+"
        case op.sub:
            return "-"
        case op.pow:
            return "**"
        case f if f is _log10:
            return "log10"
        case f if f is _exp10:
            return "exp10"
        case f if f is _sqrt:
            return "sqrt"
        case f if f is _mean:
            return "mean"
        case f if f is _std:
            return "std"
        case f if f is _var:
            return "var"
        case f if f is _min:
            return "min"
        case f if f is _max:
            return "max"
        case f if f is _median:
            return "median"
        case f if f is _sum:
            return "sum"
        case f if f is _quantile:
            return "quantile"
        case f if f is _arcsin:
            return "arcsin"
        case f if f is _arccos:
            return "arccos"
        case f if f is _arctan2:
            return "arctan2"
        case _:
            return None


class Column:
    """
    A column represents a combination of one or more columns that already exist in
    the dataset through multiplication or division by other columns or scalars, which
    may or may not have units of their own.

    In general this is dangerous, because we cannot necessarily infer how a particular
    unit is supposed to respond to unit transformations. For the moment, we only allow
    for combinations of columns that already exist in the dataset.

    In general, columns that exist in the dataset are materialized first. Derived
    columns are then computed from these. The order of creation of the derived columns
    must be kept constant, in case you get another column which is derived from a
    derived column.
    """

    def __init__(
        self,
        lhs: ExpressionOperand,
        rhs: ExpressionOperand | None,
        operation: Callable,
        description: str | None = None,
        output_name: str | None = None,
        _dep_map: dict[str, UUID] | None = None,
        _uuid: UUID | None = None,
        no_cache: bool = False,
    ):
        self.lhs = lhs
        self.rhs = rhs

        self.name = output_name
        self.operation = operation
        self.description = description if description is not None else "None"
        self.__uuid = _uuid
        self.__dep_map: dict[str, UUID] | None = _dep_map
        self.__no_cache = no_cache

    def __repr__(self):
        frame = currentframe()
        caller = frame.f_back.f_code.co_qualname if frame and frame.f_back else None
        if self.operation is ident:
            return self.lhs
        op_ = render_op(self.operation)
        if self.rhs is None:
            output = f"{op_}({self.lhs})"
        else:
            output = f"{self.lhs} {op_} {self.rhs}"

        if caller != "Column.__repr__":
            output = f"Column [ {output} ]"
        return output

    @property
    def uuid(self) -> UUID | None:
        return self.__uuid

    @property
    def dep_map(self) -> dict[str, UUID] | None:
        return self.__dep_map

    def bind(
        self,
        name_to_uuid: dict[str, UUID],
        all_known_uuids: set[UUID],
        *,
        output_name: str | None = None,
        description: str | None = None,
    ) -> Column:
        """
        Resolve each dependency column name to the UUID of the producer that was
        producing it at the time this column was registered with a dataset.
        Returns a new bound Column; does not mutate this instance.
        ``output_name`` and ``description`` override metadata on the returned copy.
        """
        name = output_name if output_name is not None else self.name
        if name is None:
            raise RuntimeError("Cannot bind an unnamed expression.")
        required_names = self.requires_names
        if missing := required_names.difference(name_to_uuid):
            raise ValueError(f"Derived column depends on unknown columns {missing}")

        dep_map = {name: name_to_uuid[name] for name in required_names}
        uuid = get_derived_column_uuid(set(dep_map.values()), {name}, all_known_uuids)

        return Column(
            self.lhs,
            self.rhs,
            self.operation,
            self.description if description is None else description,
            name,
            _dep_map=dep_map,
            _uuid=uuid,
            no_cache=self.__no_cache,
        )

    def with_reducer(self, reducer: Reducer) -> Column:
        """
        Return a new Column with the given reducer attached to all nested DerivedScalarValue nodes.
        Does not mutate self.
        """
        new_lhs = _attach_reducer(self.lhs, reducer)
        new_rhs = _attach_reducer(self.rhs, reducer)
        return Column(
            new_lhs,
            new_rhs,
            self.operation,
            self.description,
            self.name,
            _dep_map=self.__dep_map,
            _uuid=self.__uuid,
            no_cache=self.__no_cache,
        )

    def _traverse_names(self) -> set[str]:
        """Walk the expression tree and collect all Column leaf names."""
        vals: set[str] = set()
        match self.lhs:
            case str():
                vals.add(self.lhs)
            case Column() | DerivedScalarValue():
                vals |= self.lhs._traverse_names()
        match self.rhs:
            case str():
                vals.add(self.rhs)
            case Column() | DerivedScalarValue():
                vals |= self.rhs._traverse_names()
        return vals

    @property
    def requires(self) -> set[UUID]:
        if self.__dep_map is None:
            raise RuntimeError(f"Column '{self.name}' has not been bound yet.")
        return set(self.__dep_map.values())

    @property
    def requires_names(self) -> set[str]:
        """Return all leaf column names in the expression tree."""
        return self._traverse_names()

    @property
    def produces(self) -> set[str]:
        if self.name is None:
            raise RuntimeError("Cannot get output names for an unnamed expression.")
        return {self.name}

    @property
    def no_cache(self):
        return self.__no_cache

    def check_parent_existance(self, names: set[str]):
        match self.rhs:
            case str():
                rhs_valid = self.rhs in names
            case Column() | DerivedScalarValue():
                rhs_valid = self.rhs.check_parent_existance(names)
            case _:
                rhs_valid = True

        match self.lhs:
            case str():
                lhs_valid = self.lhs in names
            case Column() | DerivedScalarValue():
                lhs_valid = self.lhs.check_parent_existance(names)
            case _:
                lhs_valid = True

        return lhs_valid and rhs_valid

    def infer_unit(self, units: Mapping[str, UnitValue]) -> UnitValue:
        """
        Infer the unit of this single expression from the units of its inputs.
        Works for unnamed expressions. See :meth:`get_units` for producer metadata.
        """
        match self.lhs:
            case str():
                lhs_unit = units[self.lhs]
            case Column() | DerivedScalarValue():
                lhs_unit = self.lhs.infer_unit(units)
            case u.Quantity():
                lhs_unit = self.lhs.unit
            case _:
                lhs_unit = None
        match self.rhs:
            case str():
                rhs_unit = units[self.rhs]
            case Column() | DerivedScalarValue():
                rhs_unit = self.rhs.infer_unit(units)
            case u.Quantity():
                rhs_unit = self.rhs.unit
            case _:
                rhs_unit = None

        if self.operation in (op.sub, op.add) and (
            not isinstance(lhs_unit, u.LogUnit) or not isinstance(rhs_unit, u.LogUnit)
        ):
            if lhs_unit != rhs_unit:
                raise UnitsError("Cannot add/subtract columns with different units!")
            return lhs_unit

        match (lhs_unit, rhs_unit):
            case (None, None):
                return None
            case (_, None):
                if self.operation == op.pow:
                    return self.operation(lhs_unit, self.rhs)
                else:
                    return self.operation(lhs_unit, 1)
            case (None, _):
                return self.operation(1, rhs_unit)
            case (_, _):
                return self.operation(lhs_unit, rhs_unit)

    def get_units(self, units: Mapping[str, UnitValue]) -> dict[str, UnitValue]:
        """
        Producer metadata: map the output name of this named expression to its
        inferred unit.
        """
        if self.name is None:
            raise RuntimeError("Cannot get output units for an unnamed expression.")
        return {self.name: self.infer_unit(units)}

    def combine_on_left(self, other: ExpressionOperand, operation: Callable):
        """
        Combine such that this column becomes the lhs of a new derived column.
        """
        if isinstance(other, u.Quantity) and not other.isscalar:
            raise ValueError(
                f"Only scalar Quantity values can be used in column arithmetic, "
                f"got shape {other.shape}"
            )
        match other:
            case (
                str() | Column() | DerivedScalarValue() | int() | float() | u.Quantity()
            ):
                return Column(self, other, operation)
            case _:
                return NotImplemented

    def combine_on_right(self, other: ExpressionOperand, operation: Callable):
        """
        Combine such that this column becomes the rhs of a new derived column.
        """
        if isinstance(other, u.Quantity) and not other.isscalar:
            raise ValueError(
                f"Only scalar Quantity values can be used in column arithmetic, "
                f"got shape {other.shape}"
            )
        match other:
            case (
                str() | Column() | DerivedScalarValue() | int() | float() | u.Quantity()
            ):
                return Column(other, self, operation)
            case _:
                return NotImplemented

    __mul__ = partialmethod(combine_on_left, operation=op.mul)
    __rmul__ = partialmethod(combine_on_right, operation=op.mul)
    __truediv__ = partialmethod(combine_on_left, operation=op.truediv)
    __rtruediv__ = partialmethod(combine_on_right, operation=op.truediv)
    __pow__ = partialmethod(combine_on_left, operation=op.pow)
    __add__ = partialmethod(combine_on_left, operation=op.add)
    __radd__ = partialmethod(combine_on_right, operation=op.add)
    __sub__ = partialmethod(combine_on_left, operation=op.sub)
    __rsub__ = partialmethod(combine_on_right, operation=op.sub)

    def log10(self, unit_container: type[u.LogUnit] = u.DexUnit):
        op = partial(_log10, unit_container=unit_container)
        return Column(self, None, op)

    def exp10(self, expected_unit_container: type[u.LogUnit] = u.DexUnit):
        op = partial(_exp10, expected_unit_container=expected_unit_container)
        return Column(self, None, op)

    def sqrt(self):
        return Column(self, None, _sqrt)

    def arcsin(self) -> Column:
        return Column(self, None, _arcsin)

    def arccos(self) -> Column:
        return Column(self, None, _arccos)

    def arctan2(self, other: ExpressionOperand) -> Column:
        return Column(self, other, _arctan2)

    def mean(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _mean)

    def std(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _std)

    def var(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _var)

    def min(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _min)

    def max(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _max)

    def median(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _median)

    def sum(self) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, _sum)

    def quantile(self, q: float) -> DerivedScalarValue:
        return DerivedScalarValue(self, None, partial(_quantile, q=q))

    def __eq__(  # ty: ignore[incompatible-method-override]
        self, other: ComparisonOperand
    ) -> ColumnMask:
        return ColumnMask(self, other, op.eq)

    def __ne__(  # ty: ignore[incompatible-method-override]
        self, other: ComparisonOperand
    ) -> ColumnMask:
        return ColumnMask(self, other, op.ne)

    def __gt__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.gt)

    def __ge__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.ge)

    def __lt__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.lt)

    def __le__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.le)

    def isin(self, other: Iterable[ScalarLiteral]) -> ColumnMask:
        return ColumnMask(self, other, np.isin)

    def evaluate(
        self, data: dict[str, np.ndarray], index: DataIndex | None = None
    ) -> np.ndarray:
        lhs: Any
        rhs: Any
        match self.lhs:
            case Column() | DerivedScalarValue():
                lhs = self.lhs.evaluate(data)
            case str():
                lhs = data[self.lhs]
            case _:
                lhs = self.lhs
        match self.rhs:
            case Column() | DerivedScalarValue():
                rhs = self.rhs.evaluate(data)
            case str():
                rhs = data[self.rhs]
            case _:
                rhs = self.rhs

        result = self.operation(lhs, rhs)
        return result


def _require_scalar_quantity(func: Callable) -> Callable:
    """Decorator that raises if any Quantity argument is non-scalar."""

    @wraps(func)
    def wrapper(self: Any, other: Any) -> Any:
        if isinstance(other, u.Quantity) and not other.isscalar:
            raise ValueError(
                f"Only scalar Quantity values can be used in column arithmetic, "
                f"got shape {other.shape}"
            )
        return func(self, other)

    return wrapper


type ScalarLiteral = int | float | u.Quantity
type ExpressionOperand = str | Column | DerivedScalarValue | ScalarLiteral
"""
Operand of a column or scalar expression. Strings are column names. Scalar
reductions are valid operands, as in ``(col("x") - col("x").mean()) / col("x").std()``.
"""
type ComparisonOperand = Column | DerivedScalarValue | ScalarLiteral
# Operands are evaluated arrays, Quantities, or scalars; the result is a boolean mask.
type MaskOperator = Callable[[Any, Any], np.ndarray]


def _log10(
    left: np.ndarray | u.UnitBase,
    right: None,
    unit_container: type[u.LogUnit],
):
    if isinstance(left, u.UnitBase):
        return unit_container(left)

    if isinstance(left, u.Quantity):
        unit = left.unit
        if isinstance(unit, u.LogUnit):
            raise ValueError("Cannot take the log of a log unit!")  # noqa: TRY004 — domain error, not a type error
        return np.log10(left.value) * unit_container(unit)

    return np.log10(left)


def _exp10(
    left: np.ndarray | u.UnitBase,
    right: None,
    expected_unit_container: type[u.LogUnit],
):
    if isinstance(left, u.LogUnit):
        if not isinstance(left, expected_unit_container):
            raise TypeError(
                f"Expected a unit of type {expected_unit_container}, found {type(left)}"
            )
        return left.physical_unit

    if isinstance(left, u.Quantity):
        unit = left.unit
        if not isinstance(unit, u.LogUnit):
            raise TypeError(
                "Can only raise 10 to a unitful value if the unit is logarithmic"
            )
        if not isinstance(unit, expected_unit_container):
            raise TypeError(
                f"Expected a unit of type {expected_unit_container}, found {type(left)}"
            )
        return (10**left.value) * unit.physical_unit

    if isinstance(left, u.UnitBase):
        raise TypeError("Cannot raise 10 to a bare unit")
    return 10**left


def _sqrt(left: np.ndarray | u.UnitBase, right: None):
    return left**0.5


def _mean(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.mean(left)


def _std(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.std(left)


def _var(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left**2
    return np.var(left)


def _min(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.min(left)


def _max(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.max(left)


def _median(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.median(left)


def _sum(left: Any, right: None) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.sum(left)


def _quantile(left: Any, right: None, q: float) -> Any:
    if isinstance(left, u.UnitBase):
        return left
    return np.quantile(left, q)


def _require_dimensionless(unit: u.UnitBase, func_name: str) -> None:
    if not unit.is_equivalent(u.dimensionless_unscaled):
        raise UnitsError(
            f"{func_name} requires a dimensionless input, got unit '{unit}'"
        )


def _arcsin(left: Any, right: Any) -> Any:
    if isinstance(left, u.UnitBase):
        _require_dimensionless(left, "arcsin")
        return u.rad
    if isinstance(left, u.Quantity):
        _require_dimensionless(left.unit, "arcsin")
        return np.arcsin(left.value) * u.rad
    return np.arcsin(left)


def _arccos(left: Any, right: Any) -> Any:
    if isinstance(left, u.UnitBase):
        _require_dimensionless(left, "arccos")
        return u.rad
    if isinstance(left, u.Quantity):
        _require_dimensionless(left.unit, "arccos")
        return np.arccos(left.value) * u.rad
    return np.arccos(left)


def _arctan2(left: Any, right: Any) -> Any:
    left_is_unit = isinstance(left, u.UnitBase)
    right_is_unit = isinstance(right, u.UnitBase)
    if left_is_unit or right_is_unit:
        if not (left_is_unit and right_is_unit) or not left.is_equivalent(right):
            raise UnitsError(
                "arctan2 requires both inputs to have equivalent units or both to be unitless"
            )
        return u.rad
    left_is_qty = isinstance(left, u.Quantity)
    right_is_qty = isinstance(right, u.Quantity)
    if left_is_qty != right_is_qty:
        raise UnitsError(
            "arctan2 requires both inputs to have equivalent units or both to be unitless"
        )
    if left_is_qty:
        if not left.unit.is_equivalent(right.unit):
            raise UnitsError(
                f"arctan2 inputs have incompatible units: '{left.unit}' and '{right.unit}'"
            )
        return np.arctan2(left.value, right.value) * u.rad
    return np.arctan2(left, right)


class ConstructedColumn(Protocol):
    """A lazy producer, possibly unbound until registered with a dataset.

    Binding resolves dependencies and output names without mutating the input.
    Output metadata requires a named producer; UUID dependencies require binding.
    """

    @property
    def uuid(self) -> UUID | None: ...

    @property
    def requires(self) -> set[UUID]: ...

    @property
    def requires_names(self) -> set[str]: ...

    @property
    def dep_map(self) -> dict[str, UUID] | None: ...

    @property
    def produces(self) -> set[str]: ...

    @property
    def description(self) -> str | None: ...

    def bind(
        self,
        name_to_uuid: dict[str, UUID],
        all_known_uuids: set[UUID],
        *,
        output_name: str | None = None,
        description: str | None = None,
    ) -> ConstructedColumn: ...

    @property
    def no_cache(self) -> bool: ...
    def evaluate(
        self,
        data: dict[str, np.ndarray],
        index: DataIndex | None,
    ) -> np.ndarray | dict[str, np.ndarray]: ...

    def get_units(self, units: Mapping[str, UnitValue]) -> dict[str, UnitValue]:
        """Map each output name to its unit, given the units of the inputs."""
        ...


class RawColumn:
    def __init__(
        self,
        name,
        description,
        _uuid: UUID,
        alias=None,
        _dep_uuid=None,
        no_cache: bool = False,
        on_disk: bool = False,
    ):
        self.__name = name
        self.__description = description
        self.__alias = alias
        self.__uuid = _uuid
        self.__dep_uuid: UUID | None = _dep_uuid
        self.__no_cache = no_cache
        self.__on_disk = on_disk

    @property
    def uuid(self) -> UUID:
        return self.__uuid

    @property
    def name(self):
        return self.__name

    def bind(
        self, name_to_uuid: dict[str, UUID], all_known_uuids: set[UUID]
    ) -> RawColumn:
        if self.__alias is None:
            return self
        dep_uuid = name_to_uuid[self.__name]
        return RawColumn(
            self.__name,
            self.__description,
            alias=self.__alias,
            _dep_uuid=dep_uuid,
            _uuid=self.__uuid,
            no_cache=self.__no_cache,
            on_disk=self.__on_disk,
        )

    @property
    def requires(self) -> set[UUID]:
        if self.__alias is None:
            return set()
        if self.__dep_uuid is None:
            raise RuntimeError(
                f"RawColumn alias '{self.__alias}' has not been bound yet."
            )
        return {self.__dep_uuid}

    @property
    def on_disk(self) -> bool:
        return self.__on_disk

    @property
    def requires_names(self) -> set[str]:
        """Return the underlying column name when this is an alias, else empty set."""
        if self.__alias is None:
            return set()
        return {self.__name}

    @property
    def dep_map(self) -> dict[str, UUID]:
        if self.__alias is None:
            return {}
        if self.__dep_uuid is None:
            raise RuntimeError(
                f"RawColumn alias '{self.__alias}' has not been bound yet."
            )
        return {self.__name: self.__dep_uuid}

    @property
    def no_cache(self):
        return self.__no_cache

    @property
    def alias(self) -> str | None:
        return self.__alias

    @property
    def produces(self) -> set[str]:
        return {self.__alias or self.__name}

    @property
    def description(self):
        return self.__description

    def get_units(self, units: Mapping[str, UnitValue]) -> dict[str, UnitValue]:
        """Producer metadata: the unit of the underlying column, under its output name."""
        return {name: units[self.__name] for name in self.produces}

    def evaluate(self, data: dict[str, np.ndarray], *a, **kw):
        return data[self.__name]


class DerivedScalarValue:
    """
    A scalar value derived from a column reduction (mean, std, quantile, ...) or
    from arithmetic between other scalar values. Used inside column arithmetic to
    express things like column normalization: :code:`(col - col.mean()) / col.std()`.

    Reductions are computed over the rows that are materialized at evaluation time,
    so applying a filter or :code:`bound` before the reduction changes the result.
    """

    def __init__(
        self,
        lhs: ExpressionOperand,
        rhs: ExpressionOperand | None,
        operation: Callable,
        description: str | None = None,
        output_name: str | None = None,
        _dep_map: dict[str, UUID] | None = None,
        no_cache: bool = True,
        _uuid: UUID | None = None,
        reducer: Reducer | None = None,
    ):
        self.lhs = lhs
        self.rhs = rhs
        self.operation = operation
        self.name = output_name
        self.description = description if description is not None else "None"
        self.__uuid = _uuid
        self.__dep_map: dict[str, UUID] | None = _dep_map
        self.__no_cache = no_cache
        self.__reducer = reducer

    def _traverse_names(self) -> set[str]:
        vals: set[str] = set()
        if isinstance(self.lhs, str):
            vals.add(self.lhs)
        elif isinstance(self.lhs, (DerivedScalarValue, Column)):
            vals |= self.lhs._traverse_names()
        if isinstance(self.rhs, str):
            vals.add(self.rhs)
        elif isinstance(self.rhs, (DerivedScalarValue, Column)):
            vals |= self.rhs._traverse_names()
        return vals

    @property
    def uuid(self) -> UUID | None:
        return self.__uuid

    @property
    def dep_map(self) -> dict[str, UUID] | None:
        return self.__dep_map

    @property
    def requires(self) -> set[UUID]:
        if self.__dep_map is None:
            raise RuntimeError(
                f"DerivedScalarValue '{self.name}' has not been bound yet."
            )
        return set(self.__dep_map.values())

    @property
    def requires_names(self) -> set[str]:
        """Return all leaf column names in the expression tree."""
        return self._traverse_names()

    @property
    def produces(self) -> set[str]:
        if self.name is None:
            raise RuntimeError("Cannot get output names for an unnamed expression.")
        return {self.name}

    @property
    def no_cache(self):
        return self.__no_cache

    @property
    def reducer(self) -> Reducer | None:
        return self.__reducer

    def with_reducer(self, reducer: Reducer) -> DerivedScalarValue:
        """
        Return a new DerivedScalarValue with the given reducer attached,
        recursively attaching it to any nested DerivedScalarValue in lhs/rhs.
        Does not mutate self.
        """
        new_lhs = _attach_reducer(self.lhs, reducer)
        new_rhs = _attach_reducer(self.rhs, reducer)
        return DerivedScalarValue(
            new_lhs,
            new_rhs,
            self.operation,
            description=self.description,
            output_name=self.name,
            _dep_map=self.__dep_map,
            no_cache=self.__no_cache,
            _uuid=self.__uuid,
            reducer=reducer,
        )

    def bind(
        self,
        name_to_uuid: dict[str, UUID],
        all_known_uuids: set[UUID],
        *,
        output_name: str | None = None,
        description: str | None = None,
    ) -> DerivedScalarValue:
        """
        Resolve each dependency column name to the UUID of the producer that was
        producing it at the time this scalar was registered with a dataset.
        Returns a new bound DerivedScalarValue; does not mutate this instance.
        ``output_name`` and ``description`` override metadata on the returned copy.
        """
        name = output_name if output_name is not None else self.name
        if name is None:
            raise RuntimeError("Cannot bind an unnamed expression.")
        required_names = self.requires_names
        if missing := required_names.difference(name_to_uuid):
            raise ValueError(f"Derived scalar depends on unknown columns {missing}")

        dep_map = {name: name_to_uuid[name] for name in required_names}
        uuid = get_derived_column_uuid(dep_map.values(), {name}, all_known_uuids)

        return DerivedScalarValue(
            self.lhs,
            self.rhs,
            self.operation,
            self.description if description is None else description,
            name,
            _dep_map=dep_map,
            no_cache=self.__no_cache,
            _uuid=uuid,
            reducer=self.__reducer,
        )

    def __repr__(self):
        op_str = render_op(self.operation)
        if self.rhs is None:
            return f"{op_str}({self.lhs})"
        return f"{self.lhs} {op_str} {self.rhs}"

    def check_parent_existance(self, names: set[str]) -> bool:
        match self.lhs:
            case Column() | DerivedScalarValue():
                lhs_valid = self.lhs.check_parent_existance(names)
            case _:
                lhs_valid = True
        match self.rhs:
            case Column() | DerivedScalarValue():
                rhs_valid = self.rhs.check_parent_existance(names)
            case _:
                rhs_valid = True
        return lhs_valid and rhs_valid

    def infer_unit(self, units: Mapping[str, UnitValue]) -> UnitValue:
        """
        Infer the unit of this single expression from the units of its inputs.
        Works for unnamed expressions. See :meth:`get_units` for producer metadata.
        """
        match self.lhs:
            case Column() | DerivedScalarValue():
                lhs_unit = self.lhs.infer_unit(units)
            case u.Quantity():
                lhs_unit = self.lhs.unit
            case _:
                lhs_unit = None
        match self.rhs:
            case Column() | DerivedScalarValue():
                rhs_unit = self.rhs.infer_unit(units)
            case u.Quantity():
                rhs_unit = self.rhs.unit
            case _:
                rhs_unit = None

        if self.operation in (op.sub, op.add):
            if lhs_unit != rhs_unit:
                raise UnitsError("Cannot add/subtract scalars with different units!")
            return lhs_unit

        match (lhs_unit, rhs_unit):
            case (None, None):
                return None
            case (_, None):
                if self.operation == op.pow:
                    return self.operation(lhs_unit, self.rhs)
                return self.operation(lhs_unit, 1)
            case (None, _):
                return self.operation(1, rhs_unit)
            case (_, _):
                return self.operation(lhs_unit, rhs_unit)

    def get_units(self, units: Mapping[str, UnitValue]) -> dict[str, UnitValue]:
        """
        Producer metadata: map the output name of this named expression to its
        inferred unit.
        """
        if self.name is None:
            raise RuntimeError("Cannot get output units for an unnamed expression.")
        return {self.name: self.infer_unit(units)}

    def evaluate(
        self, data: dict[str, np.ndarray], index: DataIndex | None = None
    ) -> Any:
        match self.lhs:
            case Column() | DerivedScalarValue():
                lhs = self.lhs.evaluate(data)
            case _:
                lhs = self.lhs
        match self.rhs:
            case Column() | DerivedScalarValue():
                rhs = self.rhs.evaluate(data)
            case _:
                rhs = self.rhs
        if rhs is None:
            reducer = self.__reducer
            if reducer is None:
                from opencosmo.column.reducer import LocalReducer

                reducer = LocalReducer()
            return reducer.reduce(self.operation, lhs)
        return self.operation(lhs, rhs)

    def _combine_on_left(self, other: Any, operation: Callable):
        if isinstance(other, u.Quantity) and not other.isscalar:
            raise ValueError(
                f"Only scalar Quantity values can be used in column arithmetic, "
                f"got shape {other.shape}"
            )
        match other:
            case DerivedScalarValue() | int() | float() | u.Quantity():
                return DerivedScalarValue(
                    self, other, operation, description=None, output_name=None
                )
            case Column():
                return Column(self, other, operation)
            case _:
                return NotImplemented

    def _combine_on_right(self, other: Any, operation: Callable):
        if isinstance(other, u.Quantity) and not other.isscalar:
            raise ValueError(
                f"Only scalar Quantity values can be used in column arithmetic, "
                f"got shape {other.shape}"
            )
        match other:
            case DerivedScalarValue() | int() | float() | u.Quantity():
                return DerivedScalarValue(
                    other, self, operation, description=None, output_name=None
                )
            case Column():
                return Column(other, self, operation)
            case _:
                return NotImplemented

    __mul__ = partialmethod(_combine_on_left, operation=op.mul)
    __rmul__ = partialmethod(_combine_on_right, operation=op.mul)
    __truediv__ = partialmethod(_combine_on_left, operation=op.truediv)
    __rtruediv__ = partialmethod(_combine_on_right, operation=op.truediv)
    __add__ = partialmethod(_combine_on_left, operation=op.add)
    __radd__ = partialmethod(_combine_on_right, operation=op.add)
    __sub__ = partialmethod(_combine_on_left, operation=op.sub)
    __rsub__ = partialmethod(_combine_on_right, operation=op.sub)

    def __pow__(self, other: Any):
        match other:
            case int() | float():
                return DerivedScalarValue(self, other, op.pow)
            case _:
                return NotImplemented

    def __eq__(  # ty: ignore[incompatible-method-override]
        self, other: ComparisonOperand
    ) -> ColumnMask:
        return ColumnMask(self, other, op.eq)

    def __ne__(  # ty: ignore[incompatible-method-override]
        self, other: ComparisonOperand
    ) -> ColumnMask:
        return ColumnMask(self, other, op.ne)

    def __gt__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.gt)

    def __ge__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.ge)

    def __lt__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.lt)

    def __le__(self, other: ComparisonOperand) -> ColumnMask:
        return ColumnMask(self, other, op.le)


class EvaluatedColumn:
    def __init__(
        self,
        func: Callable,
        requires: set[str],
        produces: set[str],
        format: str,
        units: Mapping[str, UnitValue],
        strategy: EvaluateStrategy = EvaluateStrategy.ROW_WISE,
        batch_size: int = -1,
        should_unpack_data: bool = True,
        description: str | None = None,
        _dep_map: dict[str, UUID] | None = None,
        no_cache: bool = False,
        _uuid: UUID | None = None,
        _unit_context: UnitContext | None = None,
        _is_comoving: bool = True,
        **kwargs: Any,
    ):
        self.__func = func
        self.__unit_context = _unit_context
        self.__is_comoving = _is_comoving
        self.__requires = requires
        self.__should_unpack_data = should_unpack_data
        self.__kwargs = kwargs
        self.__produces = produces
        self.__units = dict(units)
        self.__format = format
        self.__strategy = strategy
        self.__batch_size = batch_size
        self.__no_cache = no_cache
        self.description = description
        self.__uuid = _uuid
        self.__dep_map = _dep_map

    @property
    def uuid(self) -> UUID | None:
        return self.__uuid

    @property
    def dep_map(self) -> dict[str, UUID] | None:
        return self.__dep_map

    def bind(
        self,
        name_to_uuid: dict[str, UUID],
        all_known_uuids: set[UUID],
        *,
        output_name: str | None = None,
        description: str | None = None,
    ) -> EvaluatedColumn:
        """
        Resolve each dependency column name to the UUID of the producer that was
        producing it at the time this column was registered with a dataset.
        Returns a new bound EvaluatedColumn; does not mutate this instance.
        Output names come from ``produces``; ``output_name`` is ignored.
        """
        dep_map = {name: name_to_uuid[name] for name in self.__requires}
        uuid = get_derived_column_uuid(
            set(dep_map.values()), self.produces, all_known_uuids
        )
        return EvaluatedColumn(
            self.__func,
            self.__requires,
            self.__produces,
            self.__format,
            self.__units,
            self.__strategy,
            self.__batch_size,
            self.__should_unpack_data,
            self.description if description is None else description,
            _dep_map=dep_map,
            no_cache=self.__no_cache,
            _uuid=uuid,
            _unit_context=self.__unit_context,
            _is_comoving=self.__is_comoving,
            **self.__kwargs,
        )

    @property
    def requires_names(self) -> set[str]:
        """Return the required column names (as strings), for use in data lookup."""
        if self.__dep_map is not None:
            return set(self.__dep_map.keys())
        return copy(self.__requires)

    def with_kwargs(self, **new_kwargs: Any):
        new_kwargs = self.__kwargs | new_kwargs
        return EvaluatedColumn(
            self.__func,
            self.__requires,
            self.__produces,
            self.__format,
            self.__units,
            self.__strategy,
            self.__batch_size,
            self.__should_unpack_data,
            self.description,
            _dep_map=self.__dep_map,
            _unit_context=self.__unit_context,
            _is_comoving=self.__is_comoving,
            **new_kwargs,
        )

    @property
    def name(self):
        return function_name(self.__func)

    @property
    def unit_context(self) -> UnitContext | None:
        """
        The unit convention and conversions this column is always evaluated in, or
        None if it is evaluated in whatever context the dataset is in.
        """
        return self.__unit_context

    @property
    def convention(self) -> UnitConvention | None:
        if self.__unit_context is None:
            return None
        return self.__unit_context.convention

    @property
    def is_comoving(self) -> bool:
        return self.__is_comoving

    @property
    def requires(self) -> set[UUID]:
        if self.__dep_map is None:
            raise RuntimeError(f"EvaluatedColumn '{self.name}' has not been bound yet.")
        return set(self.__dep_map.values())

    @property
    def no_cache(self):
        return self.__no_cache

    @property
    def produces(self):
        return copy(self.__produces)

    @property
    def signature(self):
        return signature(self.__func)

    @property
    def strategy(self):
        return self.__strategy

    @property
    def batch_size(self):
        return self.__batch_size

    @property
    def format(self):
        return self.__format

    @property
    def kwarg_names(self):
        return self.__kwargs.keys()

    def get_units(self, units: Mapping[str, UnitValue]) -> dict[str, UnitValue]:
        return dict(self.__units)

    def evaluate(self, data: dict[str, np.ndarray], index: DataIndex | None):
        data = {name: data[name] for name in self.__requires}
        chunk_sizes: int | np.ndarray | None = (
            index[1] if isinstance(index, tuple) else None
        )

        if self.batch_size > 0:
            strategy = EvaluateStrategy.CHUNKED
            chunk_sizes = self.batch_size

        else:
            strategy = self.__strategy

        match strategy:
            case EvaluateStrategy.VECTORIZE:
                return evaluate_vectorized(
                    data,
                    self.__func,
                    self.__kwargs,
                    index,
                    self.__should_unpack_data,
                )
            case EvaluateStrategy.ROW_WISE:
                return evaluate_chunks(
                    data,
                    self.__func,
                    self.__kwargs,
                    1,
                    self.__format,
                    self.__should_unpack_data,
                    stack_chunks=True,
                )
            case EvaluateStrategy.CONCATENATE_ROWS:
                return evaluate_chunks(
                    data,
                    self.__func,
                    self.__kwargs,
                    1,
                    self.__format,
                    self.__should_unpack_data,
                )
            case EvaluateStrategy.CHUNKED:
                if chunk_sizes is None:
                    raise ValueError(
                        "Cannot evaluate in CHUNKED strategy with a non-chunked index"
                    )
                return evaluate_chunks(
                    data,
                    self.__func,
                    self.__kwargs,
                    chunk_sizes,
                    self.__format,
                    self.__should_unpack_data,
                )

    def evaluate_for_storage(
        self, data: dict[str, np.ndarray], index: DataIndex | None
    ) -> dict[str, np.ndarray]:
        """
        Evaluate and return numpy-formatted output suitable for the column
        cache. Input arrives in the numpy/astropy form used internally, so
        it is first converted to the user's requested format before the
        function runs, and the output is converted back to numpy.
        """
        from opencosmo.dataset.formats import to_format_dict, to_numpy_dict

        required = {name: data[name] for name in self.__requires}
        converted = to_format_dict(required, self.__format)
        output = self.evaluate(converted, index)
        if not isinstance(output, dict):
            output = {next(iter(self.__produces)): output}
        return to_numpy_dict(output)


def _evaluate_scalar(scalar: DerivedScalarValue, data: dict[str, np.ndarray]) -> Any:
    """
    Materialize the columns a DerivedScalarValue depends on and evaluate
    the reduction against them. Pulls data via the astropy format so Quantity
    units survive into the reduction. Attaches the default reducer (auto-MPI).
    """
    from opencosmo.column.reducer import default_reducer

    required = scalar._traverse_names()
    if not required:
        return scalar.evaluate({})
    reducer = default_reducer("global")
    scalar = scalar.with_reducer(reducer) if scalar.reducer is None else scalar
    return scalar.evaluate(data)


def _evaluate_operand(operand: Any, columns: dict[str, np.ndarray]) -> Any:
    match operand:
        case Column(lhs=str() as name, rhs=None, operation=operation) if (
            operation is ident
        ):
            return columns[name]
        case Column():
            return operand.evaluate(columns)
        case DerivedScalarValue():
            return _evaluate_scalar(operand, columns)
        case _:
            return operand


class ColumnMask:
    """
    A mask is a class that represents a mask on a column. ColumnMasks evaluate
    to t/f for every element in the given column.
    """

    def __init__(
        self,
        left: ComparisonOperand,
        right: ComparisonOperand | Iterable[ScalarLiteral],
        operator: MaskOperator,
    ):
        self.left = left
        self.right = right
        self.operator = operator

    @property
    def requires_names(self) -> set[str]:
        requires_names = set()
        match self.left:
            case Column() | DerivedScalarValue():
                requires_names |= self.left.requires_names
            case _:
                pass
        match self.right:
            case Column() | DerivedScalarValue():
                requires_names |= self.right.requires_names
            case str():
                requires_names.add(self.right)
            case _:
                pass
        return requires_names

    def apply(self, columns: dict[str, np.ndarray]):
        left = _evaluate_operand(self.left, columns)
        right = _evaluate_operand(self.right, columns)
        if (
            isinstance(left, u.Quantity)
            and not isinstance(right, u.Quantity)
            and not isinstance(self.right, Column)
        ):
            return self.operator(left.value, right)
        result = self.operator(left, right)
        return result

    def with_reducer(self, reducer: Reducer) -> ColumnMask:
        """
        Return a new ColumnMask with the given reducer attached to any nested
        Column / DerivedScalarValue nodes. Does not mutate self.
        """
        return ColumnMask(
            _attach_reducer(self.left, reducer),
            _attach_reducer(self.right, reducer),
            self.operator,
        )

    def __and__(self, other: Self | CompoundColumnMask):
        return CompoundColumnMask(self, other, op.and_)

    def __or__(self, other: Self | CompoundColumnMask):
        return CompoundColumnMask(self, other, op.or_)


class CompoundColumnMask:
    def __init__(
        self,
        left: ColumnMask | Self,
        right: ColumnMask | Self,
        op: Callable[[np.ndarray, np.ndarray], np.ndarray],
    ):
        self.left = left
        self.right = right
        self.op = op

    @property
    def requires_names(self):
        columns = set()
        columns |= self.left.requires_names
        columns |= self.right.requires_names
        return columns

    def __and__(self, other: ColumnMask | Self):
        return CompoundColumnMask(self, other, op.and_)

    def __or__(self, other: ColumnMask | Self):
        return CompoundColumnMask(self, other, op.or_)

    def apply(self, columns: dict[str, np.ndarray]):
        left_mask = self.left.apply(columns)
        right_mask = self.right.apply(columns)
        return self.op(left_mask, right_mask)

    def with_reducer(self, reducer: Reducer) -> CompoundColumnMask:
        """
        Return a new CompoundColumnMask with the given reducer attached
        recursively to any nested Column / DerivedScalarValue nodes.
        Does not mutate self.
        """
        return CompoundColumnMask(
            self.left.with_reducer(reducer),
            self.right.with_reducer(reducer),
            self.op,
        )


def mask_contains_scalar(mask: ColumnMask | CompoundColumnMask) -> bool:
    """True if any leaf of a mask tree references a DerivedScalarValue."""
    if isinstance(mask, ColumnMask):
        return isinstance(mask.left, DerivedScalarValue) or isinstance(
            mask.right, DerivedScalarValue
        )
    if isinstance(mask, CompoundColumnMask):
        return mask_contains_scalar(mask.left) or mask_contains_scalar(mask.right)
    return False


def resolve_mask_scalars(
    mask: ColumnMask | CompoundColumnMask,
    evaluator: Callable[[DerivedScalarValue], Any],
) -> ColumnMask | CompoundColumnMask:
    """
    Return a new mask tree with every DerivedScalarValue leaf replaced by
    evaluator(scalar). The shape of the tree is preserved.
    """
    if isinstance(mask, ColumnMask):
        return ColumnMask(
            substitute_scalars(mask.left, evaluator),
            substitute_scalars(mask.right, evaluator),
            mask.operator,
        )
    if isinstance(mask, CompoundColumnMask):
        return CompoundColumnMask(
            resolve_mask_scalars(mask.left, evaluator),
            resolve_mask_scalars(mask.right, evaluator),
            mask.op,
        )
    return mask


def _attach_reducer(node: Any, reducer: Reducer) -> Any:
    """
    Helper to recursively attach a reducer to DerivedScalarValue nodes within a tree.
    Used by DerivedScalarValue.with_reducer() and ColumnMask.with_reducer().
    """
    if isinstance(node, DerivedScalarValue):
        return node.with_reducer(reducer)
    if isinstance(node, Column):
        return node.with_reducer(reducer)
    return node


def _contains_scalar(node: Any) -> bool:
    """
    Walk the expression tree and check if any DerivedScalarValue is present.
    """
    if isinstance(node, DerivedScalarValue):
        return True
    return isinstance(node, Column) and (
        _contains_scalar(node.lhs) or _contains_scalar(node.rhs)
    )


def produces_scalar(node: Any) -> bool:
    """
    True if evaluating ``node`` against any column inputs collapses to a single
    value (i.e. the top of the tree is a DerivedScalarValue reduction or scalar
    arithmetic, never a Column op).

    Differs from ``_contains_scalar``: ``col + col.mean()`` *contains* a scalar
    but does not *produce* a scalar — the top is a Column.
    """
    return bool(isinstance(node, DerivedScalarValue))


def substitute_scalars(
    node: Any, evaluator: Callable[[DerivedScalarValue], Any]
) -> Any:
    """
    Walk and return a new tree with each DerivedScalarValue replaced by evaluator(scalar).
    Used by Lightcone.filter() (eager substitution) and Lightcone.get_data() (lazy).
    """
    if isinstance(node, DerivedScalarValue):
        return evaluator(node)
    if isinstance(node, Column):
        new_lhs = substitute_scalars(node.lhs, evaluator)
        new_rhs = substitute_scalars(node.rhs, evaluator)
        return Column(
            new_lhs,
            new_rhs,
            node.operation,
            node.description,
            node.name,
            _dep_map=node.dep_map,
            _uuid=node.uuid,
        )
    return node
