"""Pure tests for transient-memory behavior during column materialization.

Covers the per-entry unit application in ``instantiate_dataset`` (raw buffers
are released as soon as they are converted) and the view-based ``remove_littleh``
conversion in ``opencosmo.units.converters``.
"""

from __future__ import annotations

import tracemalloc
import weakref
from typing import TYPE_CHECKING
from uuid import uuid4

import astropy.cosmology.units as cu
import astropy.units as u
import numpy as np
import pytest
from astropy.cosmology import Planck18
from opencosmo.column.cache import ColumnCache
from opencosmo.column.column import RawColumn
from opencosmo.dataset.instantiate import instantiate_dataset
from opencosmo.index import from_size
from opencosmo.units import UnitConvention
from opencosmo.units.converters import get_unit_without_h, remove_littleh
from opencosmo.units.get import get_unit_applicators_dict
from opencosmo.units.handler import UnitHandler

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import NoReturn

    from opencosmo.index import DataIndex

COSMOLOGY = Planck18

LITTLEH_UNITS = [
    u.Msun / cu.littleh,
    u.Unit(1e10 * u.Msun / cu.littleh),
    cu.littleh / u.Mpc,
    (u.Mpc / cu.littleh) ** 2,
    (u.Mpc / cu.littleh) ** 0.5,
    (u.Msun / cu.littleh) * (u.km / u.s) * (u.Mpc / cu.littleh),
    cu.littleh**2 * u.keV / u.cm**3,
    (u.Msun / cu.littleh) / (u.Mpc / cu.littleh) ** 3,
]

VALUE_ARRAYS = [
    np.array([1.0, -2.5, 0.0, 1e-30, np.inf, -np.inf, np.nan], dtype=np.float32),
    np.array([3.75, -1e10, 0.5, -0.25], dtype=np.float64),
    # Integer values are promoted to float by the unitful conversion.
    np.array([1, -2, 3, 7], dtype=np.int64),
]


def _astropy_reference(value: u.Quantity) -> u.Quantity:
    """The explicit Astropy conversion remove_littleh must reproduce exactly."""
    new_unit = get_unit_without_h(value.unit)
    if new_unit == value.unit:
        return value
    return value.to(new_unit, cu.with_H0(COSMOLOGY.H0))


class TestRemoveLittleH:
    @pytest.mark.parametrize("unit", LITTLEH_UNITS)
    @pytest.mark.parametrize("values", VALUE_ARRAYS)
    def test_matches_astropy_reference(
        self, unit: u.UnitBase, values: np.ndarray
    ) -> None:
        value = values * unit
        expected = _astropy_reference(value)
        result = remove_littleh(value, COSMOLOGY)
        assert result.unit == expected.unit
        assert result.value.dtype == expected.value.dtype
        assert np.array_equal(result.value, expected.value, equal_nan=True)

    def test_scalar_matches_astropy_reference(self) -> None:
        value = np.float32(2.5) * (u.Msun / cu.littleh)
        expected = _astropy_reference(value)
        result = remove_littleh(value, COSMOLOGY)
        assert result.unit == expected.unit
        assert result.value.dtype == expected.value.dtype
        assert np.array_equal(result.value, expected.value, equal_nan=True)

    def test_unit_without_h_returns_input_exactly(self) -> None:
        value = np.array([1.0, 2.0]) * u.Mpc
        assert remove_littleh(value, COSMOLOGY) is value

    def test_readonly_input_not_modified(self) -> None:
        raw = np.arange(1, 9, dtype=np.float32)
        raw.setflags(write=False)
        snapshot = raw.copy()
        value = u.Quantity(raw, u.Msun / cu.littleh, copy=False)
        result = remove_littleh(value, COSMOLOGY)
        assert np.array_equal(raw, snapshot)
        assert not raw.flags.writeable
        assert not np.shares_memory(result.value, raw)
        assert np.array_equal(
            result.value, _astropy_reference(value).value, equal_nan=True
        )

    def test_noncontiguous_input_not_modified(self) -> None:
        raw = np.arange(20, dtype=np.float64)[::2]
        snapshot = raw.copy()
        value = u.Quantity(raw, u.Mpc / cu.littleh, copy=False)
        result = remove_littleh(value, COSMOLOGY)
        assert np.array_equal(raw, snapshot)
        assert not raw.flags.c_contiguous
        assert not np.shares_memory(result.value, raw)
        expected = _astropy_reference(value)
        assert result.unit == expected.unit
        assert np.array_equal(result.value, expected.value, equal_nan=True)

    def test_function_unit_falls_back_to_astropy(self) -> None:
        # DexUnit is not a UnitBase, so the fallback path must be used and
        # produce exactly what the explicit equivalency conversion produces.
        value = np.array([1.0, -2.0, 3.5]) * u.DexUnit(u.Msun / cu.littleh)
        assert not isinstance(value.unit, u.UnitBase)
        expected = _astropy_reference(value)
        result = remove_littleh(value, COSMOLOGY)
        assert result.unit == expected.unit
        assert result.value.dtype == expected.value.dtype
        assert np.array_equal(result.value, expected.value, equal_nan=True)

    def test_function_unit_fallback_raises_like_reference(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # DexUnit is not a UnitBase, so the fallback path must be used. Patching
        # Quantity.to makes the explicit conversion and remove_littleh raise the
        # same error.
        value = np.array([1.0, 2.0]) * u.DexUnit(u.Msun / cu.littleh)
        assert not isinstance(value.unit, u.UnitBase)
        new_unit = get_unit_without_h(value.unit)

        def _conversion_failed(*args: object, **kwargs: object) -> NoReturn:
            raise RuntimeError("conversion failed")

        monkeypatch.setattr(type(value), "to", _conversion_failed)
        with pytest.raises(RuntimeError, match="conversion failed"):
            value.to(new_unit, cu.with_H0(COSMOLOGY.H0))
        with pytest.raises(RuntimeError, match="conversion failed"):
            remove_littleh(value, COSMOLOGY)


# ---------------------------------------------------------------------------
# instantiate_dataset
# ---------------------------------------------------------------------------


class _FreshArrayHandler:
    """Minimal structural DataHandler returning freshly allocated arrays.

    Holds only weak references to the arrays it hands out so tests can verify
    that raw buffers are released during materialization.
    """

    def __init__(self, n: int, order: list[str], index: DataIndex) -> None:
        self._n = n
        self._order = order
        self.index = index
        self.requests: list[set[str]] = []
        self.weak: dict[str, weakref.ref[np.ndarray]] = {}

    def get_data(self, columns: Iterable[str]) -> dict[str, np.ndarray]:
        requested = set(columns)
        self.requests.append(requested)
        out: dict[str, np.ndarray] = {}
        for name in self._order:
            if name in requested:
                arr = np.full(self._n, 1.5, dtype=np.float32)
                self.weak[name] = weakref.ref(arr)
                out[name] = arr
        return out


class _BorrowedDictHandler:
    """Returns the same dict object on every call; it must not be mutated."""

    def __init__(self, data: dict[str, np.ndarray], index: DataIndex) -> None:
        self.data = data
        self.index = index
        self.requests: list[set[str]] = []

    def get_data(self, columns: Iterable[str]) -> dict[str, np.ndarray]:
        self.requests.append(set(columns))
        return self.data


def _unit_handler(
    columns: dict[str, u.UnitBase | None],
    base: UnitConvention,
    current: UnitConvention,
    conversions: dict[str, u.UnitBase] | None = None,
) -> UnitHandler:
    applicators = get_unit_applicators_dict(columns, base, COSMOLOGY)
    return UnitHandler(base, current, COSMOLOGY, applicators, conversions=conversions)


def _raw_pair() -> tuple[RawColumn, RawColumn]:
    # Fresh UUIDs per call: the dependency-graph cache is keyed by producer UUIDs.
    mass = RawColumn("mass", "mass", uuid4())
    phi = RawColumn("phi", "phi", uuid4())
    return mass, phi


@pytest.mark.parametrize("index_kind", ["simple", "chunked"])
def test_materialization_peak_and_raw_release(index_kind: str) -> None:
    if tracemalloc.is_tracing():
        pytest.skip("tracemalloc is already active")
    n = 262144
    index: DataIndex = (
        np.arange(n, dtype=np.int64) if index_kind == "simple" else from_size(n)
    )
    # phi carries its real potential unit (km^2/s^2) instead of the mass unit.
    columns = {"mass": u.Msun / cu.littleh, "phi": u.km**2 / u.s**2}
    unit_handler = _unit_handler(
        columns, UnitConvention.SCALEFREE, UnitConvention.COMOVING
    )
    mass, phi = _raw_pair()
    producers = {mass.uuid: mass, phi.uuid: phi}
    columns_to_uuid = {"mass": mass.uuid, "phi": phi.uuid}

    handler = _FreshArrayHandler(n, ["phi", "mass"], index)
    cache = ColumnCache.empty()
    tracemalloc.start()
    try:
        data = instantiate_dataset(
            producers, columns_to_uuid, handler, cache, unit_handler, {}
        )
        peak_new = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # Both raw buffers were released once their converted replacements existed.
    assert handler.weak["mass"]() is None
    assert handler.weak["phi"]() is None

    # Bound the peak to two payloads, including conversion temporaries.
    total_raw = 2 * n * np.dtype(np.float32).itemsize
    assert peak_new <= 2.1 * total_raw

    # Per-column expectations are computed outside the traced region.
    expected = {
        name: _astropy_reference(np.full(n, 1.5, dtype=np.float32) * unit)
        for name, unit in columns.items()
    }
    for name in ("mass", "phi"):
        assert data[name].unit == expected[name].unit
        assert data[name].value.dtype == expected[name].value.dtype
        assert np.array_equal(data[name].value, expected[name].value, equal_nan=True)

    # The previous wholesale conversion peaks noticeably higher.
    old_handler = _FreshArrayHandler(n, ["phi", "mass"], index)
    tracemalloc.start()
    try:
        raw = old_handler.get_data({"mass", "phi"})
        unit_handler.apply_raw_units(raw, {})
        peak_old = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak_new < peak_old


def test_unit_kwargs_passed_through_to_converters() -> None:
    n = 8
    columns = {"x": u.Mpc}
    unit_handler = _unit_handler(
        columns, UnitConvention.COMOVING, UnitConvention.PHYSICAL
    )
    x = RawColumn("x", "x", uuid4())
    handler = _BorrowedDictHandler(
        {"x": np.arange(n, dtype=np.float64)}, np.arange(n, dtype=np.int64)
    )
    data = instantiate_dataset(
        {x.uuid: x},
        {"x": x.uuid},
        handler,
        ColumnCache.empty(),
        unit_handler,
        {"scale_factor": 0.5},
    )
    assert data["x"].unit == u.Mpc
    assert np.array_equal(data["x"].value, np.arange(n, dtype=np.float64) * 0.5)


def test_aliased_raw_column_unit_applied_once() -> None:
    n = 8
    # Production registers the alias output name with the unit handler, so both
    # the raw name and the alias have applicators.
    columns = {"mass": u.Msun / cu.littleh, "m": u.Msun / cu.littleh}
    unit_handler = _unit_handler(
        columns, UnitConvention.SCALEFREE, UnitConvention.COMOVING
    )
    original = RawColumn("mass", "mass", uuid4())
    aliased = RawColumn("mass", "mass", uuid4(), alias="m", _dep_uuid=original.uuid)
    raw = np.arange(1, n + 1, dtype=np.float64)
    handler = _BorrowedDictHandler({"mass": raw}, np.arange(n, dtype=np.int64))
    cache = ColumnCache.empty()
    data = instantiate_dataset(
        {original.uuid: original, aliased.uuid: aliased},
        {"m": aliased.uuid},
        handler,
        cache,
        unit_handler,
        {},
    )
    expected = _astropy_reference(raw * columns["mass"])
    assert data["m"].unit == expected.unit
    # Converted exactly once: a double conversion would shrink the values again.
    assert np.array_equal(data["m"].value, expected.value, equal_nan=True)


def test_repeat_instantiation_uses_cache_without_io() -> None:
    n = 8
    columns = {"mass": u.Msun / cu.littleh, "phi": u.Msun / cu.littleh}
    unit_handler = _unit_handler(
        columns, UnitConvention.SCALEFREE, UnitConvention.COMOVING
    )
    mass, phi = _raw_pair()
    producers = {mass.uuid: mass, phi.uuid: phi}
    columns_to_uuid = {"mass": mass.uuid, "phi": phi.uuid}
    handler = _FreshArrayHandler(n, ["phi", "mass"], np.arange(n, dtype=np.int64))
    cache = ColumnCache.empty()

    first = instantiate_dataset(
        producers, columns_to_uuid, handler, cache, unit_handler, {}
    )
    assert handler.requests[0] == {"mass", "phi"}

    second = instantiate_dataset(
        producers, columns_to_uuid, handler, cache, unit_handler, {}
    )
    # Second call is served entirely from the cache: no columns requested.
    assert handler.requests[1] == set()
    for name in ("mass", "phi"):
        assert second[name].unit == first[name].unit
        assert np.array_equal(second[name].value, first[name].value, equal_nan=True)


def test_borrowed_handler_dict_and_raw_arrays_not_modified() -> None:
    n = 8
    columns = {"mass": u.Msun / cu.littleh, "phi": u.dimensionless_unscaled}
    unit_handler = _unit_handler(
        columns, UnitConvention.SCALEFREE, UnitConvention.COMOVING
    )
    mass, phi = _raw_pair()
    raw_mass = np.arange(1, n + 1, dtype=np.float32)
    raw_phi = np.arange(n, dtype=np.float32) * 0.25
    raw_mass_snapshot = raw_mass.copy()
    borrowed = {"mass": raw_mass, "phi": raw_phi}
    handler = _BorrowedDictHandler(borrowed, np.arange(n, dtype=np.int64))

    data = instantiate_dataset(
        {mass.uuid: mass, phi.uuid: phi},
        {"mass": mass.uuid, "phi": phi.uuid},
        handler,
        ColumnCache.empty(),
        unit_handler,
        {},
    )

    # The handler's own dict was not mutated by aliasing or unit application.
    assert handler.data is borrowed
    assert set(borrowed) == {"mass", "phi"}
    assert borrowed["mass"] is raw_mass
    assert borrowed["phi"] is raw_phi
    # Raw input arrays are unchanged...
    assert np.array_equal(raw_mass, raw_mass_snapshot)
    assert raw_mass.dtype == np.float32
    # ...and outputs are independent arrays, not views onto the borrowed inputs.
    assert not np.shares_memory(data["mass"].value, raw_mass)
    assert data["mass"].unit == u.solMass
    expected = _astropy_reference(raw_mass * columns["mass"])
    assert np.array_equal(data["mass"].value, expected.value, equal_nan=True)
    # The dimensionless column is wrapped but its raw buffer is not reused.
    assert isinstance(data["phi"], u.Quantity)
    assert data["phi"].unit == u.dimensionless_unscaled
    assert np.array_equal(data["phi"].value, raw_phi)
    assert not np.shares_memory(data["phi"].value, raw_phi)


def test_explicit_unit_conversions_still_applied() -> None:
    n = 8
    columns = {"mass": u.Msun / cu.littleh}
    unit_handler = _unit_handler(
        columns,
        UnitConvention.SCALEFREE,
        UnitConvention.COMOVING,
        conversions={str(u.solMass): u.kg},
    )
    mass = RawColumn("mass", "mass", uuid4())
    raw = np.arange(1, n + 1, dtype=np.float64)
    handler = _BorrowedDictHandler({"mass": raw}, np.arange(n, dtype=np.int64))
    data = instantiate_dataset(
        {mass.uuid: mass},
        {"mass": mass.uuid},
        handler,
        ColumnCache.empty(),
        unit_handler,
        {},
    )
    assert data["mass"].unit == u.kg
    expected = _astropy_reference(raw * columns["mass"]).to(u.kg)
    assert np.array_equal(data["mass"].value, expected.value, equal_nan=True)
