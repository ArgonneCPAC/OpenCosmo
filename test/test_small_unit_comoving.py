from __future__ import annotations

from shutil import copyfile
from typing import TYPE_CHECKING

import astropy.cosmology.units as cu
import astropy.units as u
import h5py
import numpy as np
import opencosmo as oc
import pytest
from astropy.cosmology import Planck18
from opencosmo.units import UnitConvention
from opencosmo.units.get import (
    KNOWN_UNITS,
    UnitApplicator,
    get_unit_applicators_dict,
    known_unit_is_comoving,
)
from opencosmo.units.spec import COMOVING_FLAG_ATTR

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    "unit",
    [
        u.kpc,
        u.pc,
        u.kpc / cu.littleh,
        u.Msun / u.kpc**3,
        u.dex(u.Msun / u.kpc**2),
    ],
)
def test_small_length_units_are_not_comoving(unit):
    applicator = UnitApplicator.from_unit(
        unit, UnitConvention.SCALEFREE, Planck18, is_comoving=None
    )
    assert applicator.is_comoving is False


@pytest.mark.parametrize(
    "unit",
    [
        u.Mpc,
        u.Mpc / cu.littleh,
        u.Msun / cu.littleh,
        u.DexUnit("erg/s"),
        u.Mpc * u.kpc,
    ],
)
def test_large_or_lengthless_units_are_comoving(unit):
    applicator = UnitApplicator.from_unit(
        unit, UnitConvention.SCALEFREE, Planck18, is_comoving=None
    )
    assert applicator.is_comoving is True


@pytest.mark.parametrize(
    "unit", [u.km / u.s, (u.km / u.s) ** 2, u.Msun / cu.littleh * u.km / u.s]
)
def test_velocities_remain_comoving(unit):
    applicator = UnitApplicator.from_unit(
        unit, UnitConvention.SCALEFREE, Planck18, is_comoving=None
    )
    assert applicator.is_comoving is True


@pytest.mark.parametrize(("unit", "is_comoving"), [(u.kpc, True), (u.Mpc, False)])
def test_explicit_flag_overrides_inference(unit, is_comoving):
    applicator = UnitApplicator.from_unit(
        unit, UnitConvention.COMOVING, Planck18, is_comoving=is_comoving
    )
    assert applicator.is_comoving is is_comoving


@pytest.mark.parametrize(
    "base_convention", [UnitConvention.COMOVING, UnitConvention.SCALEFREE]
)
def test_inferred_small_unit_not_scaled_in_physical(base_convention):
    a = 0.5
    raw = np.array([1.0, 2.0])
    kpc = UnitApplicator.from_unit(u.kpc, base_convention, Planck18, is_comoving=None)
    mpc = UnitApplicator.from_unit(u.Mpc, base_convention, Planck18, is_comoving=None)

    kpc_physical = kpc.apply(
        raw, UnitConvention.PHYSICAL, unit_kwargs={"scale_factor": a}
    )
    mpc_physical = mpc.apply(
        raw, UnitConvention.PHYSICAL, unit_kwargs={"scale_factor": a}
    )
    assert isinstance(kpc_physical, u.Quantity)
    assert isinstance(mpc_physical, u.Quantity)
    assert np.allclose(kpc_physical.to_value(u.kpc), raw)
    assert np.allclose(mpc_physical.to_value(u.Mpc), raw * a)


def test_applicators_dict_infers_missing_flags():
    units = {"small": u.kpc, "large": u.Mpc, "flagged": u.kpc}
    inferred = get_unit_applicators_dict(units, UnitConvention.COMOVING, Planck18)
    assert inferred["small"].is_comoving is False
    assert inferred["large"].is_comoving is True

    partial = get_unit_applicators_dict(
        units, UnitConvention.COMOVING, Planck18, {"flagged": True}
    )
    assert partial["small"].is_comoving is False
    assert partial["large"].is_comoving is True
    assert partial["flagged"].is_comoving is True


@pytest.mark.parametrize("is_comoving", [None, True])
def test_quantity_unit_keeps_prefactor(is_comoving):
    unit = KNOWN_UNITS["H0^-1"]
    assert isinstance(unit, u.Quantity)
    applicator = UnitApplicator.from_unit(
        unit, UnitConvention.SCALEFREE, Planck18, is_comoving=is_comoving
    )
    value = applicator.apply(np.array([1.0]), UnitConvention.SCALEFREE)
    assert isinstance(value, u.Quantity)
    assert np.allclose(value.to_value(unit.unit), unit.value)


@pytest.mark.parametrize(
    ("unit_string", "expected"),
    [
        ("comoving Mpc/h", True),
        ("h^2 keV / (comoving cm)^3", True),
        ("Msun * (km/s)^2", False),
        ("cm^-3", False),
        ("keV * cm^2", False),
        ("Msun/h * km/s", True),
        ("kpc", None),
        (None, None),
    ],
)
def test_known_unit_labels(unit_string, expected):
    assert known_unit_is_comoving(unit_string) is expected


def __relabel(tmp_path: Path, source: Path, unit: str, flag: bool | None) -> Path:
    new_path = tmp_path / source.name
    copyfile(source, new_path)
    with h5py.File(new_path, "r+") as file:
        column = file["data"]["sod_halo_radius"]
        column.attrs["unit"] = unit
        if flag is not None:
            column.attrs[COMOVING_FLAG_ATTR] = flag
    return new_path


@pytest.mark.parametrize(
    ("unit", "flag", "power"),
    [
        ("kpc", None, 0),
        ("kpc", True, 1),
        ("comoving Mpc/h", False, 0),
        ("Msun * (km/s)^2", None, 0),
        ("cm^-3", None, 0),
        ("Msun/h * km/s", None, 1),
        ("km/s", None, 1),
    ],
)
def test_file_column_physical_conversion(test_data, tmp_path, unit, flag, power):
    path = __relabel(tmp_path, test_data.snapshot.alternate_step, unit, flag)
    ds = oc.open(path).select(["sod_halo_radius", "fof_halo_com_x"])
    assert ds.redshift != 0
    a = ds.cosmology.scale_factor(ds.redshift)
    comoving = ds.get_data()
    physical = ds.with_units("physical").get_data()

    expected = comoving["sod_halo_radius"].value * a**power
    assert np.allclose(physical["sod_halo_radius"].value, expected)
    assert np.allclose(
        physical["fof_halo_com_x"].value, comoving["fof_halo_com_x"].value * a
    )


def test_inferred_flag_survives_write(test_data, tmp_path):
    path = __relabel(tmp_path, test_data.snapshot.alternate_step, "kpc", None)
    ds = oc.open(path).select(["sod_halo_radius", "fof_halo_com_x"])
    ds = ds.with_new_columns(x2=oc.col("fof_halo_com_x") * 2)
    out = tmp_path / "out.hdf5"
    oc.write(out, ds)

    with h5py.File(out, "r") as file:
        flags = {
            name: file["data"][name].attrs.get(COMOVING_FLAG_ATTR)
            for name in file["data"]
        }
    assert flags == {"sod_halo_radius": False, "fof_halo_com_x": True, "x2": True}

    reopened = oc.open(out)
    a = reopened.cosmology.scale_factor(reopened.redshift)
    comoving = reopened.get_data()
    physical = reopened.with_units("physical").get_data()
    assert np.allclose(
        physical["sod_halo_radius"].value, comoving["sod_halo_radius"].value
    )
    assert np.allclose(physical["x2"].value, comoving["x2"].value * a)
