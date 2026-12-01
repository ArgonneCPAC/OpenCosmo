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
from opencosmo.units.converters import get_unit_distance_power
from opencosmo.units.get import KNOWN_UNITS, UnitApplicator
from opencosmo.units.spec import (
    COMOVING_FLAG_ATTR,
    UnitSpec,
    unit_spec_from_dict,
    unit_spec_to_dict,
)

if TYPE_CHECKING:
    from pathlib import Path


def __flag_columns(tmp_path: Path, source: Path, columns: list[str]) -> Path:
    new_path = tmp_path / source.name
    copyfile(source, new_path)
    with h5py.File(new_path, "r+") as file:
        for name in columns:
            file["data"][name].attrs[COMOVING_FLAG_ATTR] = False
    return new_path


@pytest.fixture
def step_path(test_data):
    return test_data.snapshot.alternate_step


@pytest.fixture
def flagged_path(tmp_path, step_path):
    return __flag_columns(tmp_path, step_path, ["fof_halo_com_vx"])


def test_flagged_column_not_scaled_in_physical(flagged_path):
    ds = oc.open(flagged_path).select(["fof_halo_com_vx", "fof_halo_com_vy"])
    assert ds.redshift != 0
    comoving = ds.get_data()
    physical = ds.with_units("physical").get_data()
    a = ds.cosmology.scale_factor(ds.redshift)

    assert physical["fof_halo_com_vx"].unit == u.km / u.s
    assert np.array_equal(
        physical["fof_halo_com_vx"].value, comoving["fof_halo_com_vx"].value
    )
    assert np.allclose(
        physical["fof_halo_com_vy"].value, comoving["fof_halo_com_vy"].value * a
    )


def test_flagged_column_scalefree_to_physical(flagged_path):
    ds = oc.open(flagged_path).select("fof_halo_com_vx")
    scalefree = ds.with_units("scalefree").get_data()
    physical = ds.with_units("physical").get_data()
    assert np.array_equal(physical.value, scalefree.value)


def test_flag_is_discovered(flagged_path):
    from opencosmo.io.discover import discover_file

    group = discover_file(flagged_path).groups[0]
    specs = dict(zip(group.column_names, group.column_units))
    assert specs["fof_halo_com_vx"] == UnitSpec("comoving km/s", is_comoving=False)
    assert specs["fof_halo_com_vy"] == UnitSpec("comoving km/s", is_comoving=True)


def test_unit_spec_round_trip():
    spec = UnitSpec("km/s", is_comoving=False)
    assert unit_spec_from_dict(unit_spec_to_dict(spec)) == spec
    assert hash(spec) == hash(UnitSpec("km/s", is_comoving=False))


@pytest.mark.parametrize(
    "base_convention", [UnitConvention.COMOVING, UnitConvention.SCALEFREE]
)
@pytest.mark.parametrize("is_comoving", [True, False])
def test_applicator_round_trip(base_convention, is_comoving):
    unit = u.Mpc / cu.littleh if base_convention == UnitConvention.SCALEFREE else u.Mpc
    applicator = UnitApplicator.from_unit(
        unit, base_convention, Planck18, is_comoving=is_comoving
    )
    a = 0.5
    raw = np.array([1.0, 2.0])
    physical = applicator.apply(
        raw, UnitConvention.PHYSICAL, unit_kwargs={"scale_factor": a}
    )
    assert isinstance(physical, u.Quantity)
    hless = (raw * unit).to(u.Mpc, cu.with_H0(Planck18.H0)).value
    expected = hless * a if is_comoving else hless
    assert np.allclose(physical.to_value(u.Mpc), expected)

    back = applicator.convert_to_base(
        physical, UnitConvention.PHYSICAL, unit_kwargs={"scale_factor": a}
    )
    assert np.allclose(back.to_value(unit), raw)


KNOWN_UNIT_POWERS = {
    "comoving Mpc/h": 1,
    "comoving (Mpc/h)^2": 2,
    "comoving (Mpc/h)^3": 3,
    "comoving h/Mpc": -1,
    "comoving km/s": 1,
    "comoving (km/s)^2": 2,
    "Msun/h": None,
    "Msun/yr": None,
    "K": None,
    "comoving (Msun/h * (km/s) * Mpc/h)": 2,
    "log10(erg/s)": None,
    "h^2 keV / (comoving cm)^3": -3,
    "keV * cm^2": 2,
    "cm^-3": -3,
    "Gyr": None,
    "Msun/h / (comoving Mpc/h)^3": -3,
    "Msun/h * km/s": 1,
    "H0^-1": None,
    "Msun * (km/s)^2": 2,
}


def test_known_unit_powers_cover_all_entries():
    assert set(KNOWN_UNIT_POWERS) == set(KNOWN_UNITS)


@pytest.mark.parametrize(("name", "expected"), KNOWN_UNIT_POWERS.items())
def test_known_unit_distance_power(name, expected):
    unit = KNOWN_UNITS[name]
    if isinstance(unit, u.Quantity):
        unit = unit.unit
    assert get_unit_distance_power(unit) == expected


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        (u.erg / u.s, None),
        (u.keV / u.cm**3, -3),
        (u.l, 3),
        (u.cm / u.Mpc, None),
        (u.g * u.cm**2 / u.s**2, 2),
    ],
)
def test_distance_power_ignores_compound_units(unit, expected):
    assert get_unit_distance_power(unit) == expected


def test_energy_density_scales_by_comoving_volume():
    unit = KNOWN_UNITS["h^2 keV / (comoving cm)^3"]
    applicator = UnitApplicator.from_unit(unit, UnitConvention.SCALEFREE, Planck18)
    a = 0.5
    raw = np.array([1.0])
    comoving = applicator.apply(raw, UnitConvention.COMOVING)
    physical = applicator.apply(
        raw, UnitConvention.PHYSICAL, unit_kwargs={"scale_factor": a}
    )
    assert isinstance(comoving, u.Quantity) and isinstance(physical, u.Quantity)
    assert np.allclose(physical.value, comoving.value * a**-3)


def __written_flags(path: Path) -> dict[str, object]:
    with h5py.File(path, "r") as file:
        return {
            name: file["data"][name].attrs.get(COMOVING_FLAG_ATTR)
            for name in file["data"]
        }


def test_derived_flag_inference(flagged_path):
    ds = oc.open(flagged_path).select(["fof_halo_com_vx", "fof_halo_com_vy"])
    vx = oc.col("fof_halo_com_vx")
    vy = oc.col("fof_halo_com_vy")
    ds = ds.with_new_columns(vx2=vx * 2, vxy=vx + vy, vx_vx=vx * vx)
    flags = ds._Dataset__state.unit_handler.comoving_flags
    assert flags["vx2"] is False
    assert flags["vxy"] is True
    assert flags["vx_vx"] is False


def test_write_preserves_flags(flagged_path, tmp_path):
    ds = oc.open(flagged_path).select(["fof_halo_com_vx", "fof_halo_com_vy"])
    vx = oc.col("fof_halo_com_vx")
    vy = oc.col("fof_halo_com_vy")
    ds = ds.with_new_columns(vx2=vx * 2, vy2=vy * 2)
    out = tmp_path / "out.hdf5"
    oc.write(out, ds)

    flags = __written_flags(out)
    assert flags["fof_halo_com_vx"] == False
    assert flags["vx2"] == False
    assert flags["fof_halo_com_vy"] is None
    assert flags["vy2"] is None

    reopened = oc.open(out)
    comoving = reopened.get_data()
    physical = reopened.with_units("physical").get_data()
    a = reopened.cosmology.scale_factor(reopened.redshift)
    assert np.array_equal(physical["vx2"].value, comoving["vx2"].value)
    assert np.allclose(physical["vy2"].value, comoving["vy2"].value * a)


def test_write_in_memory_quantity_is_not_comoving(step_path, tmp_path):
    ds = oc.open(step_path).select("fof_halo_com_vx")
    vx = oc.col("fof_halo_com_vx")
    ds = ds.with_new_columns(vx2=vx * 2, extra=np.ones(len(ds)) * u.km / u.s)
    out = tmp_path / "out.hdf5"
    oc.write(out, ds)
    flags = __written_flags(out)
    assert flags["extra"] == False
    assert flags["fof_halo_com_vx"] is None
    assert flags["vx2"] is None

    reopened = oc.open(out)
    comoving = reopened.get_data()
    physical = reopened.with_units("physical").get_data()
    a = reopened.cosmology.scale_factor(reopened.redshift)
    assert np.array_equal(physical["extra"].value, comoving["extra"].value)
    assert np.allclose(physical["vx2"].value, comoving["vx2"].value * a)
