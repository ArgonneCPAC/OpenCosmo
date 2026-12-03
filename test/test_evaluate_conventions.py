from __future__ import annotations

import astropy.cosmology.units as cu
import astropy.units as u
import h5py
import numpy as np
import opencosmo as oc
import pytest

CONVENTIONS = ["scalefree", "comoving", "physical"]


@pytest.fixture
def halos(test_data):
    ds = oc.open(test_data.snapshot.primary.halo_properties)
    return (
        ds.filter(oc.col("sod_halo_R500c") > 0)
        .take(100, at="start")
        .select(["sod_halo_R500c", "fof_halo_mass"])
    )


@pytest.fixture
def lightcone(test_data):
    return oc.open(
        test_data.lightcone.step(600).halo_properties,
        test_data.lightcone.step(601).halo_properties,
    ).filter(oc.col("sod_halo_R500c") > 0)


def log_mass(fof_halo_mass):
    return np.log10(fof_halo_mass.value)


def r500_kpc(sod_halo_R500c):
    return sod_halo_R500c * 1000


def double_r500(sod_halo_R500c):
    return sod_halo_R500c * 2


def __add_columns(ds):
    ds = ds.evaluate(log_mass, vectorize=True)
    ds = ds.evaluate(r500_kpc, vectorize=True, format="numpy")
    return ds.evaluate(double_r500, vectorize=True)


@pytest.mark.parametrize("convention", CONVENTIONS)
@pytest.mark.parametrize("warm_cache", [False, True])
def test_written_values_match_query(halos, tmp_path, convention, warm_cache):
    ds = __add_columns(halos.with_units(convention))
    expected = ds.get_data()
    to_write = ds if warm_cache else __add_columns(halos.with_units(convention))

    oc.write(tmp_path / "out.hdf5", to_write)
    written = oc.open(tmp_path / "out.hdf5").with_units(convention).get_data()

    for name in ["log_mass", "r500_kpc", "double_r500"]:
        assert np.allclose(np.asarray(written[name]), np.asarray(expected[name]))
    assert written["double_r500"].unit == expected["double_r500"].unit


def test_comoving_column_converts_only_towards_physical(halos):
    ds = __add_columns(halos.with_units("comoving"))
    comoving = ds.get_data()
    scalefree = ds.with_units("scalefree").get_data()
    physical = ds.with_units("physical").get_data()
    a = halos.cosmology.scale_factor(halos.redshift)

    assert scalefree["double_r500"].unit == u.Mpc
    assert np.allclose(scalefree["double_r500"], comoving["double_r500"])
    assert np.allclose(physical["double_r500"], comoving["double_r500"] * a)
    for name in ["log_mass", "r500_kpc"]:
        assert np.allclose(scalefree[name], comoving[name])
        assert np.allclose(physical[name], comoving[name])


def test_scalefree_column_carries_littleh(halos):
    ds = __add_columns(halos.with_units("scalefree"))
    scalefree = ds.get_data()["double_r500"]
    comoving = ds.with_units("comoving").get_data()["double_r500"]
    h = halos.cosmology.h

    assert scalefree.unit == u.Mpc / cu.littleh
    assert np.allclose(comoving.value, scalefree.value / h)


def test_physical_column_never_changes(halos, tmp_path):
    def r500_physical_kpc(sod_halo_R500c):
        return sod_halo_R500c.to(u.kpc)

    ds = halos.with_units("physical").evaluate(r500_physical_kpc, vectorize=True)
    expected = ds.get_data()["r500_physical_kpc"]
    for convention in CONVENTIONS:
        values = ds.with_units(convention).get_data()["r500_physical_kpc"]
        assert values.unit == u.kpc
        assert np.allclose(values, expected)

    oc.write(tmp_path / "out.hdf5", ds)
    with h5py.File(tmp_path / "out.hdf5") as file:
        assert not file["data/r500_physical_kpc"].attrs["is_comoving"]
    written = oc.open(tmp_path / "out.hdf5").get_data()["r500_physical_kpc"]
    assert np.allclose(written, expected)


def test_mixed_comoving_inputs_warn(halos):
    def r500_physical(sod_halo_R500c):
        return sod_halo_R500c * 1

    ds = (
        halos.with_units("physical")
        .evaluate(r500_physical, vectorize=True)
        .with_units("comoving")
    )

    def mixed(sod_halo_R500c, r500_physical):
        return sod_halo_R500c + r500_physical

    with pytest.warns(UserWarning, match="mix comoving and non-comoving"):
        ds = ds.evaluate(mixed, vectorize=True)

    comoving = ds.get_data()["mixed"]
    physical = ds.with_units("physical").get_data()["mixed"]
    a = halos.cosmology.scale_factor(halos.redshift)
    assert np.allclose(physical, comoving * a)


def test_lightcone_written_values_match_query(lightcone, tmp_path):
    def log_r500(sod_halo_R500c):
        return np.log10(sod_halo_R500c.value)

    ds = lightcone.with_units("physical").evaluate(log_r500, vectorize=True)
    oc.write(tmp_path / "lightcone.hdf5", ds)
    expected = ds.select("log_r500").get_data()
    written = oc.open(tmp_path / "lightcone.hdf5").select("log_r500").get_data()

    assert np.allclose(np.sort(np.asarray(written)), np.sort(np.asarray(expected)))


def log_r500(sod_halo_R500c):
    return np.log10(sod_halo_R500c.value)


@pytest.mark.parametrize("warm_cache", [False, True])
def test_conversions_at_definition_are_pinned(halos, tmp_path, warm_cache):
    converted = halos.with_units(sod_halo_R500c=u.kpc)
    ds = converted.evaluate(log_r500, vectorize=True)
    if warm_cache:
        ds.get_data()
    oc.write(tmp_path / "out.hdf5", ds)
    expected = np.log10(converted.get_data()["sod_halo_R500c"].value)

    assert np.allclose(ds.get_data()["log_r500"], expected)
    assert np.allclose(
        ds.with_units(sod_halo_R500c=u.Mpc).get_data()["log_r500"], expected
    )
    written = oc.open(tmp_path / "out.hdf5").get_data()["log_r500"]
    assert np.allclose(written, expected)


@pytest.mark.parametrize("warm_input", [False, True])
def test_later_conversions_do_not_change_values(halos, warm_input):
    ds = halos.evaluate(log_r500, vectorize=True)
    expected = ds.get_data()["log_r500"]
    converted = ds.with_units(sod_halo_R500c=u.kpc)
    if warm_input:
        converted.select("sod_halo_R500c").get_data()

    assert np.allclose(converted.get_data()["log_r500"], expected)
