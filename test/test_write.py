import astropy.units as u
import numpy as np
import opencosmo as oc
import pytest
from opencosmo import col, write
from opencosmo.header import read_header, write_header
from opencosmo.io.discover import discover_file
from opencosmo.io.io import open_state


@pytest.fixture
def cosmology_resource_path(test_data):
    return test_data.snapshot.header


@pytest.fixture
def halo_properties_path(test_data):
    return test_data.snapshot.primary.halo_properties


@pytest.fixture
def galaxy_properties_path(test_data):
    return test_data.snapshot.primary.galaxy_properties


def test_write_header(test_data, tmp_path):
    header = read_header(test_data.snapshot.primary.galaxy_properties)
    new_path = tmp_path / "header.hdf5"
    write_header(new_path, header)

    new_header = read_header(new_path)
    assert header.simulation == new_header.simulation


def test_write_dataset(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path)
    new_path = tmp_path / "haloproperties.hdf5"
    write(new_path, ds)

    new_ds = oc.open(new_path)
    assert all(ds.get_data() == new_ds.get_data())


def test_write_evaluate_to_dataset_round_trip(halo_properties_path, tmp_path):
    source = oc.open(halo_properties_path).take(4, at="start")
    row_number = iter(range(4))

    def summarize(fof_halo_mass):
        length = next(row_number) + 1
        return {
            "mass": np.repeat(fof_halo_mass, length),
            "rank": np.arange(length, dtype=np.int64),
        }

    evaluated = source.evaluate_to_dataset(summarize)
    output_path = tmp_path / "evaluated.hdf5"
    write(output_path, evaluated)
    reopened = oc.open(output_path)

    expected = evaluated.get_data()
    actual = reopened.get_data()
    assert reopened.header == source.header
    assert set(actual.colnames) == {"mass", "rank"}
    assert actual["mass"].unit == expected["mass"].unit
    np.testing.assert_array_equal(actual["mass"], expected["mass"])
    np.testing.assert_array_equal(actual["rank"], expected["rank"])


def test_write_evaluate_to_dataset_resets_conversions_and_preserves_base(
    halo_properties_path, tmp_path
):
    source = oc.open(halo_properties_path).take(4, at="start")
    converted = source.with_units(conversions={u.Mpc: u.km})

    def copy_position(fof_halo_center_x):
        return {"position": fof_halo_center_x}

    evaluated = converted.evaluate_to_dataset(copy_position, vectorize=True)
    output_path = tmp_path / "evaluated_converted.hdf5"
    write(output_path, evaluated)
    reopened = oc.open(output_path)

    assert evaluated.get_data().unit == u.km
    assert open_state(output_path).unit_handler.blanket_conversions == {}
    assert reopened.get_data().unit == u.Mpc

    expected_base = source.with_units("scalefree").get_data()["fof_halo_center_x"]
    reopened_base = reopened.with_units("scalefree").get_data()
    assert reopened_base.unit == expected_base.unit
    np.testing.assert_array_equal(reopened_base, expected_base)


def test_write_mints_fresh_persistent_dataset_uuid(halo_properties_path, tmp_path):
    """Test that writing mints a new on-disk dataset identity."""
    source = oc.open(halo_properties_path)
    output_path = tmp_path / "haloproperties.hdf5"
    write(output_path, source)

    reopened_state = open_state(output_path)
    output_group = discover_file(output_path).groups[0]

    assert reopened_state.uuid != open_state(halo_properties_path).uuid
    assert output_group.has_persistent_uuid
    assert reopened_state.uuid == output_group.uuid


def test_overwrite(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path)
    new_path = tmp_path / "haloproperties.hdf5"
    write(new_path, ds)
    with pytest.raises(FileExistsError):
        write(new_path, ds)
    write(new_path, ds, overwrite=True)

    new_ds = oc.open(new_path)
    assert all(ds.get_data() == new_ds.get_data())


def test_after_take_filter(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path).take(10000)
    ds = ds.filter(col("sod_halo_mass") > 0)
    filtered_data = ds.get_data()

    write(tmp_path / "haloproperties.hdf5", ds)
    new_ds = oc.open(tmp_path / "haloproperties.hdf5")
    assert np.all(filtered_data == new_ds.get_data())


def test_after_take(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path).take(10000)
    data = ds.get_data()
    write(tmp_path / "haloproperties.hdf5", ds)

    new_ds = oc.open(tmp_path / "haloproperties.hdf5")
    assert all(data == new_ds.get_data())


def test_after_filter(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path)
    data = ds.get_data()
    ds = ds.filter(col("sod_halo_mass") > 0)
    filtered_data = ds.get_data()
    assert len(data) > len(filtered_data)

    write(tmp_path / "haloproperties.hdf5", ds)

    new_ds = oc.open(tmp_path / "haloproperties.hdf5")
    assert all(filtered_data == new_ds.get_data())


def test_after_unit_transform(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path)
    ds = ds.with_units("scalefree")

    # write should not change the data
    write(tmp_path / "haloproperties.hdf5", ds)

    ds = oc.open(halo_properties_path)
    new_ds = oc.open(tmp_path / "haloproperties.hdf5")
    assert all(ds.get_data() == new_ds.get_data())


def test_after_sort_drop(halo_properties_path, tmp_path):
    ds = oc.open(halo_properties_path).sort_by("fof_halo_mass").drop("fof_halo_*")

    # write should not change the data
    write(tmp_path / "haloproperties.hdf5", ds)

    new_ds = oc.open(tmp_path / "haloproperties.hdf5")
    ds = oc.open(halo_properties_path).drop("fof_halo_*")

    data = ds.get_data()
    new_data = new_ds.get_data()

    for name, d in data.items():
        assert np.all(d == new_data[name])

    assert "fof_halo_mass" not in new_ds.columns


def test_after_unordered_take_rows(halo_properties_path, tmp_path, monkeypatch):
    import opencosmo.io.writer as writer_module

    planned_reads = []
    read_with_plan = writer_module.read_with_plan

    def recording_read_with_plan(data, plan):
        planned_reads.append(plan.length)
        return read_with_plan(data, plan)

    monkeypatch.setattr(writer_module, "read_with_plan", recording_read_with_plan)

    ds = oc.open(halo_properties_path)
    rows = np.random.default_rng(0).permutation(len(ds))[:5000]
    taken = ds.take_rows(rows).with_new_columns(
        double_mass=col("fof_halo_mass") * 2, taken_position=np.arange(len(rows))
    )
    write(tmp_path / "haloproperties.hdf5", taken)

    # Rows are written in ascending raw order, whatever order they were taken in
    expected = (
        ds.take_rows(np.sort(rows))
        .with_new_columns(double_mass=col("fof_halo_mass") * 2)
        .get_data()
    )
    actual = oc.open(tmp_path / "haloproperties.hdf5").get_data()
    for name in expected.colnames:
        np.testing.assert_array_equal(actual[name], expected[name])
    # take_rows keeps the dataset's row order, so new columns line up with it
    np.testing.assert_array_equal(actual["taken_position"], np.arange(len(rows)))
    # Raw columns were read through plans built for the canonical index
    assert planned_reads and set(planned_reads) == {len(rows)}


def test_log_is_a_header_child(halo_properties_path, tmp_path):
    import h5py

    path = tmp_path / "logged.hdf5"
    write(path, oc.open(halo_properties_path).take(5, at="start"))

    with h5py.File(path) as file:
        assert "header/log/entries" in file
        assert "log" not in file["header/file"]
    assert "log" not in type(oc.open(path).header.file).model_fields


def test_log_records_take_rows_without_rows(halo_properties_path, tmp_path):
    import h5py

    path = tmp_path / "rows.hdf5"
    ds = oc.open(halo_properties_path)
    rows = np.arange(0, len(ds), 2, dtype=np.int64)
    write(path, ds.take_rows(rows))

    log = oc.open(path).header.log
    assert log is not None
    assert [entry.kind for entry in log] == ["take_rows_record"]
    assert log[0].n_rows == len(rows)
    with h5py.File(path) as file:
        assert file["header/log/entries"][0].nbytes < 100


def test_log_round_trips_unreplayable_entries(halo_properties_path, tmp_path):
    first = tmp_path / "first.hdf5"
    second = tmp_path / "second.hdf5"

    def doubled_mass(fof_halo_mass):
        return fof_halo_mass * 2

    ds = oc.open(halo_properties_path).take(5, at="start")
    ds = ds.evaluate(doubled_mass, insert=True)
    ds = ds.with_new_columns(arr=np.arange(5))
    write(first, ds)

    reopened = oc.open(first)
    write(second, reopened.take(2, at="start"))

    log = oc.open(second).header.log
    assert log is not None
    assert [entry.kind for entry in log] == [
        "take",
        "evaluate",
        "with_data_columns",
        "take",
    ]
