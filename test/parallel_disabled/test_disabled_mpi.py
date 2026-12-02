"""
Multi-rank tests for MPI-disabled mode.

Run with the mode switched on, e.g.::

    OPENCOSMO_DISABLE_MPI=1 mpiexec -n 4 pytest test/parallel_disabled

Every rank should behave as though it is the only rank. The tests use mpi4py
directly only to compare results across ranks; opencosmo itself must not.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

MPI = pytest.importorskip("mpi4py.MPI")

import opencosmo as oc
from opencosmo import mpi
from opencosmo.io import cache

COMM = MPI.COMM_WORLD

pytestmark = [
    pytest.mark.skipif(
        not mpi.MPI_DISABLED, reason=f"requires {mpi.MPI_DISABLED_ENV}=1"
    ),
    pytest.mark.skipif(COMM.Get_size() < 2, reason="requires multiple ranks"),
]


def all_equal(value) -> bool:
    values = COMM.allgather(value)
    return all(v == values[0] for v in values)


def assert_all_ranks(condition: bool, message: str = "") -> None:
    # Fail on every rank if any rank fails, so a failure can't strand the
    # others in the next collective.
    ok = COMM.allreduce(bool(condition), op=MPI.LAND)
    assert ok, f"rank {COMM.Get_rank()}: {message}"


@pytest.fixture
def shared_cache_dir(monkeypatch: pytest.MonkeyPatch):
    """A fresh user-cache directory shared by every rank."""
    path = Path(tempfile.mkdtemp()) if COMM.Get_rank() == 0 else None
    path = COMM.bcast(path, root=0)
    monkeypatch.setattr(cache, "__user_cache_dir", lambda: path)
    monkeypatch.setattr(cache, "CACHE_DISABLED", False)
    try:
        yield path
    finally:
        COMM.Barrier()
        if COMM.Get_rank() == 0:
            shutil.rmtree(path, ignore_errors=True)


@pytest.mark.parallel(nprocs=4)
def test_library_sees_no_communicator():
    assert_all_ranks(mpi.get_comm_world() is None)
    assert_all_ranks(not mpi.has_mpi())


@pytest.mark.parallel(nprocs=4)
def test_launcher_rank_matches_world_rank():
    # CI's launcher must expose the rank, or cache writes are not gated.
    assert_all_ranks(
        mpi.get_launcher_rank() == COMM.Get_rank(),
        f"launcher rank {mpi.get_launcher_rank()}",
    )


@pytest.mark.parallel(nprocs=4)
def test_every_rank_opens_full_dataset(test_data):
    ds = oc.open(test_data.snapshot.primary.halo_properties)
    mass = ds.select("fof_halo_mass").get_data("numpy")

    assert_all_ranks(len(ds) > 0)
    assert_all_ranks(all_equal(len(ds)), "ranks opened different row counts")
    assert_all_ranks(all_equal(float(np.sum(mass))), "ranks saw different data")


@pytest.mark.parallel(nprocs=4)
def test_take_is_local(test_data):
    ds = oc.open(test_data.snapshot.primary.halo_properties)
    taken = ds.take_range(0, 10)
    mass = taken.select("fof_halo_mass").get_data("numpy")
    expected = ds.select("fof_halo_mass").get_data("numpy")[:10]

    assert_all_ranks(len(taken) == 10)
    assert_all_ranks(bool(np.all(mass == expected)))


@pytest.mark.parallel(nprocs=4)
def test_every_rank_opens_full_lightcone(test_data):
    lc = oc.open(
        test_data.lightcone.step(600).halo_properties,
        test_data.lightcone.step(601).halo_properties,
    )
    assert_all_ranks(len(lc) > 0)
    assert_all_ranks(all_equal(len(lc)), "ranks opened different lightcones")


@pytest.mark.parallel(nprocs=4)
def test_every_rank_opens_full_structure_collection(test_data):
    paths = test_data.snapshot.primary
    collection = oc.open(paths.halo_properties, paths.halo_profiles)
    n_halos = len(collection["halo_properties"])

    assert_all_ranks(isinstance(collection, oc.StructureCollection))
    assert_all_ranks(n_halos > 0)
    assert_all_ranks(all_equal(n_halos))


@pytest.mark.parallel(nprocs=4)
def test_only_rank_zero_writes_layout_cache(
    test_data, shared_cache_dir: Path, monkeypatch: pytest.MonkeyPatch
):
    path = test_data.snapshot.primary.halo_properties
    writes: list[int] = []
    original = cache.write_layouts

    def recording_write(cache_dir, layouts, root=None):
        writes.append(len(layouts))
        return original(cache_dir, layouts, root)

    monkeypatch.setattr(cache, "write_layouts", recording_write)

    oc.open(path)
    COMM.Barrier()

    wrote = COMM.allgather(bool(writes))
    assert_all_ranks(wrote == [True] + [False] * (COMM.Get_size() - 1), str(wrote))
    assert_all_ranks(not list(shared_cache_dir.glob("*.tmp.*")))
    assert_all_ranks(path in cache.read_layouts_from_cache(shared_cache_dir, [path]))

    # A second open is served from the cache on every rank.
    ds = oc.open(path)
    assert_all_ranks(len(ds) > 0)
