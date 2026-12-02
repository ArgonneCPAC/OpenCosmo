"""Run with OPENCOSMO_DISABLE_MPI=1 mpiexec -n 4 pytest test/parallel_disabled"""

import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

MPI = pytest.importorskip("mpi4py.MPI")
parallel_assert = pytest.importorskip("pytest_mpi").parallel_assert

import opencosmo as oc
from opencosmo import mpi
from opencosmo.io import cache

COMM = MPI.COMM_WORLD

pytestmark = pytest.mark.skipif(
    not mpi.MPI_DISABLED or COMM.Get_size() < 2,
    reason="requires OPENCOSMO_DISABLE_MPI=1 and multiple ranks",
)


def all_equal(value) -> bool:
    values = COMM.allgather(value)
    return all(v == values[0] for v in values)


@pytest.fixture
def shared_cache_dir(monkeypatch):
    path = Path(tempfile.mkdtemp()) if COMM.Get_rank() == 0 else None
    path = COMM.bcast(path, root=0)
    monkeypatch.setattr(cache, "__user_cache_dir", lambda: path)
    monkeypatch.setattr(cache, "CACHE_DISABLED", False)
    yield path
    COMM.Barrier()
    if COMM.Get_rank() == 0:
        shutil.rmtree(path, ignore_errors=True)


@pytest.mark.parallel(nprocs=4)
def test_every_rank_opens_full_dataset(test_data):
    ds = oc.open(test_data.snapshot.primary.halo_properties)
    mass_sum = float(np.sum(ds.select("fof_halo_mass").get_data("numpy")))

    parallel_assert(mpi.get_comm_world() is None)
    parallel_assert(len(ds) > 0)
    parallel_assert(all_equal((len(ds), mass_sum)))


@pytest.mark.parallel(nprocs=4)
def test_every_rank_opens_full_collection(test_data):
    paths = test_data.snapshot.primary
    collection = oc.open(paths.halo_properties, paths.halo_profiles)
    n_halos = len(collection["halo_properties"])

    parallel_assert(n_halos > 0)
    parallel_assert(all_equal(n_halos))


@pytest.mark.parallel(nprocs=4)
def test_only_rank_zero_writes_layout_cache(test_data, shared_cache_dir, monkeypatch):
    path = test_data.snapshot.primary.halo_properties
    writes = []
    original = cache.write_layouts

    def recording_write(*args, **kwargs):
        writes.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(cache, "write_layouts", recording_write)
    oc.open(path)
    COMM.Barrier()

    expected = [True] + [False] * (COMM.Get_size() - 1)
    parallel_assert(COMM.allgather(bool(writes)) == expected)
    parallel_assert(path in cache.read_layouts_from_cache(shared_cache_dir, [path]))
