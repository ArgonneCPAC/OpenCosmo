from __future__ import annotations

import numpy as np
import opencosmo as oc
import pytest
from mpi4py import MPI
from pytest_mpi.parallel_assert import parallel_assert


@pytest.mark.parallel(nprocs=4)
def test_write_power_spectrum(test_data, per_test_dir):
    """Every rank holds the full spectrum, so each column is written once."""
    path = per_test_dir / "power_spectrum.hdf5"
    original = oc.open(test_data.power_spectrum.hydro)
    oc.write(path, original)
    MPI.COMM_WORLD.Barrier()

    written = oc.open(path)
    expected = original.get_data()
    actual = written.get_data()

    parallel_assert(np.array_equal(written.steps, original.steps))
    parallel_assert(written.components == original.components)
    parallel_assert(np.array_equal(written.k, original.k))
    parallel_assert(actual.colnames == expected.colnames)
    parallel_assert(
        all(np.array_equal(actual[name], expected[name]) for name in expected.colnames)
    )
