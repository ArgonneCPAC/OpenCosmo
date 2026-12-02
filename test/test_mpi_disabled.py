import pytest
from opencosmo import mpi
from opencosmo.io import cache


@pytest.mark.parametrize(
    ("rank", "expected"), [(None, True), ("0", True), ("1", False)]
)
def test_only_launcher_rank_zero_writes_cache(monkeypatch, rank, expected):
    for name in mpi._LAUNCHER_RANK_ENV:
        monkeypatch.delenv(name, raising=False)
    if rank is not None:
        monkeypatch.setenv("PMI_RANK", rank)
    monkeypatch.setattr(mpi, "MPI_DISABLED", True)
    monkeypatch.setattr(cache, "CACHE_DISABLED", False)

    assert mpi.get_launcher_rank() == (None if rank is None else int(rank))
    assert cache.should_write_cache() is expected
