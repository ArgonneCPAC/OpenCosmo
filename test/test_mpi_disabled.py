"""
Serial tests for MPI-disabled mode (``OPENCOSMO_DISABLE_MPI``).

Multi-rank behaviour is covered in ``test/parallel_disabled``, which CI runs
under ``mpiexec`` with the variable set.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from opencosmo import mpi
from opencosmo.io import cache

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def no_launcher(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in mpi._LAUNCHER_RANK_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def mpi_disabled(no_launcher: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    no_launcher.setattr(mpi, "MPI_DISABLED", True)
    no_launcher.setattr(cache, "CACHE_DISABLED", False)
    return no_launcher


def test_launcher_rank_absent(no_launcher: pytest.MonkeyPatch) -> None:
    assert mpi.get_launcher_rank() is None


@pytest.mark.parametrize("name", mpi._LAUNCHER_RANK_ENV)
def test_launcher_rank_from_each_variable(
    no_launcher: pytest.MonkeyPatch, name: str
) -> None:
    no_launcher.setenv(name, "3")
    assert mpi.get_launcher_rank() == 3


def test_launcher_rank_skips_malformed(no_launcher: pytest.MonkeyPatch) -> None:
    no_launcher.setenv("PMI_RANK", "not-a-rank")
    no_launcher.setenv("SLURM_PROCID", "2")
    assert mpi.get_launcher_rank() == 2


def test_get_comm_world_none_when_disabled(mpi_disabled: pytest.MonkeyPatch) -> None:
    assert mpi.get_comm_world() is None
    assert not mpi.has_mpi()


@pytest.mark.parametrize(
    ("rank", "expected"), [(None, True), ("0", True), ("1", False), ("7", False)]
)
def test_only_launcher_rank_zero_writes_cache(
    mpi_disabled: pytest.MonkeyPatch, rank: str | None, expected: bool
) -> None:
    if rank is not None:
        mpi_disabled.setenv("PMI_RANK", rank)
    assert cache.should_write_cache() is expected


def test_cache_writes_unaffected_when_mpi_enabled(
    no_launcher: pytest.MonkeyPatch,
) -> None:
    no_launcher.setattr(mpi, "MPI_DISABLED", False)
    no_launcher.setattr(cache, "CACHE_DISABLED", False)
    no_launcher.setenv("PMI_RANK", "1")
    assert cache.should_write_cache()


def test_cache_layouts_skips_write_on_nonzero_rank(
    mpi_disabled: pytest.MonkeyPatch,
) -> None:
    mpi_disabled.setenv("PMI_RANK", "1")

    def fail(*args, **kwargs):
        raise AssertionError("non-zero rank must not write the layout cache")

    mpi_disabled.setattr(cache, "write_layouts", fail)
    cache.cache_layouts([object()])  # type: ignore[list-item]


def test_write_layouts_cleans_up_and_respects_umask(test_data, tmp_path: Path) -> None:
    from opencosmo.io.discover import discover_file

    path = test_data.snapshot.primary.halo_properties
    layout = discover_file(path)
    assert layout.error is None

    cache.write_layouts(tmp_path, [layout])

    assert not list(tmp_path.glob("*.tmp.*"))
    blobs = list(tmp_path.glob("*.json"))
    assert len(blobs) == 1

    umask = os.umask(0)
    os.umask(umask)
    assert blobs[0].stat().st_mode & 0o777 == 0o666 & ~umask

    assert path in cache.read_layouts_from_cache(tmp_path, [path])


@pytest.mark.parametrize(("value", "expected"), [("1", True), ("0", False)])
def test_env_var_sets_mode(value: str, expected: bool) -> None:
    code = (
        "from opencosmo import mpi\n"
        f"assert mpi.MPI_DISABLED is {expected}\n"
        "if mpi.MPI_DISABLED:\n"
        "    assert mpi.get_comm_world() is None\n"
    )
    env = {**os.environ, mpi.MPI_DISABLED_ENV: value}
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
