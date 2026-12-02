from __future__ import annotations

from typing import TYPE_CHECKING

import astropy.units as u
import healpy as hp
import numpy as np
import opencosmo as oc
import pytest
from astropy.coordinates import SkyCoord
from mpi4py import MPI
from pytest_mpi.parallel_assert import parallel_assert

if TYPE_CHECKING:
    from pathlib import Path

    from astropy.io import fits
    from opencosmo import Lightcone

CUTOUT_SIZE = 5 * u.arcmin
CUTOUT_NPIX = 16
SMALL_NSIDE = 128


@pytest.fixture
def lightcone_paths(test_data) -> list[Path]:
    return [
        test_data.lightcone.step(600).halo_properties,
        test_data.lightcone.step(601).halo_properties,
    ]


def __gather_coordinates(lightcone: Lightcone) -> np.ndarray:
    data = lightcone.select("ra", "dec").get_data("numpy")
    coordinates = np.column_stack([data["ra"], data["dec"]])
    return np.concatenate(MPI.COMM_WORLD.allgather(coordinates))


def __has_nan(cutout: fits.HDUList) -> bool:
    return any(np.isnan(hdu.data).any() for hdu in cutout[1:])


def __edge_rows(lightcone: Lightcone, partition: np.ndarray, nside: int) -> np.ndarray:
    """Up to 8 rows whose cutout reaches outside this rank's map partition.

    Probes the center and eight points on the cutout boundary for every row at
    once, rather than computing each cutout's full pixel set.
    """
    data = lightcone.select("ra", "dec").get_data("numpy")
    centers = SkyCoord(ra=data["ra"] * u.deg, dec=data["dec"] * u.deg)
    in_partition = np.isin(
        hp.ang2pix(nside, data["ra"], data["dec"], nest=True, lonlat=True), partition
    )
    reaches_out = np.zeros(len(centers), dtype=bool)
    for angle in np.arange(0, 360, 45) * u.deg:
        probe = centers.directional_offset_by(angle, CUTOUT_SIZE / 2)
        pixels = hp.ang2pix(nside, probe.ra.deg, probe.dec.deg, nest=True, lonlat=True)
        reaches_out |= ~np.isin(pixels, partition)
    return np.flatnonzero(in_partition & reaches_out)[:8].astype(np.int64)


def __write_small_map(map_path: Path, out: Path, last_quarter: bool) -> Path:
    """Write a downgraded (nside 128) copy of the map to keep writes cheap.

    With ``last_quarter`` only the last rank's partition is kept, which gives a
    partial-sky map covering the last quarter of the pixels.
    """
    comm = MPI.COMM_WORLD
    full_path = out / "small_map.hdf5"
    healpix_map = oc.open(map_path).select("ksz")
    oc.write(full_path, healpix_map.with_resolution(SMALL_NSIDE))
    if not last_quarter:
        return full_path

    small_map = oc.open(full_path)
    keep = comm.Get_rank() == comm.Get_size() - 1
    rows = np.arange(len(small_map) if keep else 0, dtype=np.int64)
    quarter_path = out / "quarter_map.hdf5"
    oc.write(quarter_path, small_map.take_rows(rows))
    return quarter_path


@pytest.mark.parallel(nprocs=4)
@pytest.mark.parametrize("mpi_mode", ["spatial", "redshift"])
def test_companion_map_is_replicated(lightcone_paths, test_data, mpi_mode):
    """Catalog rows are partitioned while the companion map is whole on every rank."""
    comm = MPI.COMM_WORLD
    lightcone = oc.open(*lightcone_paths, test_data.healpix_map, mpi_mode=mpi_mode)
    standalone_map = oc.open(test_data.healpix_map)
    total_rows = comm.allreduce(sum(len(oc.open(path)) for path in lightcone_paths))

    assert lightcone.map is not None
    npix = hp.nside2npix(lightcone.map.nside)
    parallel_assert(comm.allreduce(len(lightcone)) == total_rows)
    parallel_assert(lightcone.map.full_sky)
    parallel_assert(len(lightcone.map) == npix)
    # A map opened on its own is still partitioned.
    parallel_assert(len(standalone_map) < npix)
    parallel_assert(comm.allreduce(len(standalone_map)) == npix)


@pytest.mark.parallel(nprocs=4)
def test_cutouts_across_partition_edges(lightcone_paths, test_data):
    """Cutouts that need pixels from another rank's map partition are complete.

    The test map has no missing pixels, so any NaN means the cutout sampled a
    pixel this rank does not hold. The standalone, partitioned map is used as
    a control: it must produce NaNs for the same centers.
    """
    lightcone = oc.open(*lightcone_paths, test_data.healpix_map)
    standalone_map = oc.open(test_data.healpix_map)
    rows = __edge_rows(lightcone, standalone_map.pixels, standalone_map.nside)
    lightcone = lightcone.take_rows(rows)

    results = list(lightcone.cutouts(angular_size=CUTOUT_SIZE, npix=CUTOUT_NPIX))
    centers = SkyCoord(
        ra=[row["ra"] for row, _ in results], dec=[row["dec"] for row, _ in results]
    )
    control = list(standalone_map.cutouts(centers, CUTOUT_SIZE, npix=CUTOUT_NPIX))

    parallel_assert(len(rows) > 0)
    parallel_assert(len(results) == len(rows))
    parallel_assert(not any(__has_nan(cutout) for _, cutout in results))
    parallel_assert(all(__has_nan(cutout) for cutout in control))


@pytest.mark.parallel(nprocs=4)
def test_write_bound_lightcone_with_map(lightcone_paths, test_data, per_test_dir):
    """A bounded companion map is written once rather than once per rank."""
    lightcone = oc.open(*lightcone_paths, test_data.healpix_map)
    region = oc.make_cone(SkyCoord(ra=45 * u.deg, dec=10 * u.deg), 1 * u.deg)
    lightcone = lightcone.bound(region).select("ra", "dec", "ksz")
    assert lightcone.map is not None
    expected_pixels = np.sort(lightcone.map.pixels)
    expected_rows = len(__gather_coordinates(lightcone))

    path = per_test_dir / "lightcone.hdf5"
    oc.write(path, lightcone)
    written = oc.open(path)

    assert written.map is not None
    parallel_assert(np.array_equal(np.sort(written.map.pixels), expected_pixels))
    parallel_assert(not written.map.full_sky)
    parallel_assert(len(__gather_coordinates(written)) == expected_rows)


@pytest.mark.parallel(nprocs=4)
def test_write_full_sky_lightcone_with_map(lightcone_paths, test_data, per_test_dir):
    """A full-sky companion map is written with full-sky metadata.

    Summing the replicated map's pixel count across ranks would give
    n_ranks * npix and write ``full_sky=False`` with a ``region_pixels`` array
    listing every pixel, which makes reopening a full-resolution map slow.
    """
    import h5py
    import hdf5plugin  # noqa: F401  # registers the compression filters h5py needs

    map_path = __write_small_map(test_data.healpix_map, per_test_dir, False)
    lightcone = oc.open(*lightcone_paths, map_path).select("ra", "dec", "ksz")
    path = per_test_dir / "lightcone.hdf5"
    oc.write(path, lightcone)

    with h5py.File(path) as f:
        group = f["healpix_maps/header"]
        full_sky = bool(group["map_params"].attrs["full_sky"])
        has_region_pixels = "region_pixels" in group["file"]
    parallel_assert(full_sky)
    parallel_assert(not has_region_pixels)


@pytest.mark.parallel(nprocs=4)
def test_write_partial_sky_lightcone_with_map(lightcone_paths, test_data, per_test_dir):
    """A partial-sky companion map round-trips with its pixel coverage.

    For a map covering 1/n_ranks of the sky, a cross-rank sum of the replicated
    pixel count would equal npix and mark the map as full sky without
    ``region_pixels``, producing a file that cannot be reopened.
    """
    quarter_path = __write_small_map(test_data.healpix_map, per_test_dir, True)
    lightcone = oc.open(*lightcone_paths, quarter_path).select("ra", "dec", "ksz")
    assert lightcone.map is not None
    expected_pixels = np.sort(lightcone.map.pixels)

    path = per_test_dir / "lightcone.hdf5"
    oc.write(path, lightcone)
    written = oc.open(path)

    assert written.map is not None
    parallel_assert(np.array_equal(np.sort(written.map.pixels), expected_pixels))


@pytest.mark.parallel(nprocs=4)
def test_write_companion_map_directly(lightcone_paths, test_data, per_test_dir):
    """Writing ``lightcone.map`` on its own writes each pixel once."""
    import h5py
    import hdf5plugin  # noqa: F401  # registers the compression filters h5py needs

    map_path = __write_small_map(test_data.healpix_map, per_test_dir, False)
    lightcone = oc.open(*lightcone_paths, map_path)
    assert lightcone.map is not None
    npix = hp.nside2npix(lightcone.map.nside)

    path = per_test_dir / "companion_map.hdf5"
    oc.write(path, lightcone.map)

    with h5py.File(path) as f:
        n_rows = f["data/ksz"].shape[0]
        full_sky = bool(f["header/map_params"].attrs["full_sky"])
    parallel_assert(n_rows == npix)
    parallel_assert(full_sky)


@pytest.mark.parallel(nprocs=4)
def test_companion_map_reductions_are_local(lightcone_paths, test_data, per_test_dir):
    """Reductions on a replicated map are not summed across ranks."""
    map_path = __write_small_map(test_data.healpix_map, per_test_dir, False)
    lightcone = oc.open(*lightcone_paths, map_path)
    assert lightcone.map is not None

    fraction = lightcone.map.with_new_columns(
        fraction=oc.col("ksz") / oc.col("ksz").sum()
    )
    _, data = fraction.get_data("raw")
    parallel_assert(np.isclose(np.sum(data["fraction"]), 1.0, rtol=1e-5))


@pytest.mark.parallel(nprocs=4)
def test_companion_map_stays_replicated(lightcone_paths, test_data, per_test_dir):
    """Transformations of a companion map keep it replicated."""
    map_path = __write_small_map(test_data.healpix_map, per_test_dir, False)
    lightcone = oc.open(*lightcone_paths, map_path)
    assert lightcone.map is not None
    region = oc.make_cone(SkyCoord(ra=45 * u.deg, dec=10 * u.deg), 5 * u.deg)
    expected = len(lightcone.map.bound(region).with_resolution(SMALL_NSIDE // 2))

    transformed = lightcone.bound(region).select("ksz").map
    assert transformed is not None
    transformed = transformed.with_resolution(SMALL_NSIDE // 2)

    path = per_test_dir / "transformed_map.hdf5"
    oc.write(path, transformed)
    written = oc.open(path)
    parallel_assert(MPI.COMM_WORLD.allreduce(len(written)) == expected)
