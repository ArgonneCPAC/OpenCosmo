"""Layout-cache handling of HEALPix ``region_pixels`` (issue #382).

The cache blob must not carry the pixels of a partial-sky map. They are read
back from the source HDF5 file instead, and a cache hit must be
indistinguishable from a fresh discovery. All fixtures here are small synthetic
files built from a real map header.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import os
from typing import TYPE_CHECKING

import h5py
import healpy as hp
import numpy as np
import opencosmo as oc
import pytest
from opencosmo.header import read_header
from opencosmo.io.cache import (
    get_cached_layouts,
    get_directory_write_cache_dir,
    populate_directory_cache,
)
from opencosmo.io.discover import (
    FileLayout,
    decode_file_layout_blob,
    discover_all,
    discover_file,
    encode_file_layout_blob,
)
from opencosmo.spatial.region import HealpixRegion
from opencosmo.uuid import get_path_uuid

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from conftest import TestDataPaths
    from opencosmo.header import OpenCosmoHeader

NSIDE = 64
N_PIXELS = 20_000


@pytest.fixture(scope="module")
def map_header(test_data: TestDataPaths) -> OpenCosmoHeader:
    return read_header(test_data.healpix_map)


def _partial_header(
    base: OpenCosmoHeader, pixels: np.ndarray, nside: int = NSIDE
) -> OpenCosmoHeader:
    return base.with_region(HealpixRegion(np.sort(pixels), nside)).with_parameters(
        {"map_params/nside": nside, "map_params/full_sky": False}
    )


def _random_pixels(seed: int = 0, n: int = N_PIXELS, nside: int = NSIDE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(hp.nside2npix(nside), n, replace=False)).astype(np.int64)


def _write_data(group: h5py.Group, n_rows: int) -> None:
    data = group.create_group("data")
    data["tsz"] = np.arange(n_rows, dtype=np.float64)
    data["ksz"] = -np.arange(n_rows, dtype=np.float64)


def _write_map(
    path: Path,
    header: OpenCosmoHeader,
    *,
    stored_pixels: np.ndarray | None = None,
    as_attribute: bool = False,
) -> Path:
    """
    Write a partial-sky map file. ``stored_pixels`` overrides what is placed in
    ``header/file/region_pixels`` (in order), and ``as_attribute`` stores them as
    an HDF5 attribute rather than a dataset.
    """
    with h5py.File(path, "w") as f:
        header.write(f)
        if stored_pixels is not None or as_attribute:
            pixels = (
                stored_pixels
                if stored_pixels is not None
                else np.array(sorted(header.file.region.pixels))  # ty: ignore[possibly-missing-attribute]
            )
            file_group = f["header/file"]
            del file_group["region_pixels"]
            if as_attribute:
                file_group.attrs["region_pixels"] = pixels
            else:
                file_group["region_pixels"] = pixels
        n_rows = len(header.file.region.pixels)  # ty: ignore[possibly-missing-attribute]
        _write_data(f, n_rows)
    return path


@pytest.fixture
def make_map_file(
    tmp_path: Path, map_header: OpenCosmoHeader
) -> Callable[..., tuple[Path, np.ndarray]]:
    def _make(
        name: str = "map.hdf5",
        *,
        seed: int = 0,
        stored_order: str = "sorted",
        dtype: str = "int64",
        as_attribute: bool = False,
        n_pixels: int = N_PIXELS,
    ) -> tuple[Path, np.ndarray]:
        pixels = _random_pixels(seed, n=n_pixels)
        header = _partial_header(map_header, pixels)
        stored = pixels.copy()
        if stored_order == "shuffled":
            np.random.default_rng(seed + 1).shuffle(stored)
        elif stored_order == "reversed":
            stored = stored[::-1].copy()
        path = _write_map(
            tmp_path / name,
            header,
            stored_pixels=stored.astype(dtype),
            as_attribute=as_attribute,
        )
        return path, pixels

    return _make


def _assert_layouts_equal(left: FileLayout, right: FileLayout) -> None:
    assert left.path == right.path
    assert left.error == right.error
    assert left.maps == right.maps
    assert len(left.groups) == len(right.groups)
    for lg, rg in zip(left.groups, right.groups, strict=True):
        assert dataclasses.replace(lg, header=rg.header) == rg
        assert lg.header == rg.header
        assert lg.header.to_dict() == rg.header.to_dict()
        assert lg.header.file.region == rg.header.file.region


def _blob_file(path: Path) -> Path:
    cache_dir = get_directory_write_cache_dir(path.parent)
    return cache_dir / f"{get_path_uuid(path)}.json"


def _fail_discover(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(p: Path):
        raise AssertionError(f"walked {p}")

    monkeypatch.setattr("opencosmo.io.discover.discover_file", _boom)


def _assert_no_pixels_in_blob(blob: dict) -> None:
    for group in blob["groups"]:
        assert "region_pixels" not in group["header"]["file"]
    assert "region_pixels" not in blob


def _decode(blob: dict, source: Path | None = None) -> FileLayout | None:
    """Decode a copy: header parsing pops region keys, which breaks the checksum."""
    return decode_file_layout_blob(copy.deepcopy(blob), source)


def _encode_roundtrip_blob(layout: FileLayout) -> dict:
    """The blob as it would be read back from the JSON file on disk."""
    return json.loads(json.dumps(encode_file_layout_blob(layout)))


# --------------------------------------------------------------------------- #
# The blob excludes the pixels
# --------------------------------------------------------------------------- #


def test_blob_excludes_region_pixels(make_map_file) -> None:
    path, pixels = make_map_file()
    layout = discover_file(path)
    assert layout.error is None
    assert len(layout.groups[0].header.file.region.pixels) == N_PIXELS

    blob = encode_file_layout_blob(layout)
    _assert_no_pixels_in_blob(blob)
    text = json.dumps(blob)
    assert json.dumps(pixels.tolist()) not in text
    assert json.dumps(pixels[:50].tolist())[1:-1] not in text
    # The remaining header (map params, simulation block, ...) is still there.
    assert len(text) < 50_000
    assert "region_nside" in text


def test_encode_does_not_serialize_pixels(make_map_file, monkeypatch) -> None:
    path, pixels = make_map_file()
    layout = discover_file(path)
    header = layout.groups[0].header
    assert header.to_dict()["file"]["region_pixels"] == pixels.tolist()

    def fail_sort(*args, **kwargs):
        raise AssertionError("pixel serializer was called")

    monkeypatch.setattr("opencosmo.spatial.models.np.sort", fail_sort)
    _assert_no_pixels_in_blob(encode_file_layout_blob(layout))


def test_discover_all_writes_blob_without_pixels(make_map_file) -> None:
    path, _ = make_map_file()
    assert discover_all([path], comm=None)[0].error is None

    blob_path = _blob_file(path)
    assert blob_path.exists()
    blob = json.loads(blob_path.read_text(encoding="utf-8"))
    _assert_no_pixels_in_blob(blob)
    assert blob_path.stat().st_size < 50_000
    assert "sha256" in blob


# --------------------------------------------------------------------------- #
# Cache hit == fresh discovery
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("stored_order", ["sorted", "shuffled", "reversed"])
@pytest.mark.parametrize("dtype", ["int64", "int32"])
def test_cache_hit_equals_fresh(
    make_map_file, monkeypatch: pytest.MonkeyPatch, stored_order: str, dtype: str
) -> None:
    path, pixels = make_map_file(stored_order=stored_order, dtype=dtype)
    fresh = discover_file(path)
    cold = discover_all([path], comm=None)[0]
    _assert_layouts_equal(cold, fresh)

    _fail_discover(monkeypatch)
    assert path in get_cached_layouts([path])
    warm = discover_all([path], comm=None)[0]

    _assert_layouts_equal(warm, fresh)
    region = warm.groups[0].header.file.region
    assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), pixels)
    assert region.nside == NSIDE


@pytest.mark.parametrize("stored_order", ["sorted", "shuffled"])
def test_open_cache_hit_preserves_partial_sky_pixel_order(
    make_map_file, monkeypatch: pytest.MonkeyPatch, stored_order: str
) -> None:
    path, pixels = make_map_file(stored_order=stored_order)

    fresh = oc.open(path)
    assert np.array_equal(fresh.pixels, pixels)

    _fail_discover(monkeypatch)
    assert path in get_cached_layouts([path])
    cached = oc.open(path)

    assert len(cached) == N_PIXELS
    assert np.array_equal(cached.pixels, fresh.pixels)
    assert np.array_equal(cached.pixels, pixels)
    assert cached.nside == fresh.nside == NSIDE
    # Values stay paired with their pixels, not just the pixel list.
    expected = np.arange(N_PIXELS, dtype=np.float64)
    tsz = cached.get_data("healsparse")["tsz"]
    assert np.array_equal(tsz.get_values_pix(pixels), expected)


def test_cache_hit_bounded_map_matches_fresh(
    make_map_file, monkeypatch: pytest.MonkeyPatch
) -> None:
    path, _ = make_map_file()
    region = oc.make_cone((0, 0), 20)
    fresh = oc.open(path).bound(region)

    _fail_discover(monkeypatch)
    cached = oc.open(path).bound(region)

    assert np.array_equal(cached.pixels, fresh.pixels)


# --------------------------------------------------------------------------- #
# Pixel sources: attributes, datasets, precedence
# --------------------------------------------------------------------------- #


def test_pixels_stored_as_attribute(make_map_file, monkeypatch) -> None:
    path, pixels = make_map_file(
        as_attribute=True, stored_order="shuffled", n_pixels=2_000
    )
    with h5py.File(path, "r") as f:
        assert "region_pixels" not in f["header/file"]
        assert "region_pixels" in f["header/file"].attrs

    fresh = discover_file(path)
    assert fresh.error is None
    discover_all([path], comm=None)

    _fail_discover(monkeypatch)
    cached = get_cached_layouts([path])
    assert path in cached
    _assert_layouts_equal(cached[path], fresh)
    region = cached[path].groups[0].header.file.region
    assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), pixels)


def test_dataset_takes_precedence_over_attribute(make_map_file, monkeypatch) -> None:
    path, pixels = make_map_file()
    with h5py.File(path, "a") as f:
        # A decoy attribute with the same name must not shadow the dataset, as
        # in read_header_attributes.
        f["header/file"].attrs["region_pixels"] = pixels[::-1][:10]
    os.utime(path, (1_700_000_000, 1_700_000_000))

    fresh = discover_file(path)
    assert fresh.error is None
    discover_all([path], comm=None)

    _fail_discover(monkeypatch)
    cached = get_cached_layouts([path])
    assert path in cached
    _assert_layouts_equal(cached[path], fresh)
    assert len(cached[path].groups[0].header.file.region.pixels) == N_PIXELS


# --------------------------------------------------------------------------- #
# Shared and scoped headers
# --------------------------------------------------------------------------- #


def test_shared_header_restored_for_every_group(
    tmp_path: Path, map_header: OpenCosmoHeader, monkeypatch
) -> None:
    pixels = _random_pixels(3)
    header = _partial_header(map_header, pixels)
    path = tmp_path / "shared.hdf5"
    with h5py.File(path, "w") as f:
        header.write(f)
        for name in ("a", "b"):
            _write_data(f.create_group(name), N_PIXELS)

    fresh = discover_file(path)
    assert fresh.error is None
    assert [g.header_path for g in fresh.groups] == ["/header", "/header"]

    discover_all([path], comm=None)
    _assert_no_pixels_in_blob(json.loads(_blob_file(path).read_text(encoding="utf-8")))

    reads = []
    original_getitem = h5py.Dataset.__getitem__

    def count_reads(dataset, key):
        if dataset.name == "/header/file/region_pixels":
            reads.append(dataset.name)
        return original_getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", count_reads)
    _fail_discover(monkeypatch)
    cached = get_cached_layouts([path])[path]
    assert reads == ["/header/file/region_pixels"]
    _assert_layouts_equal(cached, fresh)
    for group in cached.groups:
        region = group.header.file.region
        assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), pixels)


def test_scoped_headers_get_their_own_pixels(
    tmp_path: Path, map_header: OpenCosmoHeader, monkeypatch
) -> None:
    pixels_a = _random_pixels(4, n=5_000)
    pixels_b = _random_pixels(5, n=7_000)
    path = tmp_path / "scoped.hdf5"
    with h5py.File(path, "w") as f:
        for name, pixels in (("a", pixels_a), ("b", pixels_b)):
            group = f.create_group(name)
            _partial_header(map_header, pixels).write(group)
            _write_data(group, len(pixels))

    fresh = discover_file(path)
    assert fresh.error is None
    assert [g.header_path for g in fresh.groups] == ["/a/header", "/b/header"]

    discover_all([path], comm=None)
    _fail_discover(monkeypatch)
    cached = get_cached_layouts([path])[path]
    _assert_layouts_equal(cached, fresh)

    restored = {
        g.path: np.sort(np.fromiter(g.header.file.region.pixels, np.int64))
        for g in cached.groups
    }
    assert np.array_equal(restored["/a"], pixels_a)
    assert np.array_equal(restored["/b"], pixels_b)


# --------------------------------------------------------------------------- #
# Relative, relocatable shared caches
# --------------------------------------------------------------------------- #


def test_relative_cache_restores_pixels_after_move(
    tmp_path: Path, map_header: OpenCosmoHeader, monkeypatch
) -> None:
    root = tmp_path.resolve()
    data_dir = root / "original"
    data_dir.mkdir()
    pixels = _random_pixels(6)
    _write_map(data_dir / "map.hdf5", _partial_header(map_header, pixels))
    fresh = discover_file(data_dir / "map.hdf5")

    result = populate_directory_cache(data_dir, relative_path=True)
    for blob_path in result.cache_dir.glob("*.json"):
        _assert_no_pixels_in_blob(json.loads(blob_path.read_text(encoding="utf-8")))

    moved = root / "container" / "mnt" / "data"
    moved.parent.mkdir(parents=True)
    data_dir.rename(moved)
    new_path = moved / "map.hdf5"

    _fail_discover(monkeypatch)
    layouts = discover_all([new_path], comm=None)

    assert len(layouts) == 1
    assert layouts[0].error is None
    assert layouts[0].path == new_path
    # Pixels were read from the file at its new location, not the old one.
    region = layouts[0].groups[0].header.file.region
    assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), pixels)
    _assert_layouts_equal(layouts[0], dataclasses.replace(fresh, path=new_path))


def test_absolute_shared_cache_restores_pixels(
    tmp_path: Path, map_header: OpenCosmoHeader, monkeypatch
) -> None:
    data_dir = tmp_path.resolve() / "data"
    data_dir.mkdir()
    pixels = _random_pixels(7)
    path = _write_map(data_dir / "map.hdf5", _partial_header(map_header, pixels))
    fresh = discover_file(path)

    populate_directory_cache(data_dir)
    _fail_discover(monkeypatch)
    (layout,) = discover_all([path], comm=None)

    _assert_layouts_equal(layout, fresh)


# --------------------------------------------------------------------------- #
# Fallbacks when the source cannot supply the pixels
# --------------------------------------------------------------------------- #


def test_decode_without_source_path_uses_blob_path(make_map_file) -> None:
    path, pixels = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))

    layout = _decode(blob)

    assert layout is not None
    region = layout.groups[0].header.file.region
    assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), pixels)


def test_decode_prefers_explicit_source_path(
    make_map_file, tmp_path: Path, map_header: OpenCosmoHeader
) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))

    other_pixels = _random_pixels(8, n=1_000)
    other = _write_map(
        tmp_path / "other.hdf5", _partial_header(map_header, other_pixels)
    )

    layout = _decode(blob, other)

    assert layout is not None
    region = layout.groups[0].header.file.region
    assert np.array_equal(np.sort(np.fromiter(region.pixels, np.int64)), other_pixels)


def test_decode_is_miss_when_source_missing(make_map_file, tmp_path: Path) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    path.unlink()

    assert _decode(blob) is None
    assert _decode(blob, tmp_path / "nope.hdf5") is None


def test_decode_is_miss_when_source_has_no_pixels(
    make_map_file, tmp_path: Path
) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    with h5py.File(path, "a") as f:
        del f["header/file/region_pixels"]

    assert _decode(blob, path) is None


@pytest.mark.parametrize(
    "invalid_pixels",
    [np.array([1.5]), np.array([[1, 2]]), np.int64(1)],
    ids=["fractional", "two-dimensional", "scalar"],
)
def test_decode_rejects_invalid_pixel_data(make_map_file, invalid_pixels) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    with h5py.File(path, "a") as f:
        del f["header/file/region_pixels"]
        f["header/file/region_pixels"] = invalid_pixels

    assert _decode(blob, path) is None
    assert discover_file(path).error is not None


def test_decode_empty_pixels(make_map_file) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    with h5py.File(path, "a") as f:
        del f["header/file/region_pixels"]
        f["header/file/region_pixels"] = np.array([], dtype=np.int64)

    decoded = _decode(blob, path)
    assert decoded is not None
    assert decoded.groups[0].header.file.region.pixels == frozenset()
    _assert_layouts_equal(decoded, discover_file(path))


def test_decode_is_miss_when_source_has_no_header(
    make_map_file, tmp_path: Path
) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    other = tmp_path / "empty.hdf5"
    with h5py.File(other, "w") as f:
        f.create_group("data")

    assert _decode(blob, other) is None


def test_decode_is_miss_when_source_is_not_hdf5(make_map_file, tmp_path: Path) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    junk = tmp_path / "junk.hdf5"
    junk.write_text("not an hdf5 file")

    assert _decode(blob, junk) is None


def test_stale_cache_falls_back_when_source_loses_pixels(make_map_file) -> None:
    """A cache entry whose pixels can't be restored is a miss, not an error."""
    path, _ = make_map_file()
    discover_all([path], comm=None)
    assert path in get_cached_layouts([path])

    stat = path.stat()
    with h5py.File(path, "a") as f:
        del f["header/file/region_pixels"]
    # Keep the mtime so the entry still looks valid and only decoding can fail.
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    assert get_cached_layouts([path]) == {}
    (layout,) = discover_all([path], comm=None)
    _assert_layouts_equal(layout, discover_file(path))


def test_discover_all_after_source_deleted_does_not_raise(make_map_file) -> None:
    path, _ = make_map_file()
    discover_all([path], comm=None)
    path.unlink()

    assert get_cached_layouts([path]) == {}


# --------------------------------------------------------------------------- #
# Checksum
# --------------------------------------------------------------------------- #


def test_blob_sha256_valid_when_pixels_excluded(make_map_file) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))

    assert "sha256" in blob
    assert _decode(blob, path) is not None


def test_checksum_mismatch_rejected_for_healpix_blob(make_map_file) -> None:
    path, _ = make_map_file()
    blob = _encode_roundtrip_blob(discover_file(path))
    blob["groups"][0]["row_count"] += 1

    assert _decode(blob, path) is None


def test_checksum_mismatch_on_disk_blob_is_miss(make_map_file) -> None:
    path, _ = make_map_file()
    discover_all([path], comm=None)
    blob_path = _blob_file(path)
    blob = json.loads(blob_path.read_text(encoding="utf-8"))
    blob["groups"][0]["header_path"] = "/elsewhere"
    blob_path.write_text(json.dumps(blob), encoding="utf-8")

    assert get_cached_layouts([path]) == {}
    (layout,) = discover_all([path], comm=None)
    _assert_layouts_equal(layout, discover_file(path))


# --------------------------------------------------------------------------- #
# Non-HEALPix regions are untouched
# --------------------------------------------------------------------------- #


@pytest.fixture
def box_file(tmp_path: Path, test_data: TestDataPaths) -> Path:
    header = read_header(test_data.snapshot.primary.halo_properties).with_region(
        oc.make_box((0, 0, 0), (10, 10, 10))
    )
    path = tmp_path / "box.hdf5"
    with h5py.File(path, "w") as f:
        header.write(f)
        data = f.create_group("data")
        data["x"] = np.arange(4.0)
    return path


def test_non_healpix_region_stays_in_blob(box_file: Path) -> None:
    layout = discover_file(box_file)
    assert layout.error is None
    assert layout.groups[0].header.file.region is not None

    blob = _encode_roundtrip_blob(layout)
    text = json.dumps(blob)
    assert "region_p1" in text
    assert "region_p2" in text


def test_non_healpix_decode_needs_no_source(box_file: Path, tmp_path: Path) -> None:
    layout = discover_file(box_file)
    blob = _encode_roundtrip_blob(layout)

    for source in (None, tmp_path / "nope.hdf5", box_file):
        decoded = _decode(blob, source)
        assert decoded is not None
        _assert_layouts_equal(decoded, layout)

    box_file.unlink()
    decoded = _decode(blob)
    assert decoded is not None
    _assert_layouts_equal(decoded, layout)


def test_non_healpix_cache_hit_equals_fresh(
    box_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh = discover_file(box_file)
    discover_all([box_file], comm=None)

    _fail_discover(monkeypatch)
    assert box_file in get_cached_layouts([box_file])
    (warm,) = discover_all([box_file], comm=None)

    _assert_layouts_equal(warm, fresh)


def test_non_map_healpix_region_uses_cache(
    tmp_path: Path, test_data: TestDataPaths
) -> None:
    pixels = np.array([1, 3, 5], dtype=np.int64)
    header = read_header(test_data.snapshot.primary.halo_properties).with_region(
        HealpixRegion(pixels, nside=2)
    )
    path = tmp_path / "snapshot.hdf5"
    with h5py.File(path, "w") as f:
        header.write(f)
        f.create_group("data")["x"] = np.arange(len(pixels))

    fresh = discover_file(path)
    assert fresh.error is None
    discover_all([path], comm=None)
    blob = json.loads(_blob_file(path).read_text(encoding="utf-8"))
    _assert_no_pixels_in_blob(blob)
    cached = get_cached_layouts([path])
    assert path in cached
    _assert_layouts_equal(cached[path], fresh)


def test_header_without_region_roundtrips(test_data: TestDataPaths) -> None:
    layout = discover_file(test_data.snapshot.primary.halo_properties)
    assert layout.groups[0].header.file.region is None

    decoded = decode_file_layout_blob(_encode_roundtrip_blob(layout))

    assert decoded is not None
    _assert_layouts_equal(decoded, layout)
