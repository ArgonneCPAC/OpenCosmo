Changelog
=========

.. towncrier release notes start

1.5
---

opencosmo 1.5.3 (2026-12-18)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fixed the container image being unable to read gzip-compressed datasets, which failed with an error about a missing HDF5 plugin directory.
- Fixed the container image build after the base image changed its layout, and made the image about 17% smaller by building directly on the slimmed base image and dropping debug symbols and dependency test suites.
- The ``cache-layouts`` command now builds the shared layout cache in node-local temporary storage and copies it into place once complete, and shared caches are read without SQLite file locks. This fixes failures on network filesystems that do not support locking.


Improvements
^^^^^^^^^^^^

- The ``cache-layouts`` command now reports files it could not read, and exits with an error if no files were cached (for example, because of a bad ``--pattern``).

opencosmo 1.5.2 (2026-12-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Improvements
^^^^^^^^^^^^

- Reduced the size of the published container image by roughly 75% by moving to a multi-stage build. The image no longer includes compilers, static libraries, or the OpenCosmo source tree.


Miscellaneous
^^^^^^^^^^^^^

- Log in to Docker Hub before setting up Buildx in CI, so that pulling the BuildKit image is not subject to anonymous rate limits.

opencosmo 1.5.1 (2026-12-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fixed lazy imports in ``opencosmo.analysis`` so the ``statistics`` and ``plotting`` submodules import correctly, and the statistics helpers no longer require the optional yt dependencies.

opencosmo 1.5.0 (2026-12-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Named composite units (such as ``keV`` and ``erg``) are no longer decomposed into base SI units when converting between ``comoving`` and ``physical`` conventions, so only explicit length units scale with the scale factor. Columns may also opt out of comoving length scaling by setting ``is_comoving = False`` on the HDF5 dataset; this flag is preserved across derived expressions and written files, and is set automatically for in-memory ``Quantity`` columns. (#379)
- Fix a bug that could cause operations with the "global" flag to fail when running on a single process. (#386)
- Lightcones now recognize `gal_center_a` as a valid scale factor. (#387)
- Fix a bug that could cause lightcone writes to stall under MPI. (#388)
- The ``m_hydrogen`` unit alias now returns dimensionless instead of the proton mass. (#403)
- Columns added through ``evaluate``, ``with_new_columns`` or ``select`` can now be named ``mode``, ``descriptions``, ``allow_overwrite`` or ``dataset`` without being mistaken for an option of the method that adds them.
- Columns inserted with ``evaluate`` are now always evaluated in the unit convention and
  explicit unit conversions that were active when ``evaluate`` was called, including after ``with_units`` and when written
  with ``oc.write``. Written values now match the values returned by ``get_data`` whether
  or not the data was cached, and unit-carrying outputs only convert towards the physical
  convention. Files written with earlier versions may contain different values for these
  columns.
- Columns whose units only involve lengths of a kiloparsec or smaller, such as gas densities in ``cm^-3``, are no longer rescaled by the scale factor when converting to physical units unless they are explicitly labeled as comoving. The black hole energy column ``ebh`` (``Msun * (km/s)^2``) is now likewise treated as physical. Velocities in km/s remain comoving.
- Derived columns added to linked datasets in a ``StructureCollection`` are now still
  cached during iteration after ``with_units`` or ``with_new_columns`` on a nested
  collection. Previously these calls caused such columns to be recomputed after
  iterating with ``objects()``.
- Filtering a HEALPix map after ``with_resolution`` now keeps each value paired with its pixel. Previously the downgraded map lost track of which pixels a filter removed.
- Filters now accept a derived column expression on the right-hand side of a comparison,
  such as ``oc.col("a") < 2 * oc.col("b")``. Previously this raised an ``AssertionError``.
- Fix a bug that could cause :py:meth:`Dataset.select <opencosmo.Dataset.select>` and :py:meth:`Lightcone.select <opencosmo.Lightcone.select>` to fail when provided with numpy arrays as columns.
- Fix an ``IndexError`` from an exact ``bound`` on a dataset opened with
  ``keep_top_host=True``.
- Fixed a bug that could cause derived columns with the same inputs to mix at output.
- Fixed header comparisons that depended on whether a file layout came from the discovery cache, and stopped lightcone headers from leaking lightcone parameters into later snapshot headers.
- Fixed writing and reducing a HEALPix map opened alongside a lightcone under MPI. The map is replicated on every rank, and it was previously treated as partitioned: writing the lightcone recorded the wrong sky coverage (a full-sky map was written as partial-sky, and some partial-sky maps as full-sky and could not be reopened), writing ``lightcone.map`` on its own wrote each pixel once per rank, and reductions over map columns were summed across ranks.
- Iterating a dataset that produces no chunks now ends cleanly instead of raising ``RuntimeError``. The internal row iterator previously raised ``StopIteration`` inside a generator, which PEP 479 converts into ``RuntimeError``.
- Logarithmic columns whose units contain ``littleh`` (e.g. ``dex(solMass / littleh)``) now keep their logarithmic unit when converted out of the scalefree convention, instead of being exponentiated back to linear values. Logarithmic columns with distance units (e.g. ``dex(Mpc)``) now also receive the scale-factor correction when converted between comoving and physical conventions.
- Opening a file whose header has no cosmology block, or more than one, now raises a ``ValueError`` instead of a bare ``IndexError`` or silently using the first block.
- Opening a lightcone with a cone or skybox region under MPI no longer raises ``AttributeError``. Opening a snapshot whose header has no box size now raises a clear ``ValueError``.
- Partial-sky ``HealpixMap.get_data("healpix")`` output now masks the pixels outside the map's coverage, rather than the pixels inside it, and fills them with ``healpy.UNSEEN`` instead of 0. Each column also gets its own mask.
- Reopening a partial-sky HEALPix map written by OpenCosmo now pairs each value with the correct pixel. Previously the stored pixels were read back in arbitrary order.
- Selecting columns on a sorted ``HealpixMap`` no longer leaks the sort column into ``columns`` or the output maps.
- ``Dataset.bound`` now returns the correct rows when the dataset's rows are not in on-disk
  order, such as after ``sort_by``, on matched datasets, or on structure collection
  children.
- ``HealpixMap.evaluate(insert=False)`` with a function that returns ``None`` now returns ``{name: None}``, as ``Dataset.evaluate`` does, instead of raising.
- ``HealpixMap.full_sky`` now reflects the pixels each rank holds. Previously every rank of a partitioned full-sky map reported full coverage under MPI.
- ``SimulationCollection.with_new_columns`` now realigns a matched collection before adding
  columns, so per-dataset arrays sized to the matched rows are accepted after operations
  such as ``filter`` or ``take`` on the active source.
- ``SimulationCollection`` now accepts lightcones as members, and using a collection of
  structure collections as a context manager no longer raises an ``AttributeError``.
  ``SimulationCollection.match`` also keeps the collection's key order instead of moving
  the matched dataset to the front.
- ``StructureCollection.evaluate`` with a nested dataset path (for example
  ``dataset="galaxies.star_particles"``) now adds the result to the nested
  ``galaxies`` collection. Previously it was stored under a new
  ``"galaxies.star_particles"`` key and the nested collection was left unchanged.


New Features
^^^^^^^^^^^^

- :py:meth:`SimulationCollection.match <opencosmo.SimulationCollection.match>` now supports structure collections.
- Add ``Dataset.evaluate_to_dataset``, which evaluates a function immediately and returns a new in-memory dataset containing only the output columns.
- Add ``SimulationCollection.take_rows``. On a matched collection, rows are taken from the
  active source and matching rows are retained in the other datasets.
- Add standalone ``opencosmo.io.write_cutout`` for map and lightcone cutouts, embedding central-object catalog values and units in a ``CENTER`` table extension. Import FITS and WCS lazily in the cutout output and reprojection paths.
- Added ``opencosmo.serde``, which describes transformations of ``Dataset``,
  ``Lightcone``, and ``StructureCollection`` as validated, JSON-serializable messages
  generated from their method signatures. ``opencosmo.serde.execute_message`` parses a
  decoded JSON message for an OpenCosmo object and applies it. It returns a
  ``MessageError`` when the message is invalid, does not apply to the object, or the
  operation fails. ``opencosmo.serde.summarize`` returns a ``ResultMessage`` describing
  the resulting object's length, columns, and child datasets.
- Lightcone catalogs can now be opened with HEALPix maps and produce square FITS cutouts around catalog objects.
- OpenCosmo now ships a curated skill, which can be added to your agent with ``opencosmo install-skill <agent> [--local]``. Use `--local` to only install the skill for the local project, otherwise the install is global. The version of the skill will match the version of the library you have installed, starting with 1.5.0.
- Power spectrum files from ``reformat-powerspectra`` can now be opened with
  :py:func:`opencosmo.open`, which returns a :py:class:`opencosmo.PowerSpectrum` with the
  wavenumbers, steps, redshifts and the spectrum of each component, in the comoving, scale-free or unitless convention.
- Setting ``OPENCOSMO_DISABLE_MPI=1`` turns off opencosmo's use of MPI, so every rank in a multi-rank job opens the full dataset and behaves as though it is the only rank. In this mode only the launcher's rank 0 writes the file layout cache.
- The sigma_8 parameter for a dataset is now attached to the cosmology meta, and can be accessed with ``ds.cosmology.meta["sigma_8"]``
- ``StructureCollection.evaluate`` can now take a function whose arguments are column names. The
  dataset each column belongs to is inferred, and a column found in more than one dataset raises a
  ``ValueError``. The explicit form, with dataset names as arguments, is unchanged.
- ``opencosmo.open`` can now read HACC full particle snapshots (``snapshotparticles`` files, data
  type ``snapshot_particles``). The file opens as a new ``ParticleCollection`` that holds the dark
  matter, gas, star and AGN particles as separate datasets. Each particle type has units and can be
  queried by region through its own octree index. ``bound``, ``box_search``, ``with_units``,
  ``select`` and ``drop`` apply to every particle type, and ``with_datasets``,
  ``evaluate_on_dataset`` and ``get_data`` work as in ``StructureCollection``. Under MPI, every
  particle type is split between ranks in the same way. A ``ParticleCollection`` can be written
  with ``opencosmo.write``.
- ``opencosmo.write`` now accepts a ``compress`` keyword to disable Blosc compression of the written file.


Improvements
^^^^^^^^^^^^

- Reduce layout-cache size and serialization time for files with HEALPix coverage by reading region pixels from the source file on cache hits. (#382)
- Computing the ``redshift`` column of a lightcone from comoving distance no longer requires scipy. (#387)
- Individual rank crashes during MPI writes now cause a collective abort rather than hanging. (#388)
- :py:meth:`opencosmo.open` can now handles multiple :py:class:`StructureCollections <opencosmo.StructureCollection>` which should be packaged together as a :py:class:`SimulationCollection <opencosmo.SimulationCollection>`
- Materializing dataset columns now applies unit conversions one column at a time, releasing each raw buffer as soon as its converted replacement exists, and ``remove_littleh`` divides the raw values directly so the new unit attaches to the freshly allocated result. Peak transient memory during ``get_data`` is reduced accordingly.
- Reads from hdf5 are now planned to balance performance and memory usage.


Miscellaneous
^^^^^^^^^^^^^

- Cleared the ruff 0.17 lint backlog across the codebase (import sorting, typing modernization, comprehension and control-flow simplifications) with no behavior change, unblocking the dependency bump that upgrades ruff.
- Test data is now cached from ``main`` by a dedicated workflow, so pull requests without
  access to repository secrets (such as Dependabot PRs) can restore it.
- The dependency on `rustworkx` has been removed by implementing core dependency solving algorithms manually.
- The project now uses ty instead of mypy for static type checking. Run ``uv run ty check``.
- Tightened the type annotations of ``Lightcone`` transformation methods (``Literal``
  for ``at`` and ``convention``, non-negative row counts, explicit return types), and
  removed the unused ``**kwargs`` from ``Lightcone.filter``.
- Tightened the type annotations of ``StructureCollection`` transformation methods
  (``Literal`` for ``mode``, ``at`` and ``convention``, explicit return types, and
  typed nested selection, drop and unit parameters).


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- ``take_rows`` on datasets, lightcones, structure collections, simulation collections, and
  HEALPix maps now selects a subset of rows. Rows may be given in any order, but the result
  keeps the object's own row order (its sort order, if sorted), and repeated rows raise a
  ``ValueError``. Previously an unsorted ``Dataset`` returned rows in the order given and kept
  duplicates, while an unsorted ``Lightcone`` silently dropped rows given out of order.

1.4
---

opencosmo 1.4.7 (2026-10-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Opening multiple independent simulations without a mapping file now returns a SimulationCollection with no match set instead of raising.


Miscellaneous
^^^^^^^^^^^^^

- Merging a PR into ``release`` with a ``release:patch``, ``release:minor``, or ``release:major`` label now triggers the release workflow automatically.

opencosmo 1.4.6 (2026-10-22)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Improvements
^^^^^^^^^^^^

- `healpy` and `healsparse` now consistently import lazily, improving overall import times.

opencosmo 1.4.5 (2026-10-07)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fixed bug that would cause statistics.binned_statistic() to fail for quantities with units (#317)

opencosmo 1.4.4 (2026-10-01)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

No significant changes.

opencosmo 1.4.3 (2026-09-29)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that caused :py:meth:`Lightcone.with_redshift_range <opencosmo.Lightcone.with_redshift_range>` to error instead of returning an empty lightcone when it contains no objects within the redshift range.

opencosmo 1.4.2 (2026-09-28)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- :py:meth:`reduce <opencosmo.analysis.reduce>` now correctly handles lightcones.

opencosmo 1.4.1 (2026-09-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Improvements
^^^^^^^^^^^^

- :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>` now correctly handles columns that do not take column names as explicit arguments

opencosmo 1.4.0 (2026-09-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Opening particle data on its own (e.g. ``oc.open("haloparticles.hdf5")``) now raises a clear ``ValueError`` instead of silently returning a bogus ``SimulationCollection``. Particle datasets must be opened together with the properties dataset that links to them, as a ``StructureCollection``. (#257)
- Fix a bug that could cause writes to fail fora a dataset which is sorted by a column which was later dropped. (#265)
- Fixed a crash when opening a lightcone structure collection under ``mpi_mode="redshift"`` with more ranks than redshift steps, where a linked source that derives its ``redshift`` column from comoving distance (e.g. galaxy properties) would fail on the surplus zero-length ranks with ``ValueError: Iteration of zero-sized operands is not enabled``. The redshift derivation now short-circuits on empty input instead of invoking astropy's ``z_at_value`` solver. (#272)
- Optimized logic for building and re-building datasets when working with :py:class:`StructureCollection <opencosmo.StructureCollection>` that contain :py:class:`Lightcone <opencosmo.Lightcones>` to avoid potential memory overloading issues. (#275)
- Fix skybox searches that cross the RA=0/360-degree boundary returning the complementary sky region. (#278)
- Fix a bug that could cause :py:meth:`reduce <opencosmo.analysis.reduce>` to fail if used on a simulation collection with keys that are not kwarg compatible.


Documentation
^^^^^^^^^^^^^

- Rewrote ``SPEC.md`` to document every file and collection type (dataset, healpix map, lightcone, structure collection, and simulation collection, including nested simulation collections) and the metadata-only signals used to identify each — ``data_type``, ``is_lightcone``, presence of ``/data_linked``, the properties-group check, and the number of distinct header scopes — cross-referencing the four spec names in ``io/specs.py`` and the structural ``group_by_scope`` rule for simulation collections. (#256)


New Features
^^^^^^^^^^^^

- :py:meth:`Dataset.select <opencosmo.Dataset.select>` can now retrieve scalar summary statistics directly. Pass scalar expressions as keyword arguments — ``get_data()`` returns an astropy Quantity for a single scalar or a dict of Quantities for multiple:

  .. code-block:: python

     min_mass = ds.select(min_mass=oc.col("fof_halo_mass").min()).get_data()

     stats = ds.select(
         min_mass=oc.col("fof_halo_mass").min(),
         max_mass=oc.col("fof_halo_mass").max(),
     ).get_data()

  Scalar reductions respect any prior ``filter()`` or ``bound()`` calls. Scalar and column selections cannot be mixed in a single ``select()`` call. (252.1)
- :py:meth:`Dataset.select <opencosmo.Dataset.select>`, :py:meth:`Dataset.with_new_columns <opencosmo.Dataset.with_new_columns>`, and :py:meth:`Dataset.filter <opencosmo.Dataset.filter>` (and the equivalents on :py:class:`Lightcone <opencosmo.Lightcone>` and :py:class:`StructureCollection <opencosmo.StructureCollection>`) now accept a ``mode`` keyword argument. The default ``mode="global"`` combines scalar reductions across all ranks under MPI before they are used, so every rank ends up with the same value. Pass ``mode="local"`` to restrict the reduction to each rank's own chunk. This applies to top-level scalar selections, scalar reductions nested inside derived column expressions, and scalars used in filter masks:

  .. code-block:: python

     m = oc.col("fof_halo_mass")

     # Scalar selection — defaults to the cross-rank global value
     global_min = ds.select(min_mass=m.min()).get_data()

     # Per-rank scalar
     local_min = ds.select(min_mass=m.min(), mode="local").get_data()

     # Derived column normalized against the global mean and std
     ds = ds.with_new_columns(zscore=(m - m.mean()) / m.std())

     # Filter against a globally-computed threshold
     ds = ds.filter(m > m.mean())

  ``mode`` has no effect on plain column selections, on expressions without scalar reductions, or when not running under MPI. (252.2)
- :py:meth:`opencosmo.col` expressions now support scalar reduction methods: ``.mean()``, ``.min()``, ``.max()``, ``.std()``, ``.var()``, ``.median()``, ``.sum()``, and ``.quantile(q)``. Scalar reductions can be used in column arithmetic (e.g. normalization) and in filter expressions:

  .. code-block:: python

     m = oc.col("fof_halo_mass")

     # Normalize a column
     ds = ds.select("*", scaled=(m - m.min()) / (m.max() - m.min()))

     # Filter relative to a data-driven threshold
     ds = ds.filter(m < m.mean()) (#252)
- Added a ``mpi_mode`` argument to :py:func:`opencosmo.open`. The default, ``"spatial"``, preserves the existing behavior where every MPI rank opens every file and reads a spatial sub-partition. The new ``"redshift"`` mode splits the redshift-ordered steps into contiguous chunks of roughly-equal data volume and gives each rank one chunk, so each file is opened by exactly one rank and each rank owns a continuous redshift range. This eliminates the redundant filesystem metadata traffic that made spatial splitting pathological for many-file lightcones: only rank 0 reads every header (to build the plan), and each rank then constructs targets solely for its assigned files. Ranks that receive no files still hold a full-schema, zero-length dataset, so ``select``/``filter`` and scalar reductions behave identically on every rank. Redshift mode also distributes lightcone **structure collections**: when each redshift step is described by several linked files (halo properties plus their particles and profiles), all of a step's linked files travel together to one rank, and every rank builds a matching :py:class:`~opencosmo.StructureCollection`. Nested (Diffsky step-then-type) lightcones automatically fall back to spatial distribution. (#272)
- Add :py:meth:`SimulationCollection.match <opencosmo.SimulationCollection.match>`, which allows matching of objects between
  simulations. (#281)
- Added companion statistics and plotting modules. Currently, these contain functions for computing and plotting 1D + 2D histograms and binned statistics. (#300)
- :py:meth:`StructureCollection.select <opencosmo.StructureCollection.select>` and :py:meth:`StructureCollection.drop <opencosmo.StructureCollection.drop>` can now infer which columns belong to which datasets, allow select calls that look like dataset select calls.
- Add a :py:meth:`gather <opencosmo.analysis.gather>` method, which concatenates data from multiple ranks into a single array and (optionally) passes them to a user-defined plotting function.
- Add an on-disk cache for HDF5 file discovery metadata that makes repeated open() calls on the same files substantially faster.
- Parallel writes (with parallel hdf5) now have compression enabled.


Improvements
^^^^^^^^^^^^

- Significant rewrite of the logic underpinning `open` to improve readability and extensability, and minimize the number of metadata reads in highly parallel environment. User-facing interface is unchanged. (#274)
- Extending the pyxsim integration to use source models other than just CIESourceModel


Miscellaneous
^^^^^^^^^^^^^

- Add references to OpenCosmo paper to documentation and README.
- Header attributes are now discovered dynamically and not hard-coded into Datasets and Collection.
- Replaced "deprecated" library with a custom "deprecated" wrapper.
- Rework the container image: it is now based on ``astropatty/parallel-h5py`` (bundled MPICH, mpi4py and parallel h5py), built for ``linux/amd64`` and ``linux/arm64``. The merge pipeline publishes ``opencosmo:dev`` from ``main``, and releases publish ``opencosmo:<version>`` with ``opencosmo:latest`` tracking the newest tagged release.
- StructureCollection updated to use the new Mapping primitive
- Update transient dependencies to clear security issues discovered by Depandabot.

1.3
---

opencosmo 1.3.12 (2026-09-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause OpenCosmo to keep multiple copies of some Diffsky hosts when :code:`keep_top_host = True` is passed at open time.

opencosmo 1.3.11 (2026-07-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fixed a failure when writing a lightcone after dropping its angular coordinate columns (`ra`/`dec` or `theta`/`phi`). (268a)
- Fixed a `KeyError` when writing a dataset after dropping a derived column, such as `top_host_idx` in diffsky data. (268b)

opencosmo 1.3.10 (2026-07-20)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a ``StopIteration`` when writing a sorted structure collection whose links are all of the start/size kind (e.g. halo properties + halo particles) with no idx-style link.
- Fix a ``TypeError: len() of unsized object`` when doing a global sorted ``take`` in an MPI environment where a rank holds a single-row dataset, which caused the sort column to collapse to a scalar.

opencosmo 1.3.9 (2026-07-19)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause writes of sparse lightcone structure collections to fail in MPI environments.

opencosmo 1.3.8 (2026-07-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Documentation
^^^^^^^^^^^^^

- Update installation docs to correctly indicate requirement of python 3.12+

opencosmo 1.3.7 (2026-07-14)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix several bugs affecting lightcone structure collections. Collections built from halo properties combined with halo profiles, or with galaxy properties (without galaxy particles), can now be opened. Writing a halo properties + galaxy properties collection and reopening it now correctly produces a structure collection rather than a plain lightcone. Sparse idx-based links (such as halo profiles, which only exist for a subset of halos) are now written correctly, so writing and reopening a collection containing halo profiles no longer fails or corrupts the links. The ``ignore_empty`` option now takes effect on lightcone structure collections, and only considers the linked datasets that were actually opened, so structures are no longer dropped based on links the user did not request. (#259)
- Fix a bug that could cause MPI writes to crash due to a failure to clean up subcommunicators

opencosmo 1.3.6 (2026-07-08)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause :py:meth:`box_search <opencosmo.Lightcone.box_search>` to exclude objects near the declination limit that should be included.

opencosmo 1.3.5 (2026-06-22)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause :py:meth:`StructureCollection.evaluate <opencosmo.StructureCollection.evaluate>` to fail when a `dataset` argument was passed. (#255)

opencosmo 1.3.4 (2026-06-09)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that caused data to be fetched as single values rather than arrays in certain evaluation contexts.

opencosmo 1.3.3 (2026-06-03)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Remove checks in the SimulationCollection take operations and to keep behavior consistent with dataset.

opencosmo 1.3.2 (2026-06-03)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fixed missing :code:`mode` argument on :py:meth:`SimulationCollection.take <opencosmo.SimulationCollection.take>` and :py:meth:`SimulationCollection.take_range <opencosmo.SimulationCollection.take_range>`

opencosmo 1.3.1 (2026-05-27)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Requesting more rows than exist via :py:meth:`take <opencosmo.Dataset.take>` or :py:meth:`take_range <opencosmo.Dataset.take_range>` no longer raises a ``ValueError``. Instead, all available rows are returned. This applies to :py:class:`Dataset <opencosmo.Dataset>`, :py:class:`Lightcone <opencosmo.Lightcone>`, and :py:class:`StructureCollection <opencosmo.StructureCollection>`. (#240)
- Fix a bug that could cause renamed columns to be instantiated without the correct units
- Fixed a bug that could cause column arithmetic to fail with scalars.
- HealpixMap now correctly unpacks data when there is only a single map, instead of returning a dictionary. Mirrors
  behavior in Dataset etc.


New Features
^^^^^^^^^^^^

- :py:meth:`take <opencosmo.Dataset.take>`, :py:meth:`take_range <opencosmo.Dataset.take_range>`, and their equivalents on :py:class:`Lightcone <opencosmo.Lightcone>` and :py:class:`StructureCollection <opencosmo.StructureCollection>` now accept a ``mode`` keyword argument. Setting ``mode="global"`` when running under MPI causes ``n`` (or ``start``/``end``) to be interpreted across all ranks combined rather than per-rank. When the dataset is sorted, ranks coordinate to select from the globally-sorted order, so ``ds.sort_by("fof_halo_mass").take(1000, mode="global")`` returns exactly the 1000 most massive halos distributed across all ranks. (#240)
- :py:meth:`Dataset.filter <opencosmo.Dataset.filter>` now accepts masks created from expressions built from column arithmetic.
- :py:meth:`get_data <opencosmo.Dataset.get_data>` now supports :code:`jax` as an output format.
- Add the :py:meth:`Lightcone.get_pixels <opencosmo.Lightcone.get_pixels>` to retrieve the healpix pixels covered by a lightcone.
- Add the :py:meth:`Lightcone.pixel_search <opencosmo.Lightcone.pixel_search>` method to query a lightcone based on healpix pixels.
- Added animate_halos function, which calls either "visualize_halo" or "halo_projection_array" in a loop to create an animated visualization of a given halo or set of halos.
- All :code:`evaluate` methods (e.g. :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>`) now support passing data to the function in any format supported by :py:meth:`get_data <opencosmo.Dataset.get_data>`.
- Calls to :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns>` and :py:meth:`evaluate <opencosmo.Dataset.evaluate>` now accept an `allow_overwrite` flag. In this way you can "transform" a column by creating a derived column that depends on a column of the same name. The input will be the original column, and the output will be the new version.
- Diffsky catalog can be forced to keep groups during filtering etc. by setting the `get_top_host = True` flag when
  opening.
- The :py:class:`StructureCollection <opencosmo.StructureCollection>` now has a more complete string representation
- The :py:class:`StructureCollection <opencosmo.StructureCollection>` object now supports multi-step lightcones.


Improvements
^^^^^^^^^^^^

- Conversion to healsparse in :py:meth:`HealpixMap.get_data <opencosmo.HealpixMap.get_data` with `format = healsparse` has been rewritten, improving performance by roughly a factor of 5.
- Dataset instantiation and backend process has been reworked to allow for dynamic column updating.
- Difficult indexing routines have been rewritten in native code, allowing the removal of numba as a dependency.
- Improved spatial querying on lightcones, which should result in significant speedup for larger regions.
- The OpenCosmo internals now include a basic plugin architecture, which allows for specific data types to introduce
  modified behavior at particular points. Currently being used to dynamically re-build the `top_host_idx` column in
  diffsky data.
- You can now request HealpixMaps in Healpix format even when the map does not cover the full sky. Maps requested in this format will be returned as masked numpy arrays.


Miscellaneous
^^^^^^^^^^^^^

- The DatasetState object has been broken up to allow for more flexibility in instantiating datasets, laying the groundwork for future optimizations.



1.2
^^^

1.2
---

opencosmo 1.2.5 (2026-04-15)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause column expressions to fail when they contain an astropy unit


New Features
^^^^^^^^^^^^

- :py:func:`reduce <opencosmo.analysis.reduce>` now accepts a `plotting_function` argument, which allows production of a plot after reduction is performed.


Improvements
^^^^^^^^^^^^

- Data handlers and cache are now protocol-based to allow for new backends

opencosmo 1.2.4 (2026-03-27)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Miscellaneous
^^^^^^^^^^^^^

- Remove healsparse pin and allow any version >=1.11

opencosmo 1.2.3 (2026-03-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- :py:meth:`evaluate <opencosmo.Dataset.evaluate>` no longer broadcasts array keyword arguments that have the same length as the dataset. You can still use arrays in this way by setting :code:`vectorize = True` or first inserting the array as a new column with :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns>`

opencosmo 1.2.2 (2026-03-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause evaluations to fail with small numbers of columns.


Improvements
^^^^^^^^^^^^

- Bumped numba version to >=0.64 to allow support for numpy == 2.4

opencosmo 1.2.1 (2026-03-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that prevented documentation for new versions from being rendered on readthedocs

opencosmo 1.2.0 (2026-03-23)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause evaluation verification to fail because of unit checks
- Fix a bug that could cause spatial queries to fail if there were no objects in the parts of the spatial index that
  partially intersect with the query region.
- Units are converted to comoving in :py:class:`halo_projection_array <opencosmo.analysis.halo_projection_array>`
  :py:meth:`create_yt_dataset <opencosmo.analysis.create_yt_dataset>` raises an error if the inputted dataset has factors of "littleh" in the units
  converting yt field keys to tuple in :py:class:`halo_projection_array <opencomo.analysis.halo_projection_array>`.


New Features
^^^^^^^^^^^^

- Add :py:meth:`box_search <opencosmo.Lightcone.box_search>` to the Lightcone API for performing
  spatial regions in a given RA and Dec range. (feature)
- - :py:class:`halo_projection_array <opencosmo.analysis.halo_projection_array>` visualizations now support empty panels.
  - Added ``cmap_norm`` and ``cmap_norms`` parameters to :py:class:`halo_projection_array <opencosmo.analysis.halo_projection_array>`
  - Changed the default text label color to `"lightgray"` (998e1c5)
- :py:meth:`select <opencosmo.Dataset.select>` and :py:meth:`drop <opencosmo.Dataset.drop>` now accept wildcards.
- :py:meth:`select <opencosmo.Dataset.select>` no longer requires column names to be passed as a list or tuple.
- :py:meth:`select <opencosmo.Dataset.select>` now support passing derived columns as keyhword arguments, which are instantiated as part of the selection.
- :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns>` now accept simple columns created with :py:meth:`oc.col <opencosmo.col>`, effectively allowing for renaming.
- Datasets now support accessing column units with the :py:attr:`.units <opencosmo.Dataset.units>` attribute.
- Introduce a :py:func:`make_skybox <opencosmo.make_skybox>` function for creating boxes with RA and Dec ranges for
  performing spatial queries on lightcone data.
- Lightcones now automatically create a :code:`ra` and :code:`dec` column if they do not exist but can be derived from the existing columns.


Improvements
^^^^^^^^^^^^

- :py:meth:`StructureCollection.with_datasets <opencosmo.StructureCollection.with_datasets>` now accepts any iterable rather than just lists.
- Headers are now no longer as strict about what groups are required, assuring non-hacc datasets can be used without modifying the available parameter models.
- Python 3.14 is now tested in CI and fully supported
- The :py:meth:`open <opencosmo.open>` function has been rewritten to be more systematic, and significant internal documentation has been added to provide context around the decision making process.


Miscellaneous
^^^^^^^^^^^^^

- The :code:`output` parameter in :py:meth:`Dataset.get_data <opencosmo.Dataset.get_data>` has been renamed to :code:`format`. The method will continue to accept :code:`output` as a keyword argument for the time being, but will print a deprecation warning.


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- This is the last release that will support Python 3.11
- hdf5plugin 5.1 is now explicitly excluded because of user reports of issues with blosc filters.



1.1
^^^

1.1
---

Opencosmo 1.1.5 (2026-03-11)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause evaluations to fail when requesting 2d columns

Opencosmo 1.1.4 (2026-02-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause `get_data()` to fail if performed on a zero-length dataset with in-memory columns.
- Fix a bug that could cause lightcones to not properly handle constituent datasets that had zero length


Improvements
^^^^^^^^^^^^

- Lightcone datasets now bypass verifying derived columns when the test passes on the first dataset

opencosmo 1.1.3 (2026-02-18)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause columns stored in units of 1/H0 to not be correctly converted.

opencosmo 1.1.2 (2026-02-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause structure collection evaluations to fail when not evaluating into halo_properties

opencosmo 1.1.1 (2026-02-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Documentation
^^^^^^^^^^^^^

- Regularize some issues in the documentation, provide some additional information in the getting started doc.


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- Retrieving data with the :py:meth:`.data <opencosmo.Dataset.data>` attribute has been marked as deprecated.

opencosmo 1.1.0 (2026-02-10)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

New Features
^^^^^^^^^^^^

- Add a new :meth:`reduce <opencosmo.analysis.reduce>` function, which allows results from multiple processes to be combined into a single result by summing, multiplying, or averaging.
- Lightcones now correctly carry a :py:class:`HealpixRegion <opencosmo.spatial.HealpixRegion>` with the pixels that
  contain their data.
- :meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>`, :meth:`Lightcone.evaluate <opencosmo.Lightcone.evaluate>` and :meth:`StructureCollection.evaluate_on_dataset <opencosmo.StructureCollection.evaluate_on_dataset>` now support a :code:`batch_size` argument, which allows you to specify the number of rows that should computed at once.


Improvements
^^^^^^^^^^^^

- Healpix Regions now print nicely
- Healpix maps no longer need to store their pixel numbers in a file when they cover the full sky.
- The OpenCosmo Header can now store large arrays.



1.0
^^^

1.0
---

opencosmo 1.0.4 (2026-02-04)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Dictionary kwargs with the same name as the datasets in a lightcone are now correctly mapped
- Fix a bug that could prevent unitless columns to be converted to numpy arrays when `format = "numpy"` is set
- Fix a bug that that could cause data used for verification of evaluated columns to carry units even if the evaluated column requested data without units

opencosmo 1.0.3 (2026-01-30)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause MPI writes to fail because dynamically-created communicators were not cleaned up correctly.

opencosmo 1.0.2 (2026-01-28)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause a bad error message when a dependnecy cycle is detected in derived columns.
- Fix a bug that could cause derived column instantiation to fail if other derived columns with specific properties were not included in the selection.

opencosmo 1.0.1 (2026-01-21)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Improvements
^^^^^^^^^^^^

- Disable unneeded verification step for eagerly-evaluate columns in :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>`.

opencosmo 1.0.0 (2026-01-21)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that caused structure collections to not open correctly if the individual datasets were lightcone datasets. (#103)
- Fix a bug that prevented adding together columns with logarithmic units (#142)
- Attempting to sort by a column that is not in the dataset now errors correctly.
- Correctly update order across ranks when stacking lightcones.
- Fix a bug that could cause :py:meth:`StructureCollection.evaluate <opencosmo.StructureCollection.evaluate>` to fail if the :code:`dataset` argument is set to halo_properties or galaxy_properties.
- Fix a bug that could cause created columns to be evaluated twice instead of correctly being cached.
- Fix a bug that could cause filtering to fail on very short datasets.
- Fix a bug that could cause lightcone stacking to fail with large numbers of datasets
- Fix a bug that could cause segfaults (in numba-accelerated code) when running take operations
- Fix a bug that could cause unit conversions on structure collections to not propogate to a halo_properties or galaxy_properties dataset.
- Fix a bug that could cause user-created columns to be ordered incorrectly if they were inserted into a sorted dataset or lighcone.
- Fix a bug that could cause writes to fail for a large SimulationCollection
- Fix a bug that could cause writing to segfault when working in MPI
- Submitting a filter without actually passing filters will now return the original dataset rather than an empty dataset.


New Features
^^^^^^^^^^^^

- :code:`with_units` can now be used to provide unit conversions, in addition to changing conventions (#43)
- Descriptions of columns can now be accessed with :py:class:`Dataset.descriptions <opencosmo.Dataset.descriptions>` (#122)
- :code:`with_new_columns` now accepts a :code:`descriptions` argument for providing column descriptions
- :py:meth:`StructureCollection.evaluate <opencosmo.StructureCollection.evaluate>` now performs evaluation on individual structures when `dataset` argument is passed.
- :py:meth:`opencosmo.write` now works in MPI contexts even if parallel-hdf5 is not installed.
- Add :py:meth:`StructureCollection.evaluate_on_dataset <opencosmo.StructureCollection.evaluate_on_dataset>`, which performs evaluate on a single dataset in the structure collection without chunking.
- Add a number of common column combinations that can be used to add columns to a dataset with
  :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns`. See the :ref:`column API reference <Provided Column Combinations>` for details
- Added additional supported outpt formats "pandas", "polars" and "arrow"
- Added support for working with maps stored with a Healpix decomposition with new the :py:class:`opencosmo.HealpixMap` class.
- Column filters can now be combined with boolean operators & (and) and | (or).
- Columns created with :py:meth:`opencosmo.col` now support :code:`.log10()`, :code:`.exp10()` and :code:`.sqrt()`
- Columns that are read from disk are now cached, ensuring that requesting data second time is always fast.
- When writing lightcones, datasets from adjacent redshift slices will now be stacked into a single dataset if their combined length is small enough.


Improvements
^^^^^^^^^^^^

- :py:meth:`StructureCollection.select <opencosmo.StructureCollection.select>` and :py:meth:`StructureCollection.drop <opencosmo.StructureCollection.drop>` now follow the same semantics as :py:meth:`StructureCollection.evaluate <opencosmo.StructureCollection.evaluate>` for passing columns from multiple datasets in a single function call.
- :py:meth:`StructureCollection.select <opencosmo.StructureCollection.select>`, :py:meth:`StructureCollection.drop <opencosmo.StructureCollection.drop>`, and :py:meth:`StructureCollection.evaluate <opencosmo.StructureCollection.evaluate>` now support specifying columns in nested collections.
- Add the ability to create datasets entirely in memory, which is used at present to support downgrading healpix maps.
- Evaluations in individual dataset are now performed lazily unless :code:`insert = False`
- Opening multiple files will now fail with a clear error message if one or more of the files is not opencosmo-formatted.
- Reads from hdf5 now use :code:`read_direct`, which improves read performance especially with large datasets.
- Rewrite DataIndex to be fully functional, and accelerate with Numba.
- The logic behind :py:meth:`oc.write <opencosmo.write>` has been completely rewritten to be more functional, reliable, and easy to extend. This change does not affect how the function is used, and does not make any changes to the data format.
- Writing in an MPI context will now fail with an error if no rank has data to write
- :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>` is now performed lazily when :code:`insert = True`.


Miscellaneous
^^^^^^^^^^^^^

- Column management has been reworked and centralized
- Move all annotation-only imports behind a :code:`TYPE_CHECKING` block and add :code:`from __future__ import annotations` to most files. This significantly improves initial import time.
- Unit handling has been fully rewritten, making it much more flexible for backend work.


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- Functions passed into :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>` must now always explicitly list columns as arguments"
- opencosmo.read (deprecated since 0.7) has been removed.
- opencosmo.open_linked_files (deprecated sinced 0.8) has been removed
- opencosmo.Dataset.collect has been removed



0.9
^^^

0.9
---

opencosmo 0.9.6 (2025-10-20)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Make diffstar pop optional in diffsky parameters

opencosmo 0.9.4 (2025-09-26)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a bug that could cause opening halos and galaxies only to fail

opencosmo 0.9.3 (2025-09-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix an issue that could cause opens with multiple files to fail in MPI contexts

opencosmo 0.9.2 (2025-09-25)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Fix a but that could cause opening properties and profiles without particles to fail.

opencosmo 0.9.1 (2025-09-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Bugfixes
^^^^^^^^

- Re-add license file to package for conda-forge compatability

opencosmo 0.9.0 (2025-09-15)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Features
^^^^^^^^

- Unitful values in headers now carry astropy units and transform under unit transformations (#70)
- :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns>` can now take numpy arrays or astropy quantities (#77)
- Add a new "evaluate" method to the standard API, which fills the role of "with_new_columns" for cases when the computation is more than just a simple algebraic combination of columns (#77)
- Add "sort_by" to the standard API, which allows ordering by the value of a column. (#112)
- Mutli-dimensional columns are now unpacked correctly when only reading a single row
- You can now drop entire datasets from a StructureCollection using :py:meth:`with_datasets <opencosmo.StructureCollection.with_datasets>`
- You can now dump datasets and some data from collections to parquet with :py:meth:`opencosmo.io.write_parquet`
- You can now remove datasets from a StructureCollection with :code:`with_datasets`


Bugfixes
^^^^^^^^

- Fixed a bug that could cause MPI writes to stall after queries that returned small numbers of rows. (#99)
- Fixed a bug that could cause printing lightcone summary to fail when column originally contained "redshift" column that had been dropped. (#101)
- Fix a bug for installing analysis tools


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- StructureCollections now always require a dataset be specified when calling :py:meth:`select <opencosmo.StructureCollection.collect>`


Misc
^^^^

- #106
- Dependency management now handled by UV
- Minimum required version of mpi4py has been decreased to match version available in ALCF base python environments.
- Parameters accessed through a dataset are now returned as dictionaries
- Remove significant amounts of dead code, reorganize for clarity
- Replace astropy.table.Table with astropy.table.QTable, which generally handles units much more cleanly
- Update evaluate to avoid evaluating first row twice
- Update evaluate to respect default parameters



0.8
^^^

0.8
---

opencosmo 0.8.0 (2025-07-22)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Features
^^^^^^^^

- StructureCollections now filter out structures with no particles by default (#75)
- Columns can now be dropped with `Dataset.drop <opencosmo.Dataset.drop>` (inverse of "select") (#77)
- Data can now be requested from datasets as Numpy arrays (#78)
- Data retrieved with the :code:`.data` attribute on datasets are now cached (#78)
- Added a new "Lightcone" collection type.
- Analysis modules can now be installed with new command line script :code:`opencosmo install`
- Data producers can now define user-provided flags that determine which datasets should be loaded in a multiple-dataset or group of files.
- The opencosmo.analysis module now includes tools for creating visualizations of halos


Bugfixes
^^^^^^^^

- StructureCollection and Datasets no longer raises StopIteration error if empty (prints warning) (#84)
- Fixed yt interface for gravity-only simulations (#90)


Improved Documentation
^^^^^^^^^^^^^^^^^^^^^^

- Add towncrier for automated changelog management


Deprecations and Removals
^^^^^^^^^^^^^^^^^^^^^^^^^

- open_linked_files has been depcrecated and will be removed in the future. Use :py:meth:`opencosmo.open` instead.


Misc
^^^^

- Add installation from files with multiple datasets
- Data opening logic has been rewritten from scratch, singnificantly improving performance when opening many file.
- Partitioning in MPI now ignores regions that do not have data
- The header reading logic has been generalized to allow more flexibility in defining new data types
- Unit handling now supports data stored in conventions other than scalefree
