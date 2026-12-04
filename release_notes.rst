opencosmo 1.5.0rc2 (2026-12-04)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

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



