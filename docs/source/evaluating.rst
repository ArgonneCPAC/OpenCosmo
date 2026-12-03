Evaluating Complex Expressions on Datasets and Collections
==========================================================

Sometimes, it's possible to compute new quantities with simple algebraic combinations of columns that are already in your dataset. In these cases, you can use :py:meth:`with_new_columns <opencosmo.Dataset.with_new_columns>` to efficiently create new columns out of existing ones. However most interesting science requires more sophisticated options. Maybe you have a large number of dark matter halos and you want to find the best-fit NFW profile for each of them. Or maybe you are interested in galaxy clusters, and want to determine the most massive galaxy within each cluster-scale halo.

For these kinds of cases, OpenCosmo provides the :py:meth:`evaluate <opencosmo.Dataset.evaluate>` method. :code:`evaluate` takes a function you provide it and evaluates over all the rows in your dataset. When you're working with a :py:class:`StructureCollection <opencosmo.StructureCollection>` you can use :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>` to evalute your function over all *structures* in the collection, potentially performing complex computations that involve multiple particle species.

Evaluating on Datasets
----------------------

To evaluate a function on all rows in a single dataset, your function must match one of two binding
styles and return a dictionary of values:

* **Column arguments:** the function explicitly declares parameters whose names match dataset column
  names (e.g. ``def f(fof_halo_mass): ...``).
* **Data mapping:** the function declares a ``data`` parameter and does not declare any dataset column
  name parameters. In this mode, all selected dataset columns are provided under ``data``.

.. code-block:: python

        import opencosmo as oc
        dataset = oc.open("haloproperties.hdf5")

        ds = oc.open(input_path).filter(oc.col("sod_halo_cdelta") > 0)

        def nfw(sod_halo_radius, sod_halo_cdelta, sod_halo_mass):
                r_ = np.logspace(-2, 0, 50)
                A = np.log(1 + sod_halo_cdelta) - sod_halo_cdelta / (1 + sod_halo_cdelta)

                halo_density = sod_halo_mass / (4 / 3 * np.pi * sod_halo_radius**3)
                profile = halo_density / (3 * A * r_) / (1 / sod_halo_cdelta + r_) ** 2
                return {"nfw_radius": r_ * sod_halo_radius, "nfw_profile": profile}

        ds = ds.evaluate(nfw, insert = True)

Your dataset will now include a column named "nfw_radius" with the radius values, and "nfw_profile" with the associated profile. Note that opencosmo, like astropy, supports multi-dimensional columns.
        
Additional Arguments
^^^^^^^^^^^^^^^^^^^^

If your function requires more arguments than just dataset-bound inputs (column arguments or ``data``),
you can pass them directly as keyword arguments to :py:meth:`evaluate <opencosmo.Dataset.evaluate>`. These
arguments are passed through without modification.

.. code-block:: python

        import opencosmo as oc
        from scipy.stats import norm

        ds = oc.open("haloproperties.hdf5")
        dm_pdf = lambda: norm.rvs(1, 0.25, 1)
        def perturbed_mass(sod_halo_cdelta, sod_halo_mass, dm_simulator):
                # suppose uncertainty increases with mass and decreases with concentration
                dm = dm_simulator()
                mass_perturbation = sod_halo_mass * dm / sod_halo_cdelta
                return mass_perturbation
                


        result = ds.evaluate(perturbed_mass, dm_simulator = dm_pdf)

Note that we also do not set :code:`insert = True` in the call to :py:meth:`evaluate <opencosmo.Dataset.evaluate>`. Instead, the method will simply return the resutlts to us. Additionally, our function returns a single value rather than a dictionary. As a result, the name of the column will be the same as the name of the function.

Vectorizing or Batching Computations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Although the above example will work it involves performing the computation one row at a time, which is very inefficient. We can speed this up in two ways. First, we can generate all the random values ahead of time, rather than making a call to the random number generator at each iteration:
        
.. code-block:: python

        import opencosmo as oc
        from scipy.stats import norm

        ds = oc.open("haloproperties.hdf5")
        dm_vals = lambda: norm.rvs(1, 0.25, len(ds))

         def perturbed_mass(sod_halo_cdelta, sod_halo_mass, dm):
                 mass_perturbation = sod_halo_mass * dm / sod_halo_cdelta
                 return mass_perturbation
                
        result = ds.evaluate(perturbed_mass, dm = dm_vals)

Note: if an external kwarg has the same length as the dataset, OpenCosmo may provide it in a row-wise fashion.
If you need explicit vectorized behavior, set ``vectorize=True``.

However this is still not very efficient. This entire computation can be vectorized by simply doing the computation with the entire columns. Because Astropy columns are just numpy arrays, standard numpy syntax will work without issue. You can request vectorization by simply setting :code:`vectorize = True` in the call to :py:meth:`evaluate <opencosmo.Dataset.evaluate>`:

.. code-block:: python

        import opencosmo as oc
        from scipy.stats import norm

        ds = oc.open("haloproperties.hdf5")
        dm_vals = lambda: norm.rvs(1, 0.25, len(ds))

        def perturbed_mass(sod_halo_cdelta, sod_halo_mass, dm):
                mass_perturbation = sod_halo_mass * dm / sod_halo_cdelta
                return mass_perturbation
        
        result = ds.evaluate(perturbed_mass, dm = dm_vals, vectorize = True)


In some cases you may want to operate on may rows at once, but it would not be feasible to operate on the entire dataset at once. In these cases, you can use the :code:`batch_size` argument to specify the size of batches to be passed to your function. Results will still be collected into a single column as usual.

.. code-block:: python

        import opencosmo as oc
        from scipy.stats import norm

        ds = oc.open("haloproperties.hdf5")
        dm_vals = lambda: norm.rvs(1, 0.25, len(ds))

        def perturbed_mass(sod_halo_cdelta, sod_halo_mass, dm):
                mass_perturbation = sod_halo_mass * dm / sod_halo_cdelta
                return mass_perturbation
        
        result = ds.evaluate(perturbed_mass, dm = dm_vals, batch_size = 100_000)

Setting :code:`batch_size` causes :code:`vectorize` to be ignored. Data will be passed into your function in batches which are *at most* this size. In certain cases they may also be smaller, but they will never be larger.

.. _Evaluated Columns and Unit Conventions:

Evaluated Columns and Unit Conventions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A column inserted with :py:meth:`evaluate <opencosmo.Dataset.evaluate>` is always
evaluated in the unit convention the dataset was in when ``evaluate`` was called. Your
function always receives its inputs in that convention, even if you later change the
dataset's convention with :py:meth:`with_units <opencosmo.Dataset.with_units>` or write
the dataset to disk.

What happens in other conventions depends on what your function returns:

- **Unitless outputs** (plain NumPy arrays, or values that drop their units with
  ``.value``) are stored as they are and never change between conventions. For example,
  ``np.log10(fof_halo_mass.value)`` evaluated in the "comoving" convention is the log of
  the mass in Msun, and keeps those values if you switch to "scalefree", where the mass
  column itself is in Msun/h.
- **Astropy quantity outputs** can convert towards the "physical" convention, but never
  towards a less physical convention than the one they were evaluated in. Their units and
  values are left unchanged in those conventions.

  - Evaluated in "physical": the output is treated as a proper (non-comoving) quantity.
    Its units and values are the same in every convention.
  - Evaluated in "comoving": the output is treated as comoving if any of the length
    inputs are comoving. It is scaled by the scale factor in "physical", and keeps its
    comoving units and values in "scalefree".
  - Evaluated in "scalefree": the same as "comoving", except that factors of little h in
    the output's units are also removed when converting to "comoving" or "physical".

If the inputs to a comoving or scalefree column mix comoving and proper lengths,
OpenCosmo emits a warning and treats the output as comoving.

Explicit unit conversions in effect when ``evaluate`` is called (for example
``with_units(sod_halo_R500c=u.kpc)``) are kept with the column in the same way: the
function always receives ``sod_halo_R500c`` in kpc, even if you later convert the column
to another unit or write the dataset. Conversions applied after ``evaluate`` do not change
the inputs the function receives. Quantity outputs still follow any conversions you apply
to the output column itself.

Building a Dataset from Evaluated Results
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use :py:meth:`evaluate_to_dataset <opencosmo.Dataset.evaluate_to_dataset>` when an
evaluation produces a new table rather than columns aligned with the input dataset.
The function is evaluated immediately, and its NumPy array or Astropy quantity outputs
become the columns of a new in-memory dataset. All outputs must have equal lengths, but
that length does not need to match the input dataset. The new dataset retains the input
dataset's header but does not carry its spatial information.

The function receives data in the source file's baseline unit convention. After the
result is stored in that baseline convention, the new dataset is returned using the
source dataset's current unit convention and blanket unit conversions. Per-column
conversions are not transferred because the evaluation defines a new set of columns.
Astropy quantity outputs become convention-aware columns in the new dataset, while
plain NumPy array outputs are unitless.

With the default row-wise evaluation, each input row may return a different number
of output rows. OpenCosmo concatenates those arrays in input-row order.

This differs from row-wise :py:meth:`evaluate <opencosmo.Dataset.evaluate>` with
``insert=True``. When inserting, an array returned for one input row is treated as
one entry in a multidimensional column, and the per-row arrays are stacked. When
``insert=False`` (including the evaluation performed by ``evaluate_to_dataset``),
the arrays are concatenated instead. To directly return a two-dimensional array in
this mode, return an array shaped ``(1, width)`` for each input row.

.. code-block:: python

        def summary(data):
                return {
                        "minimum": np.array([data["mass"].min()]),
                        "maximum": np.array([data["mass"].max()]),
                }

        summary_dataset = ds.evaluate_to_dataset(summary, vectorize=True)

Evaluating on Structure Collections
-----------------------------------

When working with a :py:class:`StructureCollection <opencosmo.StructureCollection>`, you can use :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>` to perform complex computations involving multiple datasets.


.. code-block:: python

        collection = oc.open("haloproperties.hdf5", "haloparticles.hdf5").take(200)
        def offset(halo_properties, dm_particles):
                dx_fof = (
                    np.mean(dm_particles["x"]) - halo_properties["fof_halo_center_x"]
                )
                dy_fof = (
                    np.mean(dm_particles["x"]) - halo_properties["fof_halo_center_x"]
                )
                dz_fof = (
                    np.mean(dm_particles["x"]) - halo_properties["fof_halo_center_x"]
                )
                dx_sod = np.mean(dm_particles["x"]) - halo_properties["sod_halo_com_x"]
                dy_sod = np.mean(dm_particles["x"]) - halo_properties["sod_halo_com_y"]
                dz_sod = np.mean(dm_particles["x"]) - halo_properties["sod_halo_com_z"]
                dr_fof = np.linalg.norm([dx_fof, dy_fof, dz_fof])
                dr_sod = np.linalg.norm([dx_sod, dy_sod, dz_sod])
                return {"dr_fof": dr_fof, "dr_sod": dr_sod}

        collection = collection.evaluate(
                offset, 
                insert=True, 
                format="numpy",
                dm_particles=["x","y","z"]
                halo_properties=[
                        "fof_halo_center_x",
                        "fof_halo_center_y",
                        "fof_halo_center_z",
                        "sod_halo_com_x",
                        "sod_halo_com_y",
                        "sod_halo_com_z"
                ]
        )

There are two clear differences between this example and the one with a single dataset. First, you must explicitly declare which columns you need from each of the datasets in the collection. The columns are passed as keyword arguments to :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>`. Secondly, the function that does the computation takes the names of the datasets themselves as input parameters, rather than the names of columns. This ensures you can, for example, work with multiple species of particles in a single function even if they have some of the same column names.

You will also notice that we set :code:`format = "numpy"` in the call to :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>`. With this option set, the data will be provided to our function as a dictionary of scalars (for halo_properties) and a dictionary of numpy arrays (for dm_particles). If we had chosen instead :code:`format = "astropy"` (the default), the data would have been provided as a dictionary of astropy quantities and a dictionary of quantity arrays, respectively.

If you have a nested :py:class:`StructureCollection <opencosmo.StructureCollection>`, it will be passed to your function directly. You can still select specific columns from these datasets though:


.. code-block:: python

   oc.open("haloproperties.hdf5", "haloparticles.hdf5", "galaxyproperties.hdf5", "galaxyparticles.hdf5")

   def my_cool_function(halo_properties, dm_particles, galaxies):
        # the "galaxies" argument will be a StructureCollection
        # You can use its data directly, iterate through its galaxies
        # or further filter.
        
        # do fun stuff here.


   collection = collection.evaluate(
        offset, 
        insert=True, 
        format="numpy",
        dm_particles=["x","y","z"],
        halo_properties=[
            "fof_halo_center_x",
            "fof_halo_center_y",
            "fof_halo_center_z",
            "sod_halo_com_x",
            "sod_halo_com_y",
            "sod_halo_com_z"
        ]
        galaxies = {
            "galaxy_properties": ["gal_mass_bar", "gal_mass_star"],
            "star_particles": ["x", "y", "z"]
        }
   )

Using Column Names as Arguments
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

If you do not explicitly list columns, and your function does not take the names of datasets as parameter, OpenCosmo will attempt to infer which columns come from which datasets:

.. code-block:: python

        collection = oc.open("haloproperties.hdf5", "haloparticles.hdf5")

        def gas_fraction(fof_halo_mass, rho, mass):
                return np.sum(mass[rho > 0]) / fof_halo_mass

        collection = collection.with_datasets(["halo_properties", "gas_particles"])
        collection = collection.evaluate(gas_fraction, insert=True)

Columns from the halo or galaxy properties are passed as single values, and columns from other datasets are passed as arrays that hold the rows belonging to the current structure. Columns in nested collections can be used as well. For example, :code:`gal_mass_star` gives the stellar masses of every galaxy in the halo. The results are inserted into the halo or galaxy properties dataset.

A column name can appear in more than one dataset. For example, every particle species has an :code:`x` column. In that case, :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>` raises an error instead of guessing. You can remove the datasets you don't need with :py:meth:`with_datasets <opencosmo.StructureCollection.with_datasets>`, as above, or use dataset names as arguments to say exactly where each column comes from.

Evaluating on a Single Dataset in a Structure Collection
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

You can evaluate on individual datasets in the structure collection either in a structure-by-structure fashion, or in one go. For example, suppose you wanted to run a novel clustering algorithm on the star particles in a halo collection, but you only care about clustering within the individual halos:

.. code-block:: python

        collection = oc.open("haloproperties.hdf5", "haloparticles.hdf5")

        def cluster_id(x, y, z):
                num_clusters = 10
                np.random.randint(0, 10, len(x))
                
        collection.evaluate(cluster_id, dataset = "star_particles", insert=True)

The coordinates of the star particles will be provided to the function on a structure-by-structure basis. Each star particle in your star_particles dataset will now have a cluster id that is local to its halo. Obviously this is not a good clustering algorithm, but you can replace it with whatever you want (k-means, DBSCA, FoF). Note that the function follows the same rules as if we we're calling :code:`evaluate` on the dataset itself. The required columns are determined from the function arguments.

Note that for now, we only support this type of workflow if the function only depends on data from the dataset it will be insrted into. We expect this to change in the future.


You may also want to do an evaluation on an individual dataset that without worrying about chunking by structure. Suppose you have a structure collection, and as part of a longer, more-complex analysis you want compute the perturbed mass we saw in the :ref:`previous example <Vectorizing or Batching Computations>`. You can accomplish this by instead using :py:meth:`evaluate_on_dataset <opencosmo.StructureCollection.evaluate_on_dataset>`

.. code-block:: python

        import opencosmo as oc
        from scipy.stats import norm

        collection = oc.open("haloproperties.hdf5", "haloparticles.hdf5")
        dm_vals = lambda: norm.rvs(1, 0.25, len(ds))

        def perturbed_mass(sod_halo_cdelta, sod_halo_mass, dm):
                mass_perturbation = sod_halo_mass * dm / sod_halo_cdelta
                return mass_perturbation
        
        result = collection.evaluate_on_dataset(perturbed_mass, dataset = "halo_properties", insert = True, vectorize = True, dm = dm_vals)

Notice that because we are operating on a single dataset, the format of the function looks exactly as if we were evaluating on a single dataset. If you only care about the result, you could also evaluate on the dataset directly:

.. code-block:: python

        result = collection["halo_properties"].evaluate_on_dataset(perturbed_mass, vectorize = True, dm = dm_vals)

However if you try to do the above while inserting the values

.. code-block:: python

        new_halo_properties = collection["halo_properties"].evaluate_on_dataset(perturbed_mass, insert = True, vectorize = True, dm = dm_vals)

the return value will be a new dataset with the new :code:`perturbed_mass` column, but it will be not be part of the collection. By using :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>` on the structure collection directly, the result will be a new structure collection with the new column.


Evaluating on Lightcones and Simulation Collections
---------------------------------------------------

Using :py:meth:`Lightcone.evaluate <opencosmo.Lightcone.evaluate>` is identical to using :py:meth:`Dataset.evaluate <opencosmo.Dataset.evaluate>`. Although OpenCosmo represents lighcones internally as a collection of :py:class:`Datasets <opencosmo.Dataset>`, the details of broadcasting over these datasets are handled for you.

When ``insert=False``, results from the underlying datasets are concatenated by default. Set ``combine_mode`` to ``"sum"``, ``"prod"``, or ``"avg"`` to combine those results element-wise instead. These modes require every underlying result to have the same length. Averages are weighted by the number of rows in each underlying dataset. :py:func:`opencosmo.analysis.reduce` selects the matching mode automatically when reducing a lightcone.

Using :py:meth:`SimulationCollection.evaluate <opencosmo.SimulationCollection.evaluate>` should also feel very familiar. However if you plan to provide arguments on a per-dataset basis (i.e. an extra numpy array that is used in the calculation) these arguments must be provided as a dictionary with the same keys as the names of the dataset in the :py:class:`SimulationCollection <opencosmo.SimulationCollection>`. For example:

.. code-block:: python

        collection = oc.open("haloproperties_multi.hdf5")

            def fof_px(fof_halo_mass, fof_halo_com_vx, random_value, other_value):
                return fof_halo_mass * fof_halo_com_vx * random_value / other_value

            random_data = {
                key: np.random.randint(0, 10, len(ds)) for key, ds in collection.items()
            }
            random_val = {
                key: np.random.randint(1, 100, 1) for key in collection.keys()
            }

            output = collection.evaluate(
                fof_px,
                vectorize=True,
                insert=False,
                format="numpy",
                random_value=random_data,
                other_value=random_val,
            )

A :py:class:`SimulationCollection <opencosmo.SimulationCollection>` can contain :py:class:`Datasets <opencosmo.Dataset>` or other collections. Besides arguments that are provided on a per-argument basis as discussed above, everything passed into this function will be passed directly into the :code:`evaluate` method of the underlying object.

Evaluating Without Return Values
--------------------------------

It is also possible to pass a function that returns None. Such a function could be used, for example, to produce a series of plots that are saved to disk:

.. code-block:: python

        import matplotlib.pyplot as plt
        from pathlib import Path

        halos = oc.open("haloproperties.hdf5", "sodproperties.hdf5")
        halos = halos.filter(oc.col("fof_halo_mass") > 1e14).take(10)
        output_path = Path("my_plots/profiles/")

        def plot_profiles(halo_properties, halo_profiles, output_path)
                plot_output_path = output_path / f"{halo_properties["fof_halo_tag"]}.png"
                dm_count = halo_profiles["sod_halo_bin_count"]*halo_profiles["sod_halo_bin_cdm_fraction"]
                plt.figure()
                plt.scatter(halo_profiles["sod_halo_bin_radius"], dm_count)
                plt.savefig(plot_output_path)

        halos.evaluate(
                plot_profiles,
                halo_properties=["fof_halo_tag"],
                halo_profiles=["sod_halo_bin_count, sod_halo_bin_cdm_fraction", "sod_halo_bin_radius"],
                output_path=output_path
        )

Stateful Computations
---------------------

Some computations may be *stateful*, meaning that the result of a computation on a given row in your dataset may affect the way the computation is performed on a later row. An example could include a machine learning model that is learning a distribution of halo profiles from a large number of examples.

In cases like these, the stateful part of the computation should be passed into :py:meth:`evaluate <opencosmo.StructureCollection.evaluate>` as a keyword argument, and mutated inside the provided function. OpenCosmo simply passes the keyword argument along to the eavluated function, so any mutated state will persist between function calls.


Performance Note
----------------

Evaluations on individual datasets (and lightcones) are lazy, whether processed through :code:`evaluate` or a StructureCollection's :code:`evaluate_on_dataset` method. Evaluations on StructureCollections that involve multiple datasets are performed eagerly. 
