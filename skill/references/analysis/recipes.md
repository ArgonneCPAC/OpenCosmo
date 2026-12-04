# Analysis recipes

Patterns for common multi-step analyses. Adapt column names to the open
object's `columns` and `descriptions`. Each recipe keeps computation in
OpenCosmo where practical and materializes only the final table.

## Number density from a snapshot

Use the **scalefree** convention so masses (`Msun/h`) and volume (`(Mpc/h)^3`)
share h scaling. Get the box size from the same convention, not from a literal.

```python
import numpy as np
from opencosmo.analysis.statistics import hist1d

ds = oc.open("haloproperties.hdf5").with_units("scalefree")
mass = oc.col("fof_halo_mass")
sample = ds.filter(mass > 10**11)

box = sample.header.parameters["simulation"]["box_size"]  # Mpc / h
volume = box**3
unit = sample.units["fof_halo_mass"]  # solMass / littleh

m_max = sample.select(m_max=mass.max()).get_data()
log_edges = np.arange(11.0, np.log10(m_max.to_value(unit)) + 0.2, 0.2)
edges = 10**log_edges * unit
counts, edges = hist1d(sample, "fof_halo_mass", bins=edges)
dn_dlogm = counts / volume / 0.2
```

The last bin includes its upper edge, so include the maximum mass in the edge
construction rather than relying on `np.arange` to cover it.

## Fractions in bins

Use two histograms with **identical edges** to get numerator and denominator
counts, then form the fraction. This avoids materializing rows just to compute
the fraction.

```python
from opencosmo.analysis.statistics import hist1d

n_all, edges = hist1d(population, "logsm_obs", bins=logsm_edges)
n_q, _ = hist1d(population.filter(quiescent), "logsm_obs", bins=edges)
fraction = np.divide(
    n_q, n_all, out=np.full(n_all.shape, np.nan, float), where=n_all > 0
)
```

For log-unit columns in Diffsky, use `with_units("unitless")` first so
`logsm_edges` are plain log10 values. Use the same convention for the masks.

## Top-N structures and member aggregation

Sort and take on the properties dataset, then evaluate per structure. Linked
columns are arrays for that object's rows, so a member-galaxy aggregation needs
no manual tag join.

```python
collection = oc.open(*files).with_datasets(["halo_properties", "galaxies"])
top = collection.sort_by("fof_halo_mass", invert=True).take(20, at="start")


def bcg_fraction(gal_mass_star):
    masses = np.asarray(gal_mass_star, dtype=float)
    masses = masses[np.isfinite(masses) & (masses > 0)]
    total = masses.sum()
    return {
        "n_galaxies": len(masses),
        "bcg_fraction": masses.max() / total if total > 0 else np.nan,
    }


result = top.evaluate(bcg_fraction, format="numpy")
table = (
    result["halo_properties"]
    .select("fof_halo_mass", "n_galaxies", "bcg_fraction")
    .get_data(format="astropy", unpack=False)
)
```

After `with_datasets(["halo_properties", "galaxies"])`, the unique
`gal_mass_star` argument is inferred from the nested galaxy collection. If a
name exists in more than one dataset, narrow with `with_datasets` or use
explicit dataset arguments.

## Stacked radial profiles

Open properties and profiles together so each profile stays linked to its own
halo. Interpolate onto a common scaled grid inside a per-structure callback,
and return NaN outside the measured radii so those points are excluded rather
than extrapolated.

```python
collection = oc.open("haloproperties.hdf5", "haloprofiles.hdf5")
clusters = collection.with_units("physical").filter(oc.col("sod_halo_M500c") > 1e14)
x_grid = np.geomspace(0.1, 2.0, 25)


def scaled_pressure(
    sod_halo_bin_radius, sod_halo_bin_gas_pthermal, sod_halo_R500c, x_grid
):
    radius = np.ravel(sod_halo_bin_radius.to_value("Mpc"))
    pressure = np.ravel(sod_halo_bin_gas_pthermal.to_value("keV/cm3"))
    x = radius / sod_halo_R500c.to_value("Mpc")  # radius is the bin UPPER EDGE
    good = np.isfinite(x) & np.isfinite(pressure) & (x > 0) & (pressure > 0)
    if good.sum() < 2:
        return {"p_scaled": np.full(len(x_grid), np.nan)}
    order = np.argsort(x[good])
    log_p = np.interp(
        np.log10(x_grid),
        np.log10(x[good][order]),
        np.log10(pressure[good][order]),
        left=np.nan,
        right=np.nan,
    )
    return {"p_scaled": 10**log_p}


profiles = clusters.evaluate(scaled_pressure, x_grid=x_grid)["halo_properties"]
data = profiles.select("p_scaled").get_data("numpy", wrap_single=True)["p_scaled"]
median = np.nanmedian(data, axis=0)
```

Property arguments arrive as scalars; profile arguments arrive as `(1,
n_bins)` arrays. If a profile column should be a mass-weighted or volume-weighted
average, check its description rather than assuming.

## Aperture measurements on a HEALPix map

For a small number of positions, query pixel-center values with `raw`. Avoid
requesting a full-sky `"healpix"` array just to sample a few apertures.

```python
map_data = oc.open("map.hdf5").select("tsz")
for ra, dec in positions:
    pixels, values = map_data.bound(
        oc.make_cone((float(ra), float(dec)), 5 * u.arcmin)
    ).get_data("raw")
    mean_y = np.mean(values["tsz"])
```

`bound` uses pixel centers by default; `inclusive=True` also keeps overlapping
pixels. For image cutouts around many catalog objects, open the map alongside
the lightcone and use `Lightcone.cutouts`; it produces resampled TAN image
HDUs, one per selected map column, rather than exact pixel-center aperture
values.

Before stacking map values on catalog objects, verify that the catalog and map
`header.parameters["simulation"]["name"]` (and cosmology) agree. A mismatch
means there is no physical cross-correlation to measure.

## Paired power-spectrum ratios

Select matching components and steps/redshifts, then compare `k`,
`n_modes`, and simulation box sizes before forming a ratio. In scalefree units,
`k` is in h/Mpc and `P` in `(Mpc/h)^3`.

For a hydro/gravity-only pair with shared initial conditions, use the
`n_modes` and `parameters["k_max"]` cuts described in
[PowerSpectrum](../types/power_spectrum.md#errors-and-paired-simulations),
not independent `return_error` propagation.
