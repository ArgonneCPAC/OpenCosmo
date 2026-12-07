# Data conventions: columns, sentinels, and coordinates

File schemas and units vary by data product. Inspect `descriptions`, `units`,
and header exports before relying on the notes below. These are common HACC
conventions, not a replacement for metadata.

## Mass definitions and concentration

- `fof_halo_mass` is the friends-of-friends mass.
- The spherical-overdensity masses are distinct columns:
  `sod_halo_mass` is M200c, `sod_halo_M200m`, `sod_halo_M500c`,
  `sod_halo_MVir`, etc. The description names the overdensity definition.
- `sod_halo_cdelta` is the NFW-fit concentration for the 200c SO definition.
  Pair it with `sod_halo_mass` (M200c), not `fof_halo_mass` or `M500c`, unless
  the science explicitly calls for a different mass.
- `sod_halo_cdelta_error` is the fit-error column; check the descriptions of
  both columns rather than inferring that `cdelta` alone is fit quality.

## Sentinel values

Unresolved SO quantities and failed fits are generally flagged by
**non-positive values**, and concentrations can also have implausibly large
values for failed fits. Filter with `> 0` (and a physical upper bound when
appropriate), not by testing one exact sentinel:

```python
c = oc.col("sod_halo_cdelta")
c_err = oc.col("sod_halo_cdelta_error")
good = sample.filter(
    oc.col("sod_halo_M500c") > 0,
    c > 1,
    c < 30,
    c_err > 0,
    c_err / c < 1,
)
```

Do not compare against a raw sentinel such as `-101` after changing unit
conventions: unit conversion also converts the sentinel. For example,
`-101 solMass / littleh` in scalefree becomes about `-149.28 solMass` in
comoving.

`analysis.statistics` applies its built-in `filter_bad` masks automatically to
recognized columns (for example `sod_halo_mass > 0`). Custom callbacks and
expressions should still apply the masks explicitly. Note that filtering a
sample before a reduction changes the population being reduced.

## Radial profile bins

`haloprofiles` columns are linked to halo properties. In this test data:

- `sod_halo_bin_radius` is the **radius upper edge** of the bin (bin 0 starts
  at 0), not a bin centre. Account for that when converting to `r/R500c` or
  differencing a cumulative profile.
- `sod_halo_bin_count` is the number of particles in the bin and
  `sod_halo_bin_mass` is the total mass in the bin.

Use `descriptions` to confirm these semantics for other profile columns. In a
per-structure `evaluate`, profile columns arrive as `(1, n_bins)` arrays; use
`np.ravel`. See [StructureCollection](types/structure_collection.md) and the
[stacked-profile recipe](analysis/recipes.md).

## Units and conventions by product

The file's base convention is in `ds.header.file.unit_convention`; the current
per-column units are in `ds.units` after `with_units`. HACC files commonly open
in comoving units even when their base is scalefree.

- Mass functions and other number densities usually want **scalefree** units
  (`Msun/h`, `Mpc/h`) so mass and volume use the same h scaling. Obtain the box
  size from `header.parameters["simulation"]["box_size"]` after selecting the
  convention, and cube it only after checking its unit.
- Observed sizes and baryon fractions usually want **physical** units.
- Small-scale lengths (kiloparsec or smaller) and `ebh` are physical unless
  explicitly marked comoving; velocities in km/s remain comoving. See
  [with_units](api/with_units.md).
- For logarithmic columns, keep `dex`/`mag` units when doing unit-aware
  arithmetic, or switch to `with_units("unitless")` when thresholds and
  histogram edges should be plain log10 numbers. See
  [statistics](analysis/statistics.md).

## Lightcone geometry

See [Lightcone](types/lightcone.md#geometry-and-coordinates): positions are
observer-centred, `chi` is not unit-aware, and `theta`/`phi` are radians. Use
`redshift`, `ra`/`dec`, and unit-aware coordinate norms for cosmology and
sky operations.
