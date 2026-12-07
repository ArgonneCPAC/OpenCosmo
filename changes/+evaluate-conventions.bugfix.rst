Columns inserted with ``evaluate`` are now always evaluated in the unit convention and
explicit unit conversions that were active when ``evaluate`` was called, including after ``with_units`` and when written
with ``oc.write``. Written values now match the values returned by ``get_data`` whether
or not the data was cached, and unit-carrying outputs only convert towards the physical
convention. Files written with earlier versions may contain different values for these
columns.
