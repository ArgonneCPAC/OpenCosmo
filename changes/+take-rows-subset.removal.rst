``take_rows`` on datasets, lightcones, structure collections, simulation collections, and
HEALPix maps now selects a subset of rows. Rows may be given in any order, but the result
keeps the object's own row order (its sort order, if sorted), and repeated rows raise a
``ValueError``. Previously an unsorted ``Dataset`` returned rows in the order given and kept
duplicates, while an unsorted ``Lightcone`` silently dropped rows given out of order.
