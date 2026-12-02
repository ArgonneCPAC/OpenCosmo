Filters now accept a derived column expression on the right-hand side of a comparison,
such as ``oc.col("a") < 2 * oc.col("b")``. Previously this raised an ``AssertionError``.
