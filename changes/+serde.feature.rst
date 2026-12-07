Added ``opencosmo.serde``, which describes transformations of ``Dataset``,
``Lightcone``, and ``StructureCollection`` as validated, JSON-serializable messages
generated from their method signatures. ``opencosmo.serde.execute_message`` parses a
decoded JSON message for an OpenCosmo object and applies it. It returns a
``MessageError`` when the message is invalid, does not apply to the object, or the
operation fails. ``opencosmo.serde.summarize`` returns a ``ResultMessage`` describing
the resulting object's length, columns, and child datasets.
