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



