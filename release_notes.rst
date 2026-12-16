opencosmo 1.5.2 (2026-12-16)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Improvements
^^^^^^^^^^^^

- Reduced the size of the published container image by roughly 75% by moving to a multi-stage build. The image no longer includes compilers, static libraries, or the OpenCosmo source tree.


Miscellaneous
^^^^^^^^^^^^^

- Log in to Docker Hub before setting up Buildx in CI, so that pulling the BuildKit image is not subject to anonymous rate limits.



