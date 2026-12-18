# syntax=docker/dockerfile:1

# The base image is a slim runtime bundling MPICH, uv, and a uv-managed Python
# environment with mpi4py and h5py compiled against parallel HDF5. It is built for
# linux/amd64 and linux/arm64. See https://github.com/astropatty/parallel-hdf5.
#
# Tag format is mpich<major>-py<python>, e.g. mpich4-py3.13 -> MPICH 4.1.2,
# CPython 3.13, HDF5 2.1.1.
ARG BASE_IMAGE=docker.io/astropatty/parallel-h5py:mpich4-py3.13

FROM ${BASE_IMAGE} AS build

# opencosmo ships a compiled Rust extension (maturin / pyo3), so building it from
# source needs a C toolchain plus a Rust toolchain.
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends build-essential ca-certificates curl patchelf; \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --no-modify-path --profile minimal; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app/opencosmo
COPY . .

# h5py, mpi4py, and numpy are already in the base image and must stay untouched.
# Everything the install adds is collected in /added, so that the final image does
# not store the base environment twice.
#
# The hdf5plugin filters ship with debug symbols that dominate their size. Test
# suites are dropped, except astropy.tests, which astropy imports at runtime.
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eux; \
    list_files() { find "$VIRTUAL_ENV" \( -type f -o -type l \) | sort; }; \
    list_files > /tmp/before; \
    uv pip freeze > /tmp/base-packages; \
    PATH="/opt/cargo/bin:$PATH" uv pip install --link-mode=copy --constraint /tmp/base-packages .; \
    site_packages="$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')"; \
    find "$site_packages/astropy" "$site_packages/healpy" -mindepth 2 -type d -name tests -prune -exec rm -rf {} +; \
    rm -rf "$site_packages/healpy/test"; \
    list_files > /tmp/after; \
    comm -13 /tmp/before /tmp/after > /tmp/added; \
    grep '\.so$' /tmp/added | xargs strip --strip-unneeded; \
    mkdir /added; \
    tar -cf - -T /tmp/added | tar -xf - -C /added

FROM ${BASE_IMAGE}

# Certificates are needed for astropy downloads (e.g. IERS tables).
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends ca-certificates; \
    rm -rf /var/lib/apt/lists/*

COPY --from=build /added /

# Fail the build, rather than the user, if the base image and the files above do
# not fit together.
RUN PYTHONDONTWRITEBYTECODE=1 python -c "import h5py, hdf5plugin, healpy, healsparse, mpi4py.MPI, opencosmo; assert h5py.get_config().mpi; assert h5py.h5z.filter_avail(h5py.h5z.FILTER_DEFLATE), 'HDF5 was built without gzip support'"

WORKDIR /app
