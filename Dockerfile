# syntax=docker/dockerfile:1

# The base image bundles MPICH, a uv-managed Python environment with mpi4py, and
# h5py compiled against parallel HDF5. It is built for linux/amd64 and
# linux/arm64. See https://github.com/astropatty/parallel-hdf5.
#
# Tag format is mpich<major>-py<python>, e.g. mpich4-py3.13 -> MPICH 4.1.2,
# CPython 3.13, HDF5 2.1.1.
#
# It also carries compilers, static libraries, and a uv cache, so it is only used
# to build. The final stage copies the runtime pieces onto a clean Ubuntu image,
# which must be the same Ubuntu release as the base image (glibc compatibility).
ARG BASE_IMAGE=docker.io/astropatty/parallel-h5py:mpich4-py3.13
ARG RUNTIME_IMAGE=docker.io/library/ubuntu:24.04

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

# Drop static libraries and debug symbols from the trees copied below.
RUN set -eux; \
    find /mpich/install /usr/local -name '*.a' -delete; \
    rm -rf /mpich/install/share/man /mpich/install/share/doc; \
    strip --strip-unneeded /mpich/install/lib/libmpi*.so.*.*.*

WORKDIR /app/opencosmo
COPY . .

# h5py and mpi4py are already installed (compiled against the container's
# parallel HDF5 and MPICH); uv pip leaves those satisfied requirements untouched.
# The hdf5plugin filters ship with debug symbols that dominate their size.
RUN --mount=type=cache,target=/root/.cache/uv \
    set -eux; \
    PATH="/opt/cargo/bin:$PATH" uv pip install .; \
    find /opt/venv -path '*/hdf5plugin/plugins/*.so' -exec strip --strip-unneeded {} +

FROM ${RUNTIME_IMAGE}

RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
      ca-certificates libatomic1 libgomp1 libstdc++6 zlib1g; \
    rm -rf /var/lib/apt/lists/*

# These paths are baked into rpaths, the virtual environment, and the MPI
# wrappers, so they must match the base image.
COPY --from=build /mpich/install /mpich/install
COPY --from=build /usr/local /usr/local
COPY --from=build /root/.local/share/uv/python /root/.local/share/uv/python
COPY --from=build /opt/venv /opt/venv
RUN ldconfig

ENV VIRTUAL_ENV=/opt/venv \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    LD_LIBRARY_PATH=/mpich/install/lib \
    PATH=/opt/venv/bin:/mpich/install/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

WORKDIR /app
