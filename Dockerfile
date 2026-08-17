FROM ubuntu:24.04@sha256:561618e2c15bf2397621dd04f96926663a3b5616c189cf7e38db7e82f5c538ea

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG http_proxy
ARG https_proxy
ARG HTTP_PROXY
ARG HTTPS_PROXY

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      bash \
      binutils-riscv64-linux-gnu \
      build-essential \
      ca-certificates \
      clang \
      cmake \
      creduce \
      csmith \
      curl \
      diffutils \
      findutils \
      gawk \
      gcc-riscv64-linux-gnu \
      git \
      libc6-dev-riscv64-cross \
      libc6-riscv64-cross \
      libcsmith-dev \
      libgcc-s1-riscv64-cross \
      python3 \
      qemu-user \
    && rm -rf /var/lib/apt/lists/*

ARG YARPGEN_COMMIT=2d09a39bd13903b6163753e31180099312328afa
RUN git init /tmp/yarpgen && \
    git -C /tmp/yarpgen remote add origin https://github.com/intel/yarpgen.git && \
    git -C /tmp/yarpgen fetch --depth 1 origin "${YARPGEN_COMMIT}" && \
    git -C /tmp/yarpgen checkout --detach FETCH_HEAD && \
    SOURCE_DATE_EPOCH=1786644971 cmake \
      -S /tmp/yarpgen \
      -B /tmp/yarpgen/build \
      -DCMAKE_BUILD_TYPE=Release && \
    SOURCE_DATE_EPOCH=1786644971 cmake --build /tmp/yarpgen/build --parallel --target yarpgen && \
    install -m 0755 /tmp/yarpgen/build/yarpgen /usr/local/bin/yarpgen && \
    rm -rf /tmp/yarpgen

ENV RUSTUP_HOME=/usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo
ENV PATH=/usr/local/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --default-toolchain 1.85.0 && \
    rustup component add rustfmt clippy

RUN mkdir -p /cargo-home && chmod 0777 /cargo-home
ENV CARGO_HOME=/cargo-home
WORKDIR /cargo-fetch
COPY Cargo.toml Cargo.lock ./
RUN cargo fetch --locked && chmod -R a+rwX /cargo-home
ENV QEMU_RISCV64=/usr/bin/qemu-riscv64
ENV RISCV_SYSROOT=/usr/riscv64-linux-gnu
ENV RISCV_GCC=/usr/bin/riscv64-linux-gnu-gcc
ENV RISCV_BINUTILS_DIR=/usr/riscv64-linux-gnu/bin
ENV RISCV_MARCH=rv64gc
ENV RISCV_MABI=lp64d
ENV HOST_CLANG=/usr/bin/clang
ENV CSMITH=/usr/bin/csmith
ENV CSMITH_INCLUDE=/usr/include/csmith
ENV YARPGEN=/usr/local/bin/yarpgen
ENV CREDUCE=/usr/bin/creduce
RUN test -r "${CSMITH_INCLUDE}/csmith.h"

WORKDIR /w
