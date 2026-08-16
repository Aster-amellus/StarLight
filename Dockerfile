FROM ubuntu:24.04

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
      curl \
      diffutils \
      findutils \
      gawk \
      gcc-riscv64-linux-gnu \
      libc6-dev-riscv64-cross \
      libc6-riscv64-cross \
      libgcc-s1-riscv64-cross \
      python3 \
      qemu-user \
    && rm -rf /var/lib/apt/lists/*

ENV RUSTUP_HOME=/usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo
ENV PATH=/usr/local/cargo/bin:${PATH}
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | \
    sh -s -- -y --profile minimal --default-toolchain 1.85.0 && \
    rustup component add rustfmt clippy

RUN mkdir -p /cargo-home && chmod 0777 /cargo-home
ENV CARGO_HOME=/cargo-home
ENV QEMU_RISCV64=/usr/bin/qemu-riscv64
ENV RISCV_SYSROOT=/usr/riscv64-linux-gnu
ENV RISCV_GCC=/usr/bin/riscv64-linux-gnu-gcc
ENV RISCV_BINUTILS_DIR=/usr/riscv64-linux-gnu/bin
ENV RISCV_MARCH=rv64gc
ENV RISCV_MABI=lp64d

WORKDIR /w
