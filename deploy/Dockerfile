# python:3.12-slim-bookworm, pinned by the digest of its multi-arch image index (amd64 and arm64),
# so a rebuild gets the same base image. To move it: look up the tag's current index digest and
# update both the tag in this comment and the digest (in both stages).

# -- Rust data plane: brahma-expertd and brahma._native, built as install.sh builds them ----------
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df AS native
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
# The pinned, checksum-verified rustup of install.sh; the toolchain itself is native/rust-toolchain.toml's.
ARG RUSTUP_VERSION=1.29.3
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN set -eu; arch="$(uname -m)"; \
    case "$arch" in \
      x86_64) sum=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55 ;; \
      aarch64) sum=9f608c142e0e38a78957d0661ba1dfaf0b6fb37184cfaa4b9a0aa57af6184282 ;; \
      *) echo "no pinned rustup for $arch"; exit 1 ;; \
    esac; \
    curl -fsSL "https://static.rust-lang.org/rustup/archive/$RUSTUP_VERSION/$arch-unknown-linux-gnu/rustup-init" -o /tmp/rustup-init; \
    echo "$sum  /tmp/rustup-init" | sha256sum -c -; \
    chmod +x /tmp/rustup-init; \
    /tmp/rustup-init -y --quiet --profile minimal --default-toolchain none --no-modify-path; \
    rm /tmp/rustup-init
# maturin (the Rust-to-Python wheel builder), hash-checked from native/maturin.lock
COPY native/maturin.lock /build/native/maturin.lock
RUN pip install --no-cache-dir --require-hashes -r /build/native/maturin.lock
COPY proto /build/proto
COPY native /build/native
WORKDIR /build/native
RUN cargo build --release -p brahma-dataplane --bin brahma-expertd \
    && maturin build --release -m py/Cargo.toml -i python3 -o /build/wheels \
    && mkdir -p /build/out \
    && python -c "import glob, sys, zipfile; z = zipfile.ZipFile(glob.glob('/build/wheels/brahma_native-*.whl')[0]); [z.extract(n, '/build/out') for n in z.namelist() if n.startswith('brahma/_native')]"

# -- the node -----------------------------------------------------------------------------------
FROM python:3.12-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
# Every Python dependency at the version and hash in requirements.lock, as install.sh does: the lock
# pins torch==X+cpu, which only the PyTorch CPU index serves; the rest comes from PyPI. A package or
# file that is not in the lock is refused.
COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu \
      -r /app/requirements.lock
# brahma-expertd next to the interpreter (/usr/local/bin/python), the first place
# expertd.find_binary looks; brahma._native next to the brahma package it extends.
COPY --from=native /build/native/target/release/brahma-expertd /usr/local/bin/brahma-expertd
COPY brahma /app/brahma
COPY --from=native /build/out/brahma/ /app/brahma/
CMD ["python", "-m", "brahma.node", "--help"]
