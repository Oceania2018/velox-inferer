# Build from source

Most people should use the [Docker image](./getting-started). Build from source to run velox
without Docker or to change it.

## Requirements

- Rust 1.80 or later
- For GPUs, the CUDA toolkit: 12.8 or later for RTX 50 cards. 13.1 is the version velox is
  tested with.

## Build

```bash
git clone https://github.com/Oceania2018/velox-inferer.git
cd velox-inferer
git checkout rtx-5090-32g      # the branch for your card
cargo build --release --features cuda
```

The binary is `target/release/velox`. Without `--features cuda` it runs on the CPU only.

To read AVIF images as well, install `libdav1d` and add the feature:

```bash
cargo build --release -p velox-cli --features velox-cli/cuda,velox-cli/avif
```

## Build in a container

If you do not want to install CUDA and Rust, `scripts/dev.sh` runs any command in a container that
has both:

```bash
docker build -f docker/dev.Dockerfile -t velox-dev .
scripts/dev.sh cargo build --release --features cuda
```

With this script the binary is in `target/linux/release/`.

## Check the build

```bash
velox devices      # your GPU, its profile and the branch tuned for it
velox selftest     # compares the GPU's results with the CPU reference
```

Run `velox selftest` after building for a new card or CUDA version. It needs no model weights.
