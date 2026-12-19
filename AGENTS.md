# TensorFold (2× DGX Spark DeepSeek-V4.1-Flash Fork)

Audited Zig/CUDA TensorFold fork (`v1214-spark-rc2.3`) for `DeepSeek-V4.1-Flash-1214` on 2× NVIDIA DGX Spark (GB10, `sm_121`), carrying Direct-FP8 37L MoE kernels, opt-in multi-depth `D = 1, 2, 3` adaptive looping & tree verification, on-demand KV-slab growth/relocation, `512`-token prompt-cache/spill alignment, `1214` grounding boundaries, and reproducible Podman/Docker container builds.

## Build, test, lint

- Host unit tests (Zig `0.17.0`, no GPU required):
  - `zig build test`
  - `ZIG=zig zig/tests/server/zig_test.sh`
  - `zig test -lc zig/src/families/dsv41/tree_spec.zig`
  - `zig test -lc zig/src/families/dsv41/graph_cache.zig`
- Build all 11 external `sm_121` runtime CUDA fatbins with zero-spill/zero-FP64 `cuobjdump` audit:
  - `tools/dsv41-zig/build_spark_kernels.sh zig-out/kernels`
- Cross-compile or native-compile serving binaries (`tensorfold-native`, `tf-dsv41-lanes`, `tf-dsv41-rank-cache`, `tf-dsv41-tfq3-check`):
  - `zig build -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=fast --prefix /opt/tensorfold install native`
- Build reproducible OCI container image (Podman default, Docker compatible):
  - `podman build -f Containerfile --build-arg TF_FORK_TAG=v1214-spark-rc2.3 -t tensorfold-dsv41:v1214-spark-rc2.3 .`

## Conventions

- Keep every optimization gated behind an explicit `TF_DS_*` environment flag with bit-exact fallback when disabled.
- All `sm_121` CUDA fatbins compiled by `tools/dsv41-zig/build_spark_kernels.sh` must pass zero-stack, zero-spill, zero-FP64 SASS checks.
- Preserve Apache-2.0 attribution (`LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`, `tools/dsv41-zig/ATTRIBUTION.md`).
- Zero workstation home paths, private IPs, secrets, or AI co-author trailers in committed files or commit messages.

## Gotchas

- Requires exact Zig `0.17.0` (`.zig-version` enforced at comptime in `build.zig`).
- `TF_DS_TREE_MVT_KEYED=1` is Depth-2 / `<= 2` streams only; keep `TF_DS_TREE_MVT_KEYED=0` for Depth-1 (`4` streams) and `D = 3` (`TF_DS_R63B_TREE3=1`).
- `TF_DS_R63B_TREE3=1` requires a native 3-pass `1214` loop adapter (`passes >= 3`, `control=false`), `TF_DS_TREE_MVT_DEPTH=1`, and calibrated `TF_DS_TREE_MVT_T3_{BASE,DELTA}`.
- `TF_RDMA_NAP_US` must be `>= 1` (`0` fails with `BadRdmaNap`); keep `TF_DS_RDMA_CPUS=0` on GB10.
- `TF_CUDA_CARVEOUT` (`spark-attic`) is an upstream `v1.4+` paged-KV allocator feature and is not used by this `dsv41/` contiguous-arena fork (Direct-FP8 37L MoE already leaves `16+ GiB`/node clean idle UMA).

## Pointers

- Provenance & upstream `v1.4`–`v1.4.2` audit: `docs/PROVENANCE_AND_UPSTREAM_AUDIT.md`
- Container build recipe: `Containerfile` and `tools/dsv41-zig/build_spark_kernels.sh`
- Contributor exactness & precision gates: `CONTRIBUTING.md`
- License & third-party notices: `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md`
