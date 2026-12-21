# Podman-first, Docker-compatible OCI build recipe for TensorFold (v1214-spark fork)
# targeting DeepSeek-V4.1-Flash-1214 on 2x NVIDIA DGX Spark (GB10, sm_121).
#
# Builds 100% from audited source (zero prebuilt host binaries or legacy /bin-r* mounts):
#   - /opt/tensorfold/native/bin/tensorfold-native  (rank 0 HTTP server + CUDA engine)
#   - /opt/tensorfold/bin/tf-dsv41-lanes            (rank 1 TP=2 follower)
#   - /opt/tensorfold/bin/tf-dsv41-rank-cache       (offline CPU rank-cache builder)
#   - /opt/tensorfold/bin/tf-dsv41-tfq3-check       (Direct-FP8 / TFQ3 seam verifier)
#   - /opt/tensorfold/kernels/dsv41_*.fatbin        (all 12 audited sm_121 runtime fatbins)
#   - /opt/tensorfold/tools/inputs/{make_token_map.py,make_rope.py,make_bias_vl.py}
#
# Build (Podman default):
#   podman build -f Containerfile -t localhost/tensorfold-dsv41:v1214-spark-rc2.5 .
# Build (Docker compatible):
#   docker build -f Containerfile -t localhost/tensorfold-dsv41:v1214-spark-rc2.5 .
#
# No GPU is required during image build (CPU-only nvcc + Zig compilation).

ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:26.07-py3
ARG ZIG_VERSION=0.17.0
ARG ZIG_SHA256_AARCH64=9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8
ARG ZIG_SHA256_X86_64=1cbe9df9f27e6b78d14ccbca43b6703a404ef79ef1c463de901d7f088d4e2026
ARG ZIG_MIRRORS="https://zig.linus.dev/zig"
ARG SM=121
ARG BUILD_JOBS=0
ARG TF_FORK_TAG=v1214-spark-rc2.5
ARG TF_FORK_COMMIT=unknown

FROM ${BASE_IMAGE} AS builder

ARG ZIG_VERSION
ARG ZIG_SHA256_AARCH64
ARG ZIG_SHA256_X86_64
ARG ZIG_MIRRORS
ARG SM
ARG BUILD_JOBS
ARG TF_FORK_TAG
ARG TF_FORK_COMMIT

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Fetch pinned Zig 0.17.0 matching the build host architecture (aarch64 on DGX Spark, x86_64 on dev hosts)
RUN set -eu; \
    arch="$(uname -m)"; \
    case "${arch}" in \
      aarch64|arm64) zig_arch="aarch64"; zig_sha="${ZIG_SHA256_AARCH64}" ;; \
      x86_64|amd64)  zig_arch="x86_64";  zig_sha="${ZIG_SHA256_X86_64}" ;; \
      *) echo "Unsupported architecture: ${arch}" >&2; exit 1 ;; \
    esac; \
    ok=0; \
    for base in ${ZIG_MIRRORS} "https://ziglang.org/download/${ZIG_VERSION}"; do \
      url="${base%/}/zig-${zig_arch}-linux-${ZIG_VERSION}.tar.xz"; \
      echo "zig: trying ${url}"; \
      if curl --connect-timeout 20 --max-time 300 --retry 3 --retry-delay 5 --retry-max-time 600 -fsSL -o /tmp/zig.tar.xz "${url}" && \
         echo "${zig_sha}  /tmp/zig.tar.xz" | sha256sum -c -; then \
        ok=1; break; \
      fi; \
      rm -f /tmp/zig.tar.xz; \
    done; \
    [ "${ok}" = 1 ] || { echo "zig ${ZIG_VERSION}: no mirror served the pinned sha256" >&2; exit 1; }; \
    mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm -f /tmp/zig.tar.xz; \
    /opt/zig/zig version

WORKDIR /src/tensorfold
COPY . /src/tensorfold

# 1. Build native Zig serving engine, follower, rank-cache builder, and 23 embedded CUDA fatbins
# 2. Build and cuobjdump-audit all 12 external runtime sm_121 CUDA fatbins into /opt/tensorfold/kernels
RUN set -eu; \
    jobs="${BUILD_JOBS}"; \
    if [ "${jobs}" = "0" ] || [ -z "${jobs}" ]; then jobs="$(nproc)"; fi; \
    /opt/zig/zig build \
      -Dnvcc=/usr/local/cuda/bin/nvcc \
      -Dsm="${SM}" \
      -Doptimize=fast \
      --prefix /opt/tensorfold \
      -j"${jobs}" \
      install native; \
    test -x /opt/tensorfold/native/bin/tensorfold-native; \
    test -x /opt/tensorfold/bin/tf-dsv41-lanes; \
    test -x /opt/tensorfold/bin/tf-dsv41-rank-cache; \
    test -x /opt/tensorfold/bin/tf-dsv41-tfq3-check; \
    NVCC=/usr/local/cuda/bin/nvcc SM="${SM}" \
      /src/tensorfold/tools/dsv41-zig/build_spark_kernels.sh /opt/tensorfold/kernels; \
    (cd /opt/tensorfold/kernels && sha256sum -c SHA256SUMS.kernels); \
    mkdir -p /opt/tensorfold/share/doc/tensorfold /opt/tensorfold/tools/inputs; \
    for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES docs/PROVENANCE_AND_UPSTREAM_AUDIT.md; do \
      if [ -e "/src/tensorfold/${f}" ]; then \
        cp -a "/src/tensorfold/${f}" /opt/tensorfold/share/doc/tensorfold/; \
      fi; \
    done; \
    if [ -e /src/tensorfold/tools/dsv41-zig/ATTRIBUTION.md ]; then \
      cp -a /src/tensorfold/tools/dsv41-zig/ATTRIBUTION.md /opt/tensorfold/share/doc/tensorfold/DSV41-ATTRIBUTION.md; \
    fi; \
    cp -a \
      /src/tensorfold/tools/dsv41-zig/inputs/make_token_map.py \
      /src/tensorfold/tools/dsv41-zig/kit/make_rope.py \
      /src/tensorfold/tools/dsv41-zig/kit/make_bias_vl.py \
      /opt/tensorfold/tools/inputs/; \
    printf 'tag=%s\ncommit=%s\nzig=%s\nsm=%s\n' "${TF_FORK_TAG}" "${TF_FORK_COMMIT}" "${ZIG_VERSION}" "${SM}" \
      > /opt/tensorfold/BUILD_MANIFEST; \
    rm -rf /root/.cache/zig /src/tensorfold/.zig-cache

FROM ${BASE_IMAGE} AS runtime

ARG SM
ARG TF_FORK_TAG
ARG TF_FORK_COMMIT

LABEL org.opencontainers.image.title="TensorFold DeepSeek-V4.1-Flash-1214 (2x DGX Spark)" \
      org.opencontainers.image.version="${TF_FORK_TAG}" \
      org.opencontainers.image.revision="${TF_FORK_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      tf.engine="zig-dsv41" \
      tf.sm="${SM}"

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libibverbs1 librdmacm1 ibverbs-providers rdma-core \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir safetensors

COPY --from=builder /opt/tensorfold /opt/tensorfold

# Bake default paths for all binaries and all 12 audited sm_121 external runtime fatbins
# (eliminates legacy /r24, /r25, /bin-r* host bind mounts; overridable at runtime via -e)
ENV PATH="/opt/tensorfold/native/bin:/opt/tensorfold/bin:${PATH}" \
    TF_DS_TFQ3_FATBIN="/opt/tensorfold/kernels/dsv41_tfq3.fatbin" \
    TF_DS_TFQ3_JOIN_FATBIN="/opt/tensorfold/kernels/dsv41_tfq3_join.fatbin" \
    TF_DS_DENSE3_FATBIN="/opt/tensorfold/kernels/dsv41_dense3_v4.fatbin" \
    TF_DS_PFDENSE_FATBIN="/opt/tensorfold/kernels/dsv41_pfdense_v4.fatbin" \
    TF_DS_X3PF_FATBIN="/opt/tensorfold/kernels/dsv41_x3pf_v2.fatbin" \
    TF_DS_PREFILL_MOE_FATBIN="/opt/tensorfold/kernels/dsv41_prompt_moe.fatbin" \
    TF_DS_MHC_PF_FATBIN="/opt/tensorfold/kernels/dsv41_mhc_pf_v2.fatbin" \
    TF_DS_INDEX_SCORE_FATBIN="/opt/tensorfold/kernels/dsv41_index_score.fatbin" \
    TF_DS_SPARSE_MLA_FATBIN="/opt/tensorfold/kernels/dsv41_sparse_mla_pf.fatbin" \
    TF_DS_ENGRAM_FATBIN="/opt/tensorfold/kernels/dsv41_engram_pf.fatbin" \
    TF_DS_TREE_FATBIN="/opt/tensorfold/kernels/dsv41_tree_attn.fatbin"

WORKDIR /workspace
ENTRYPOINT []
CMD ["tensorfold-native", "--help"]
