#!/usr/bin/env bash
set -euo pipefail
src=$(dirname "$0")
out=${1:-build/mhc}
arch=${2:-sm_121}
mkdir -p "$out"
for unit in mhc_cuda mhc_pf mhc_pf_v2 mhc_pf_v3 mhc_pf_v3b mhc_pf_v4; do
    image=$out/dsv41_${unit%_cuda}.fatbin
    source="$src/$unit.cu"
    flags=()
    if [[ $unit == mhc_pf_v4 ]]; then
        source="$src/mhc_pf_v2.cu"
        flags=(-DDSV41_MHC_PF_V4)
    fi
    nvcc -O3 -frandom-seed="$unit" --std=c++17 -arch="$arch" --fatbin -Xptxas=-v "${flags[@]}" "$source" -o "$image" 2>&1 | tee "$image.ptxas"
    cuobjdump --dump-resource-usage "$image" > "$image.resources"
    cuobjdump --dump-sass "$image" > "$image.sass"
    if grep -Eq '[1-9][0-9]* bytes (stack frame|spill stores|spill loads)' "$image.ptxas" ||
       grep -Eq '(LOCAL|STACK):[1-9]' "$image.resources" ||
       grep -Eq '\b(LDL|STL|DADD|DMUL|DFMA|DMMA|DSET|DSETP|DMNMX|F64|RCP64H|RSQ64H)\b' "$image.sass"; then
        echo "$image failed the resource checks" >&2
        exit 1
    fi
    if [[ $unit == mhc_pf_v3b && $arch == sm_121 ]]; then
        # The eight-warp CTA divides evenly across GB10's four SM partitions.
        # cuobjdump SHARED includes the driver's reservation; V3B has no dynamic allocation.
        awk '
            $1 == "Function" { site = ($2 == "prefill_site_v3b:") }
            site && $1 ~ /^REG:/ {
                split($1, r, ":"); split($3, s, ":")
                if (!r[2] || !s[2]) exit 1
                warp_regs = 256 * int((32 * r[2] + 255) / 256)
                block_smem = 128 * int((s[2] + 127) / 128)
                blocks = int(65536 / (8 * warp_regs))
                if (int(102400 / block_smem) < blocks) blocks = int(102400 / block_smem)
                if (blocks > 6) blocks = 6  # 48 warps per SM
                printf "GB10 V3B: %d regs/thread, %d B allocated shared/CTA, %d CTAs/SM, %d warps/SM\n", r[2], block_smem, blocks, 8 * blocks
                ok = (blocks >= 2 && 8 * blocks >= 24)
            }
            END { if (!ok) exit 1 }
        ' "$image.resources"
    fi
    sha256sum "$image"
done
