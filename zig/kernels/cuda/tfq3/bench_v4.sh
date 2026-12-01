#!/usr/bin/env bash
# Cold-L2 paired medians and exact v3/v4 comparisons on the real projection dimensions.
set -euo pipefail
if (( $# != 5 )); then
    echo "usage: $0 BENCH_AB BASELINE.fatbin CANDIDATE.fatbin TABLES.bin NEW_RESULTS_DIR" >&2
    exit 2
fi
bench=("$1" "$2" "$3" "$4" 5120 1152)
out=$5
mkdir "$out"
echo 'D,I,GU,DN,experts,path,rows,compared_bytes,samples,v3_ms,v4_ms' > "$out/timings.csv"
echo 'D,I,GU,DN,experts,path,rows,pair,v3_ms,v4_ms' > "$out/paired.csv"
echo 'D,I,GU,DN,rows,symbol,compared_bytes' > "$out/exports.csv"
timed() {
    "${bench[@]}" "$@" 21 "$out/paired.csv" >> "$out/timings.csv"
}
decode_rows=1,2,3,4,6,8,12,16
for widths in "2 3" "3 3" "2 2"; do
    read -r gu down <<<"$widths"
    # With six experts and six distinct picks, every expert gets exactly M rows.
    timed "$gu" "$down" 6 grouped 16,32,48,64,128,256,512
    timed "$gu" "$down" 48 grouped 128,256,380
    timed "$gu" "$down" 6 shared 2048
    for path in slot decode fused; do
        timed "$gu" "$down" 384 "$path" "$decode_rows"
    done
done
timed 4 4 6 shared4 2048
for path in slot decode fused; do
    timed 2 3 6 "$path" "$decode_rows"
done
timed 2 3 6 grouped 1,15,17,31,33,47,49,63,65
timed 3 3 48 mixed 128,256,380,512
for bits in 2 3 4 5; do
    "${bench[@]}" "$bits" "$bits" 6 exports 16,64 0 >> "$out/exports.csv"
done
# Keep the entire 384-expert code stream distinct on an 8 GiB desktop GPU.
# These full chunks are byte comparisons only. PCIe-mapped weights distort timings.
for gu in 2 3; do
    "${bench[@]}" "$gu" 3 384 grouped-host 2048 0 >> "$out/timings.csv"
done
for widths in "4 5" "5 4"; do
    read -r gu down <<<"$widths"
    for path in decode fused slot generic; do
        "${bench[@]}" "$gu" "$down" 6 "$path" 1,16 0 >> "$out/timings.csv"
    done
done
