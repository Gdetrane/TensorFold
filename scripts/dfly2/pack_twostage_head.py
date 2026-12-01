"""Pack full (v1) or frequency-ranked shortlist (v2) TP2 draft head shards. Only the release BF16 head is needed.

INT2 stores four consecutive indices per byte, least significant first.
INT3 stores eight indices as a little-endian 24-bit packet, split into an
aligned low U16 and high U8 planes for vectorized device loads. Each index
decodes to (2 * index - (2**bits - 1)) * FP16 scale. Stage two is row-major.
"""

import argparse
import json
import math
import mmap
import struct
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from hc_w8a16 import pack_int8
from inspect_checkpoint import shard_entries

RELEASE = Path("/mnt/truenas_nfs/models/deepseek-v41-flash-1017-release/model-00043-of-00048.safetensors")
HIDDEN, LOCAL = 5120, 64640
GROUP = {2: 64, 3: 32}
MAGNITUDES = struct.unpack("<32768f", b"".join(struct.pack("<I", i << 16) for i in range(32768)))
CLEAR_SIGN = bytes(i & 127 for i in range(256))


def _byte_level_unicode_to_bytes():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_UNICODE_TO_BYTE = _byte_level_unicode_to_bytes()


def _is_ascii_bpe_token(token_str):
    try:
        raw = bytes(_UNICODE_TO_BYTE[c] for c in token_str)
        return all(b < 128 for b in raw)
    except KeyError:
        return all(ord(c) < 128 for c in token_str)


def _is_placeholder_token(content):
    return "place▁holder" in content or "place_holder" in content


def _validate_prefix(prefix):
    if not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
        raise ValueError(f"invalid head filename prefix: {prefix!r}")
    return prefix


@lru_cache(maxsize=128)
def scale_table(bits, peak):
    if peak >= 0x7F80:
        raise ValueError("nonfinite head weight")
    limit = (1 << bits) - 1
    # Fixed clipping, independent of prompts. Keep the midrise levels symmetric.
    raw = MAGNITUDES[peak] * (0.7 if bits == 2 else 0.9) / limit
    half = struct.pack("<e", max(2**-24, raw) if peak else 0)
    (scale,) = struct.unpack("<e", half)
    bounds = [bisect_left(MAGNITUDES, scale * i, 0, 0x7F80) for i in range(2, limit, 2)]
    starts, ends = [0] + bounds, bounds + [32768]
    positive = b"".join(
        bytes([(limit + 1) // 2 + i]) * (hi - lo) for i, (lo, hi) in enumerate(zip(starts, ends))
    )
    return half, positive + positive.translate(bytes((limit - i) % 256 for i in range(256)))


def planes(data, bits):
    group = GROUP[bits]
    if len(data) % (2 * group):
        raise ValueError("incomplete quantization group")
    mag = bytearray(data)
    mag[1::2] = mag[1::2].translate(CLEAR_SIGN)
    codes, scales = bytearray(), bytearray()
    fmt = f"<{group}H"
    for words, magnitudes in zip(struct.iter_unpack(fmt, data), struct.iter_unpack(fmt, mag)):
        scale, table = scale_table(bits, max(magnitudes))
        scales.extend(scale)
        codes.extend(map(table.__getitem__, words))
    if bits == 2:
        lanes = [int.from_bytes(codes[i::4], "little") for i in range(4)]
        low = sum(v << (2 * i) for i, v in enumerate(lanes)).to_bytes(len(codes) // 4, "little")
        return low, b"", scales
    low, high = pack_triplets(codes)
    return low, high, scales


def pack_triplets(codes):
    # Compose every third byte in parallel. Mask before crossing a byte
    # boundary so neighboring packets cannot contribute to one another.
    n = len(codes) // 8
    ones = int.from_bytes(b"\x01" * n, "little")
    a, b, c, d, e, f, g, h = (int.from_bytes(codes[i::8], "little") for i in range(8))
    low = bytearray(2 * n)
    low[::2] = (a | b << 3 | (c & (3 * ones)) << 6).to_bytes(n, "little")
    low[1::2] = ((c & (4 * ones)) >> 2 | d << 1 | e << 4 | (f & ones) << 7).to_bytes(n, "little")
    high = ((f & (6 * ones)) >> 1 | g << 2 | h << 5).to_bytes(n, "little")
    return low, high


def layout(bits, stage2, rows, width):
    fields = [("low", "U8", [rows, width // 4], 1), ("scale", "F16", [rows, width // GROUP[bits]], 2)]
    if bits == 3:
        fields.append(("high", "U8", [rows, width // 8], 1))
    fields.append(("rescore", "I8" if stage2 == "w8" else "BF16", [rows, width], 1 if stage2 == "w8" else 2))
    if stage2 == "w8":
        fields.append(("rescale", "F32", [rows, width // 128], 4))
    return fields


def rank_vocab(size, n, tokenizer=None, frequencies=None, *, non_ascii_penalty=1.0):
    """Rank by corpus count, then special/base symbols & BPE merge order, then token ID.

    Without tokenizer.json, DeepSeek's native vocab ID order breaks frequency ties.
    When supplied, restrict selection to IDs actually present in the tokenizer, preserve
    non-placeholder added tokens (EOS, chat turns, <think>, tool tags) alongside base
    symbols, and optionally apply `non_ascii_penalty >= 1.0` to BPE merge ranks of
    non-ASCII tokens for English/code/math-weighted shortlists.
    """
    if not math.isfinite(non_ascii_penalty) or non_ascii_penalty < 1.0:
        raise ValueError("non_ascii_penalty must be finite and >= 1.0")
    ranks = dict.fromkeys(range(size), 0.0)
    if tokenizer is not None:
        spec = json.loads(tokenizer.read_text())
        model = spec["model"]
        if model["type"] != "BPE":
            raise ValueError("expected a BPE tokenizer")
        vocab = model["vocab"]
        inv_vocab = {tid: tok for tok, tid in vocab.items()}
        ranks = dict.fromkeys(vocab.values(), 0.0)
        for i, merge in enumerate(model["merges"], 1):
            left, right = merge.split(" ") if isinstance(merge, str) else merge
            tid = vocab[left + right]
            rank = float(i)
            if non_ascii_penalty > 1.0 and not _is_ascii_bpe_token(inv_vocab[tid]):
                rank *= non_ascii_penalty
            ranks[tid] = rank
        placeholder_rank = float(len(model["merges"]) + 1) * non_ascii_penalty
        for token in spec.get("added_tokens", []):
            tid = token["id"]
            if _is_placeholder_token(token.get("content", "")):
                ranks.setdefault(tid, placeholder_rank)
            else:
                ranks[tid] = 0.0
        if any(type(t) is not int or not 0 <= t < size for t in ranks):
            raise ValueError("tokenizer IDs outside source vocabulary")
    counts = {}
    if frequencies is not None:
        for key, count in json.loads(frequencies.read_text()).items():
            token = int(key)
            if token not in ranks or type(count) is not int or count < 0:
                raise ValueError(f"invalid frequency for token {key}")
            counts[token] = count
    if not 0 < n <= len(ranks):
        raise ValueError("shortlist exceeds tokenizer vocabulary")
    return sorted(ranks, key=lambda t: (-counts.get(t, 0), ranks[t], t))[:n]


def read_ids(path):
    """Explicit global IDs in preference order, as a JSON list or whitespace-separated ints."""
    text = path.read_text().strip()
    return json.loads(text) if text.startswith("[") else [int(word) for word in text.split()]


def read_rows(mapping, offset, stride, ids):
    if isinstance(ids, range) and ids.step == 1:
        return mapping[offset + stride * ids.start : offset + stride * ids.stop]
    return b"".join(mapping[offset + stride * row : offset + stride * (row + 1)] for row in ids)


def pack(head, rescore_head, out, bits, k, stage2, rows=LOCAL, width=HIDDEN, *, token_ids=None, prefix="head"):
    _validate_prefix(prefix)
    entries = [shard_entries(path, validate=False)["head.weight"] for path in (head, rescore_head)]
    if any((e.dtype, e.shape, e.size) != ("BF16", (2 * rows, width), 4 * rows * width) for e in entries):
        raise ValueError("unexpected TP2 source head")
    if bits not in GROUP or width % 128 or k not in (16, 32, 64) or stage2 not in ("bf16", "w8"):
        raise ValueError("unsupported head format")
    if token_ids is not None:
        if not len(token_ids) or len(token_ids) % 2 or len(token_ids) > 2 * rows:
            raise ValueError("TP2 shortlist must contain a positive even number of IDs within vocab")
        if any(type(t) is not int or not 0 <= t < 2 * rows for t in token_ids) or len(set(token_ids)) != len(token_ids):
            raise ValueError("shortlist IDs must be unique global vocabulary IDs")
    out.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=out) as temp,
        head.open("rb") as src_file,
        rescore_head.open("rb") as fine_file,
        mmap.mmap(src_file.fileno(), 0, access=mmap.ACCESS_READ) as src,
        mmap.mmap(fine_file.fileno(), 0, access=mmap.ACCESS_READ) as exact,
    ):
        pair_id = uuid4().hex
        for rank in range(2):
            # Stripe the ranked list across ranks to distribute high-frequency candidates.
            ids = range(rank * rows, (rank + 1) * rows) if token_ids is None else token_ids[rank::2]
            header = {
                "__metadata__": {
                    "format": "dfly2-twostage-v1" if token_ids is None else "dfly2-twostage-v2",
                    "rank": str(rank),
                    "bits": str(bits),
                    "k": str(k),
                    "stage2": stage2,
                    "pair_id": pair_id,
                }
            }
            pos, offsets = 0, {}
            fields = layout(bits, stage2, len(ids), width)
            if token_ids is not None:
                fields.append(("token_ids", "I32", [len(ids)], 4))
            for name, dtype, shape, size in fields:
                end = pos + math.prod(shape) * size
                header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, end]}
                offsets[name] = pos
                pos = end
            encoded = json.dumps(header, separators=(",", ":")).encode()
            encoded += b" " * (-len(encoded) % 8)
            with (Path(temp) / f"{prefix}_rank{rank}.safetensors").open("wb") as f:
                f.write(struct.pack("<Q", len(encoded)) + encoded)
                base = f.tell()
                if token_ids is not None:
                    f.seek(base + offsets["token_ids"])
                    f.write(struct.pack(f"<{len(ids)}i", *ids))
                for lo in range(0, len(ids), 256):
                    batch = ids[lo : lo + 256]
                    count = len(batch)
                    raw = read_rows(src, entries[0].offset, 2 * width, batch)
                    fine = read_rows(exact, entries[1].offset, 2 * width, batch)
                    if len(raw) != 2 * width * count or len(fine) != len(raw):
                        raise ValueError("short source shard")
                    low, high, scales = planes(raw, bits)
                    pieces = {"low": low, "scale": scales, "rescore": fine}
                    if bits == 3:
                        pieces["high"] = high
                    if stage2 == "w8":
                        pieces["rescore"], pieces["rescale"] = pack_int8(fine, (count, width), 128)
                    for name, value in pieces.items():
                        f.seek(base + offsets[name] + lo * (len(value) // count))
                        f.write(value)
        for path in Path(temp).iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", type=Path, default=RELEASE)
    parser.add_argument("--rescore-head", type=Path, help="optional BF16 reconstruction of the serving head")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix", default="head", help="output shard prefix (<prefix>_rank{0,1}.safetensors)")
    parser.add_argument("--bits", type=int, choices=GROUP, required=True)
    parser.add_argument("--k", type=int, choices=(16, 32, 64), required=True)
    parser.add_argument("--stage2", choices=("bf16", "w8"), required=True)
    short = parser.add_mutually_exclusive_group()
    short.add_argument("--shortlist-ids", type=Path, help="ordered global IDs, JSON array or whitespace-separated")
    short.add_argument("--top-vocab", type=int, choices=(32768, 49152, 65536), help="global TP2 shortlist size")
    parser.add_argument("--tokenizer", type=Path, help="DeepSeek tokenizer.json for BPE merge ranking")
    parser.add_argument("--frequencies", type=Path, help="JSON object mapping global token ID to corpus count")
    parser.add_argument(
        "--non-ascii-penalty",
        type=float,
        default=1.0,
        help="BPE merge-rank multiplier >= 1.0 for non-ASCII tokens (e.g. 3.0 for English/code/math bias)",
    )
    args = parser.parse_args()
    if (args.tokenizer or args.frequencies or args.non_ascii_penalty != 1.0) and not args.top_vocab:
        parser.error("--tokenizer, --frequencies, and --non-ascii-penalty apply to --top-vocab")
    ids = read_ids(args.shortlist_ids) if args.shortlist_ids else None
    if args.top_vocab:
        ids = rank_vocab(
            2 * LOCAL,
            args.top_vocab,
            args.tokenizer,
            args.frequencies,
            non_ascii_penalty=args.non_ascii_penalty,
        )
    pack(
        args.head,
        args.rescore_head or args.head,
        args.out,
        args.bits,
        args.k,
        args.stage2,
        token_ids=ids,
        prefix=args.prefix,
    )
