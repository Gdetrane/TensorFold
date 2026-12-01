"""Collect r24-30L-asym continuations from a local OpenAI endpoint or convert DFly2 fixtures.

Two modes:
1. Local OpenAI endpoint trace collection (`--url http://127.0.0.1:8890`, `--key-file`):
   - Queries a local TensorFold OpenAI endpoint (ZERO paid APIs; non-local hosts rejected).
   - Never requests `logprobs` (unsupported by TensorFold HTTP) and requests
     `return_token_ids: true` so TensorFold returns exact server-generated completion token IDs
     and exact `usage.prompt_tokens` (falling back cleanly to local HF `tokenizer.json`).
   - Supports `--preset default` (8 prompts) and `--preset rich` (80 diverse NON-eval prompts
     across Python/Rust/Zig/C++/TS/SQL/Bash code, debugging, refactoring, systems prose, math,
     structured JSON, and 2K-8K long-context — strictly zero overlap with `dfly2_eval.py`).
   - Optional `--frames-file <path>` records exact `frame_start_idx`/`frame_end_idx` boundaries
     in `DFL2` binary dumps around each sequential prompt for 100% deterministic pairing.
2. Direct `dfly2_e2e_fixture` conversion (`--from-fixtures <FIX_ROOT>`):
   - Reads existing `dfly2_e2e_fixture` dumps (`anchor_ids`, `anchor_pos`, `final_norm`, `rings`,
     `plane`, `indices`, `draft_tokens`, optional `target_tokens` & `corr_step_{0..4}_out`) and
     emits a clean `.pt` training dataset + `.jsonl` index manifest.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError:
    torch = None  # Pure-stdlib JSONL collection on hosts without PyTorch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from __init__ import (
        DEFAULT_FIXTURE_ROOT,
        DEFAULT_MODEL_DIR,
        DEFAULT_TOKENIZER_DIR,
        ensure_dfly2_path,
    )
else:
    from . import (
        DEFAULT_FIXTURE_ROOT,
        DEFAULT_MODEL_DIR,
        DEFAULT_TOKENIZER_DIR,
        ensure_dfly2_path,
    )

ensure_dfly2_path()

DFL2_RECORD_BYTES = 16 + 6 * 5120 * 2  # 61,456 bytes/record

THINKING_OFF_KWARGS: dict[str, Any] = {
    "enable_thinking": False,
    "thinking": False,
    "thinking_mode": "disabled",
}

BLOCKED_API_HOSTS = frozenset(
    {
        "api.deepseek.com",
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
        "openrouter.ai",
        "api.together.xyz",
        "api.groq.com",
        "api.fireworks.ai",
    }
)


def validate_local_endpoint_url(url: str, *, allow_lan: bool = False) -> str:
    """Enforce zero-paid-API policy: only loopback (or private RFC1918 LAN if allowed)."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Unsupported endpoint URL scheme: {url!r}")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Missing host in endpoint URL: {url!r}")
    if host in BLOCKED_API_HOSTS or host.endswith(".deepseek.com") or host.endswith(".openai.com"):
        raise ValueError(f"Refusing paid/external API host: {host!r}")
    if host in ("localhost", "127.0.0.1", "::1"):
        return url.rstrip("/")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError(
            f"Refusing non-loopback hostname {host!r}; pass a loopback IP or private LAN IP with --allow-lan."
        ) from exc
    if ip.is_loopback:
        return url.rstrip("/")
    if allow_lan and ip.is_private:
        return url.rstrip("/")
    raise ValueError(
        f"Refusing non-loopback endpoint {url!r} (pass --allow-lan only for private LAN endpoints)."
    )


def load_key_file(key_file: Path | None) -> str | None:
    """Read an optional bearer API key from disk without logging it."""
    if key_file is None:
        return None
    text = key_file.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty key file: {key_file}")
    if "=" in text and "\n" not in text:
        lhs, rhs = text.split("=", 1)
        if lhs.strip().isupper():
            text = rhs.strip().strip('"').strip("'")
    return text


class LocalTokenizer:
    """Thin wrapper over local `tokenizer.json` (tokenizers) with transformers fallback."""

    def __init__(self, tokenizer_path: Path):
        self.path = resolve_tokenizer_path(tokenizer_path)
        self._backend: Any = None
        self._kind: str = ""
        if self.path.is_file() and self.path.name == "tokenizer.json":
            try:
                from tokenizers import Tokenizer as HFTokenizers

                self._backend = HFTokenizers.from_file(str(self.path))
                self._kind = "tokenizers"
                return
            except ImportError:
                pass
        from transformers import AutoTokenizer

        load_target = self.path.parent if self.path.is_file() else self.path
        self._backend = AutoTokenizer.from_pretrained(str(load_target), local_files_only=True)
        self._kind = "transformers"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        if self._kind == "tokenizers":
            return list(self._backend.encode(text, add_special_tokens=add_special_tokens).ids)
        return list(self._backend.encode(text, add_special_tokens=add_special_tokens))

    def decode(self, ids: Sequence[int]) -> str:
        if self._kind == "tokenizers":
            return str(self._backend.decode(list(ids), skip_special_tokens=False))
        return str(self._backend.decode(list(ids), skip_special_tokens=False))

    @property
    def vocab_size(self) -> int:
        if self._kind == "tokenizers":
            return int(self._backend.get_vocab_size())
        return int(len(self._backend))


def resolve_tokenizer_path(candidate: Path | None) -> Path:
    """Find a local tokenizer.json or HF tokenizer directory without network access."""
    search_order: list[Path] = []
    if candidate is not None:
        search_order.append(candidate)
        if candidate.is_dir():
            search_order.append(candidate / "tokenizer.json")
    for fallback in (
        DEFAULT_TOKENIZER_DIR / "tokenizer.json",
        DEFAULT_TOKENIZER_DIR,
        DEFAULT_MODEL_DIR / "tokenizer.json",
        DEFAULT_MODEL_DIR,
    ):
        search_order.append(fallback)
    for path in search_order:
        if path.is_file() and path.name == "tokenizer.json":
            return path
        if path.is_dir() and (path / "tokenizer.json").is_file():
            return path / "tokenizer.json"
    raise FileNotFoundError(
        "No local tokenizer.json found. Pass --tokenizer pointing to a local tokenizer directory or tokenizer.json."
    )


def build_prompt_suite(long_context_repeats: int = 24) -> list[dict[str, Any]]:
    """Compact 8-prompt built-in suite spanning code, prose, math, and long-context."""
    long_block = (
        "Hydrological basin sensor digest: station delta-9 logs discharge rate, dissolved oxygen, "
        "turbidity NTU, weir gate angle, and telemetry battery voltage at 15-minute intervals.\n"
    )
    long_doc = "".join(f"[{i:03d}] {long_block}" for i in range(long_context_repeats))
    return [
        {
            "id": "builtin-code-01",
            "category": "code",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a concise Python function `merge_intervals(intervals)` that merges overlapping "
                        "half-open `[start, end)` integer intervals in O(n log n) time, including edge cases."
                    ),
                }
            ],
        },
        {
            "id": "builtin-code-02",
            "category": "code",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Implement a lock-free ring buffer index arithmetic helper in C++20 using power-of-two "
                        "masking and std::atomic acquire/release ordering, with brief inline comments."
                    ),
                }
            ],
        },
        {
            "id": "builtin-code-03",
            "category": "code",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a Zig struct `TopKBuffer(comptime K: usize)` that maintains the top-K largest "
                        "`f32` scores and corresponding `u32` token IDs in a single pass without heap allocation."
                    ),
                }
            ],
        },
        {
            "id": "builtin-prose-01",
            "category": "prose",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Explain in clear technical prose why speculative decoding acceptance length depends "
                        "more strongly on top-1 logit alignment than on tail probability calibration."
                    ),
                }
            ],
        },
        {
            "id": "builtin-prose-02",
            "category": "prose",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Draft a crisp postmortem summary for an inference latency regression caused by "
                        "host-device synchronization barriers inside a CUDA graph capture loop."
                    ),
                }
            ],
        },
        {
            "id": "builtin-math-01",
            "category": "math",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Prove that for any positive definite matrix A in R^{n x n}, the symmetric matrix "
                        "A + A^{-1} - 2I is positive semidefinite, and characterize when equality holds."
                    ),
                }
            ],
        },
        {
            "id": "builtin-math-02",
            "category": "math",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "A speculative drafter proposes k=5 tokens per round with independent acceptance "
                        "probability p=0.72 per token. Derive the exact expected tokens emitted per verification "
                        "round (including the bonus token) and evaluate it numerically."
                    ),
                }
            ],
        },
        {
            "id": "builtin-long-01",
            "category": "long_context",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"Read the following hydrological station log excerpt carefully:\n\n{long_doc}\n"
                        "Summarize the five measured physical quantities, state the logging interval, "
                        "and propose a compact anomaly-detection rule for sudden turbidity spikes."
                    ),
                }
            ],
        },
    ]


def _build_non_eval_long_doc(target_tokens: int, domain: str, seed: int) -> str:
    """Generate a high-entropy non-eval 2K-8K technical dossier completely disjoint from dfly2_eval.py."""
    rng = random.Random(seed)
    target_chars = max(1200, int(target_tokens * 3.8))
    vocab_by_domain = {
        "aviation": (
            ["altimeter_bus", "flap_actuator", "bleed_air_valve", "pitot_heater", "cabin_press_ctrl", "fuel_trim_pump"],
            ["calibrates", "cross_checks", "isolates", "modulates", "records", "stabilizes"],
            ["nominal", "degraded", "redundant", "standby", "thermal_limited", "calibrated"],
        ),
        "hydrology": (
            ["spillway_gate", "piezometer_well", "turbidity_probe", "weir_crest", "intake_screen", "silt_trap"],
            ["samples", "integrates", "flushes", "compensates", "meters", "archives"],
            ["laminar", "turbulent", "seasonal", "submerged", "backwashed", "buffered"],
        ),
        "bioprocess": (
            ["bioreactor_vessel", "peristaltic_feed", "dissolved_o2_loop", "tangential_filter", "chiller_jacket", "ph_titration"],
            ["sterilizes", "perfuses", "monitors", "clarifies", "harvests", "balances"],
            ["aseptic", "continuous", "fed_batch", "validated", "isothermal", "inline"],
        ),
        "rail_signaling": (
            ["axle_counter", "interlocking_relay", "balise_transponder", "point_machine", "track_circuit", "aspect_lamp"],
            ["interlocks", "verifies", "releases", "supervises", "routes", "energizes"],
            ["failsafe", "occupied", "clear", "locked", "diverging", "vital"],
        ),
    }
    units, actions, states = vocab_by_domain[domain]
    sections: list[str] = []
    cur = 0
    idx = 0
    while cur < target_chars:
        u = units[idx % len(units)]
        act = rng.choice(actions)
        st = rng.choice(states)
        tag = f"{domain[:4].upper()}-{idx:03d}-{rng.randint(100, 999)}"
        val_a = round(rng.uniform(0.5, 420.0), 2)
        val_b = round(rng.uniform(10.0, 99.9), 1)
        cycle_ms = rng.randint(5, 500)
        if idx % 2 == 0:
            chunk = (
                f"\n### Entry {idx:03d} ({tag} | {u})\n"
                f"Subsystem `{u}` in `{st}` mode {act} channel readings every {cycle_ms} ms "
                f"(primary={val_a}, efficiency={val_b}%, revision={idx + 1}). "
                f"Maintenance ledger note: verify calibration offset {round(rng.uniform(-2.5, 2.5), 3)} "
                f"and log seal `{rng.getrandbits(24):06x}` before handover.\n"
            )
        else:
            chunk = (
                f"\n```yaml\n"
                f"record: {tag}\n"
                f"unit: {u}\n"
                f"state: {st}\n"
                f"period_ms: {cycle_ms}\n"
                f"reading: {val_a}\n"
                f"margin_pct: {val_b}\n"
                f"```\n"
            )
        sections.append(chunk)
        cur += len(chunk)
        idx += 1
    return "".join(sections)


def build_rich_prompt_suite() -> list[dict[str, Any]]:
    """Build 80 diverse NON-eval prompts spanning code, debugging, prose, math, JSON, and 2K-8K long-context.

    Strictly zero overlap with `dfly2_eval.py` prompts (disjoint topics, algorithms, and long-doc domains).
    """
    specs: list[tuple[str, str, str]] = [
        # ---- Python code (10) ----
        (
            "rich-py-01",
            "code_python",
            "Write a clean Python 3.12 module implementing a Myers O(ND) line diff algorithm that returns unified edit hunks (`equal`, `insert`, `delete`) with type annotations and docstrings.",
        ),
        (
            "rich-py-02",
            "code_python",
            "Implement a recursive-descent arithmetic expression parser and evaluator in Python supporting `+`, `-`, `*`, `/`, `**` (right-associative), unary minus, parentheses, and variable bindings.",
        ),
        (
            "rich-py-03",
            "code_python",
            "Write a Python implementation of a compressed radix tree (Patricia trie) for byte keys supporting `insert`, `get`, `delete`, and `iter_prefix(prefix)` without third-party libraries.",
        ),
        (
            "rich-py-04",
            "code_python",
            "Implement a streaming HyperLogLog cardinality estimator in pure Python with configurable precision `p in [4..16]`, register merging (`merge`), and bias-corrected small-range estimation.",
        ),
        (
            "rich-py-05",
            "code_python",
            "Write a Python typed CSV schema sniffer and row coercer that infers column types (`int`, `float`, `bool`, `iso_date`, `str`), tracks null rates, and streams validated records.",
        ),
        (
            "rich-py-06",
            "code_python",
            "Implement a Python cron expression parser supporting 5-field schedules (`min hour dom month dow`) with ranges, steps, lists, and a `next_fire(after_dt)` method using stdlib `datetime`.",
        ),
        (
            "rich-py-07",
            "code_python",
            "Write a Thompson NFA construction and subset-simulation regex matcher in Python supporting literals, `.`, `*`, `+`, `?`, `|`, and grouping parentheses with linear-time matching.",
        ),
        (
            "rich-py-08",
            "code_python",
            "Implement an `asyncio` bounded worker pool in Python with graceful shutdown, per-task timeout enforcement, structured exception capture, and backpressure on `submit()`.",
        ),
        (
            "rich-py-09",
            "code_python",
            "Write a Python interval-coalescing calendar library supporting union, intersection, and complement of half-open timestamp ranges `[start, end)` in O(n log n) time.",
        ),
        (
            "rich-py-10",
            "code_python",
            "Implement a pure-Python multipart/form-data incremental stream parser that handles arbitrary chunk boundaries without buffering entire uploaded files in memory.",
        ),
        # ---- Rust code (8) ----
        (
            "rich-rs-01",
            "code_rust",
            "Write idiomatic Rust implementing Tarjan's strongly connected components algorithm on an arena-indexed directed graph (`Vec<Vec<usize>>`), returning components in reverse topological order.",
        ),
        (
            "rich-rs-02",
            "code_rust",
            "Implement a zero-copy RESP3 frame parser in Rust over `&[u8]` supporting simple strings, errors, integers, bulk strings, arrays, and explicit `Incomplete` vs `Malformed` error variants.",
        ),
        (
            "rich-rs-03",
            "code_rust",
            "Write a cache-line-padded lock-free SPSC ring buffer in Rust using `UnsafeCell` and `AtomicUsize` with `Acquire`/`Release` ordering, explaining the safety invariants in comments.",
        ),
        (
            "rich-rs-04",
            "code_rust",
            "Implement a binary Merkle tree in Rust with leaf domain separation, compact inclusion proof generation (`Vec<ProofStep>`), and standalone root verification.",
        ),
        (
            "rich-rs-05",
            "code_rust",
            "Write a Rust `SmallBuf<T, const N: usize>` enum that stores up to `N` elements inline on the stack and spills transparently to a `Vec<T>` on overflow, with `push`, `pop`, and `as_slice`.",
        ),
        (
            "rich-rs-06",
            "code_rust",
            "Implement a fixed-scale `Decimal64` type in Rust (scale 10^-6 backed by `i64`) supporting checked addition, subtraction, multiplication with `i128` intermediates, and `Display` formatting.",
        ),
        (
            "rich-rs-07",
            "code_rust",
            "Write a safe Rust ELF64 header and section-table reader from `&[u8]` that validates magic, endianness, bounds, and yields section names resolved from `.shstrtab`.",
        ),
        (
            "rich-rs-08",
            "code_rust",
            "Implement a generic Rust `Iterator` adapter `RunLengthEncode<I>` that collapses consecutive equal items into `(T, usize)` pairs without heap allocation.",
        ),
        # ---- Zig code (8) ----
        (
            "rich-zig-01",
            "code_zig",
            "Write a Zig comptime generic `RingDeque(comptime T: type)` backed by an `std.mem.Allocator` with power-of-two capacity growth, `pushFront`, `pushBack`, `popFront`, and `popBack`.",
        ),
        (
            "rich-zig-02",
            "code_zig",
            "Implement a zero-allocation streaming JSON lexer in Zig returning tagged tokens (`lbrace`, `rbrace`, `string`, `number`, `true_lit`, `false_lit`, `null_lit`) with exact line/column spans.",
        ),
        (
            "rich-zig-03",
            "code_zig",
            "Write a fast UTF-8 validation and codepoint-count utility in Zig that processes 8-byte ASCII fast paths with `@Vector` / word masks and validates multi-byte overlong and surrogate rules.",
        ),
        (
            "rich-zig-04",
            "code_zig",
            "Implement a fixed-capacity binary min-heap `StaticMinHeap(comptime T: type, comptime cap: usize, comptime lessThan: fn (T, T) bool)` in Zig with `push`, `pop`, `peek`, and sift helpers.",
        ),
        (
            "rich-zig-05",
            "code_zig",
            "Write a Zig comptime packed bitset iterator over `[]const u64` words using `@ctz` to visit set bit indices in O(popcount) time, plus unit tests covering empty and boundary words.",
        ),
        (
            "rich-zig-06",
            "code_zig",
            "Implement a strict POSIX-style CLI argument parser in Zig supporting `--flag`, `--key=value`, `-k value`, `--` terminator, and typed integer/boolean parsing without dynamic allocations.",
        ),
        (
            "rich-zig-07",
            "code_zig",
            "Write a deterministic PCG-XSH-RR 32-bit PRNG in Zig with stream-selection seeding, unbiased bounded integer sampling (`nextBounded`), and uniform `f64` generation in `[0, 1)`.",
        ),
        (
            "rich-zig-08",
            "code_zig",
            "Implement an intrusive doubly-linked list in Zig supporting O(1) `spliceAfter`, `remove`, and forward/reverse iteration using `@fieldParentPtr`.",
        ),
        # ---- C++20 code (8) ----
        (
            "rich-cpp-01",
            "code_cpp",
            "Implement an intrusive reference-counted smart pointer `IntrusivePtr<T>` in C++20 with atomic refcount mixin, copy/move semantics, `reset`, and `std::memory_order_acq_rel` release fence.",
        ),
        (
            "rich-cpp-02",
            "code_cpp",
            "Write a C++20 `SeqLock<T>` template for trivially copyable payloads using `std::atomic<uint64_t>` version counters, atomic thread fences, and a lock-free `read()` retry loop.",
        ),
        (
            "rich-cpp-03",
            "code_cpp",
            "Implement a `constexpr` SHA-256 hash function in C++20 operating on `std::span<const uint8_t>` that returns `std::array<uint8_t, 32>` and includes a `static_assert` self-check.",
        ),
        (
            "rich-cpp-04",
            "code_cpp",
            "Write a flat open-addressing Robin Hood hash table in C++20 with power-of-two capacity, backward-shift deletion (no tombstones), and custom transparent lookup.",
        ),
        (
            "rich-cpp-05",
            "code_cpp",
            "Implement a minimal C++20 `Generator<T>` coroutine type (`promise_type`, `co_yield`, input iterator) and demonstrate an in-order binary tree traversal generator.",
        ),
        (
            "rich-cpp-06",
            "code_cpp",
            "Write a C++20 write-ahead log (WAL) frame encoder/decoder over `std::span<const std::byte>` with length prefix, CRC32C checksum verification, and truncated-tail recovery.",
        ),
        (
            "rich-cpp-07",
            "code_cpp",
            "Implement a `constexpr` 4x4 affine matrix inverse and vector transform helper in C++20 with explicit singular-matrix detection via `std::optional`.",
        ),
        (
            "rich-cpp-08",
            "code_cpp",
            "Write a zero-allocation unsigned and ZigZag signed LEB128 varint encoder/decoder in C++20 using `std::span` with overflow and truncated-input error codes.",
        ),
        # ---- TypeScript / SQL / Bash (12) ----
        (
            "rich-ts-01",
            "code_ts",
            "Write a strictly typed TypeScript `EventBus<EventMap>` supporting exact event subscriptions, `once`, wildcard prefix listeners, and unsubscribe handles without `any`.",
        ),
        (
            "rich-ts-02",
            "code_ts",
            "Implement a fine-grained reactive signal system (`signal`, `computed`, `effect`, `batch`) in TypeScript with automatic dependency tracking and glitch-free diamond propagation.",
        ),
        (
            "rich-ts-03",
            "code_ts",
            "Write a composable TypeScript runtime validator library (`string`, `number`, `object`, `array`, `union`, `optional`) that infers static output types via `Infer<T>` and reports JSON paths on failure.",
        ),
        (
            "rich-ts-04",
            "code_ts",
            "Implement an immutable undo/redo command history manager in TypeScript with transaction grouping, bounded stack depth, and clean serialization hooks.",
        ),
        (
            "rich-sql-01",
            "code_sql",
            "Write PostgreSQL queries using a recursive CTE to explode a multi-level bill-of-materials (`bom_edges(parent_id, child_id, qty)`), detect cycles, and sum leaf component quantities per assembly.",
        ),
        (
            "rich-sql-02",
            "code_sql",
            "Write a PostgreSQL window-function query that groups raw user clickstream events into 30-minute inactivity sessions and computes a 4-step conversion funnel with per-step drop-off percentages.",
        ),
        (
            "rich-sql-03",
            "code_sql",
            "Write a PostgreSQL query solving the temporal gap-and-island problem: coalesce overlapping/adjacent `[valid_from, valid_to)` maintenance windows per asset and list contiguous downtime spans.",
        ),
        (
            "rich-sql-04",
            "code_sql",
            "Design a PostgreSQL double-entry ledger schema with constraints ensuring balanced transactions, and write an audit query detecting accounts whose running balance ever goes negative.",
        ),
        (
            "rich-sh-01",
            "code_bash",
            "Write a POSIX-safe Bash deployment script using `set -euo pipefail`, atomic symlink swap (`ln -sfn` + `mv -Tf`), health-check polling, and an `EXIT`/`ERR` trap that restores the previous release.",
        ),
        (
            "rich-sh-02",
            "code_bash",
            "Write a Bash script that verifies SHA-256 checksums across a directory tree in parallel with a configurable concurrency cap using `wait -n`, reporting missing, extra, and corrupted files.",
        ),
        (
            "rich-sh-03",
            "code_bash",
            "Write a Bash operational script that parses structured `key=value` service logs over the last 15 minutes using `awk`, computes per-endpoint p95 latency and 5xx rate, and exits non-zero on SLO breach.",
        ),
        (
            "rich-sh-04",
            "code_bash",
            "Write an incremental hardlink backup script in Bash using `rsync --link-dest` with flock single-instance locking, atomic directory finalization, and daily/weekly retention pruning.",
        ),
        # ---- Debugging & Refactoring (10) ----
        (
            "rich-dbg-01",
            "debugging",
            "A Python `asyncio` service deadlocks intermittently because a coroutine holding `asyncio.Lock` awaits a helper that recursively re-acquires the same lock on a cache miss. Explain the root cause and refactor it cleanly without re-entrant lock hacks.",
        ),
        (
            "rich-dbg-02",
            "debugging",
            "Diagnose why erasing elements from a `std::vector` while holding references from `emplace_back` inside a loop causes use-after-free in C++, and refactor the loop using the erase-remove idiom and stable indices.",
        ),
        (
            "rich-dbg-03",
            "debugging",
            "Explain why a Rust method taking `&mut self` cannot pass `&self.config` to a helper while mutating `self.state`, and demonstrate three clean refactors (disjoint field borrow, split struct, or free function).",
        ),
        (
            "rich-dbg-04",
            "debugging",
            "A Zig function casts `[]const u8` directly to `[]const u32` via `@ptrCast(@alignCast(...))` and panics on unaligned input slices. Explain the alignment UB and write a safe portable decoder using `std.mem.readInt`.",
        ),
        (
            "rich-dbg-05",
            "debugging",
            "A SQL query `SELECT id FROM orders WHERE customer_id NOT IN (SELECT customer_id FROM blocked_customers)` returns zero rows whenever a single `NULL` exists in `blocked_customers`. Explain SQL three-valued logic and rewrite it safely with `NOT EXISTS`.",
        ),
        (
            "rich-dbg-06",
            "debugging",
            "Summing 10 million small `float32` sensor deltas into a running accumulator drifts by 4% due to catastrophic absorption. Explain the IEEE-754 mantissa mechanics and implement Neumaier/Kahan compensated summation in Python.",
        ),
        (
            "rich-dbg-07",
            "debugging",
            "A TypeScript scheduler registers callbacks inside a `for` loop and accidentally shares a mutable options object across retries, causing cross-request parameter corruption. Show the minimal bug reproducer and immutable fix.",
        ),
        (
            "rich-dbg-08",
            "debugging",
            "Explain why naive double-checked locking without acquire/release semantics is broken under relaxed memory models (ARM64/POWER), and show the exact C++ `std::call_once` and atomic acquire-release fixes.",
        ),
        (
            "rich-dbg-09",
            "debugging",
            "A billing job adds `timedelta(days=1)` to local wall-clock timestamps and double-bills or skips invoices across spring-forward / fall-back DST transitions. Explain the bug and refactor to UTC + IANA `ZoneInfo`.",
        ),
        (
            "rich-dbg-10",
            "debugging",
            "A binary search helper computes `mid = (lo + hi) // 2` with inclusive `hi` and loops infinitely when `lo + 1 == hi` and `lo = mid`. Derive the loop invariant for half-open `[lo, hi)` binary search (`lower_bound` and `upper_bound`).",
        ),
        # ---- Systems Prose (8 — disjoint from B+ tree / TCP / GC / Raft) ----
        (
            "rich-sys-01",
            "prose_systems",
            "Explain the architecture of Linux `io_uring`, covering submission and completion ring buffers, SQPOLL kernel threads, registered buffers/files, linked SQEs, and why it amortizes syscall overhead.",
        ),
        (
            "rich-sys-02",
            "prose_systems",
            "Explain how NVMe zoned namespaces (ZNS) change SSD flash translation layers compared to conventional block SSDs, covering write amplification, sequential zone append, garbage collection offloading, and host-side compaction.",
        ),
        (
            "rich-sys-03",
            "prose_systems",
            "Write a technical explanation of virtual memory TLB shootdowns on multi-socket Linux systems, covering inter-processor interrupts (IPIs), lazy TLB mode, PCID/ASID tagging, and why transparent hugepages reduce page-walk latency.",
        ),
        (
            "rich-sys-04",
            "prose_systems",
            "Compare leveled compaction and size-tiered compaction in LSM-tree storage engines, analyzing write amplification, read amplification, space amplification, bloom filter sizing, and tail-latency spikes.",
        ),
        (
            "rich-sys-05",
            "prose_systems",
            "Explain how modern out-of-order CPU branch predictors (such as TAGE-SC-L) combine geometric history tables, tagged entries, and branch target buffers, and describe the pipeline flush cost of misprediction.",
        ),
        (
            "rich-sys-06",
            "prose_systems",
            "Explain how QUIC and HTTP/3 eliminate transport-layer head-of-line blocking, detailing independent UDP-carried streams, 0-RTT/1-RTT TLS 1.3 handshake integration, connection IDs, and seamless network migration.",
        ),
        (
            "rich-sys-07",
            "prose_systems",
            "Explain how the Linux eBPF verifier statically proves program safety before JIT compilation, covering DAG/bounded-loop verification, register value-range tracking, pointer provenance, and map reference lifetimes.",
        ),
        (
            "rich-sys-08",
            "prose_systems",
            "Compare POSIX filesystem journaling modes (`writeback`, `ordered`, and `journal`/data) in ext4, analyzing crash-consistency guarantees, metadata-vs-data ordering barriers, and fsync throughput tradeoffs.",
        ),
        # ---- Math Proofs & Derivations (8) ----
        (
            "rich-math-01",
            "math",
            "Prove that for any symmetric positive definite matrix A in R^{n x n}, the matrix A + A^{-1} - 2I is positive semidefinite, and characterize the exact condition for equality.",
        ),
        (
            "rich-math-02",
            "math",
            "Prove the Cauchy-Schwarz inequality in an arbitrary real inner product space via a nonnegative quadratic polynomial, and derive the equality condition rigorously.",
        ),
        (
            "rich-math-03",
            "math",
            "Let X be the number of accepted draft tokens in a block of length k with per-position acceptance probabilities p_1, ..., p_k. Derive the exact formula for E[1 + X] and simplify when p_i = p is constant.",
        ),
        (
            "rich-math-04",
            "math",
            "Derive the leading term of Stirling's approximation n! ~ sqrt(2*pi*n) * (n/e)^n using Laplace's method applied to the Gamma integral, showing each change of variables clearly.",
        ),
        (
            "rich-math-05",
            "math",
            "Derive the Bayes-optimal decision threshold on posterior probability P(Y=1|X=x) when false positives cost C_FP and false negatives cost C_FN, and relate it to the likelihood ratio test.",
        ),
        (
            "rich-math-06",
            "math",
            "Prove that gradient descent with fixed step size eta = 1/L on an L-smooth convex function f achieves f(x_T) - f(x*) <= L * ||x_0 - x*||^2 / (2T), writing out the descent lemma explicitly.",
        ),
        (
            "rich-math-07",
            "math",
            "Prove that every doubly stochastic matrix M in R^{n x n} has spectral radius 1, that the all-ones vector is an eigenvector with eigenvalue 1, and that ||Mx||_2 <= ||x||_2 for all x.",
        ),
        (
            "rich-math-08",
            "math",
            "In the coupon collector problem with n distinct items drawn uniformly with replacement, derive the exact expectation and an upper bound on the variance of the time T to collect all n items.",
        ),
        # ---- Structured JSON / Specs (4) ----
        (
            "rich-json-01",
            "structured_json",
            "Output a clean JSON document defining a multi-warehouse inventory transfer manifest with `manifest_id`, `origin`, `destination`, `items` (SKU, lot, qty, temperature_c_range), and `approvals`.",
        ),
        (
            "rich-json-02",
            "structured_json",
            "Output a valid JSON Schema (Draft 2020-12) for a CI build pipeline specification supporting stages, matrix jobs, artifact retention days, and retry policies, followed by one concise example.",
        ),
        (
            "rich-json-03",
            "structured_json",
            "Output a structured JSON representation of an environmental water-quality lab panel containing station metadata, sample timestamp, analytes with units and detection limits, and QC flag summary.",
        ),
        (
            "rich-json-04",
            "structured_json",
            "Output a JSON container runtime policy document specifying CPU quota, memory ceiling, read-only rootfs, seccomp profile mode, dropped Linux capabilities, and health probe thresholds.",
        ),
    ]

    # ---- Long-Context 2K-8K Summarization & Editing (4, disjoint domains) ----
    long_specs = [
        (
            "rich-long-01",
            "long_context",
            2000,
            "aviation",
            4101,
            "From the avionics maintenance log above: (1) list the 6 distinct subsystem names, "
            "(2) identify any entries with `state: degraded` or `thermal_limited`, and "
            "(3) draft a concise pre-flight checklist summarizing calibration checks.",
        ),
        (
            "rich-long-02",
            "long_context",
            3500,
            "hydrology",
            4102,
            "Audit the hydrological basin ledger above: summarize the operating states observed across "
            "`spillway_gate`, `piezometer_well`, and `turbidity_probe`, and propose a Python parser "
            "that extracts the YAML blocks and flags entries with `margin_pct < 25.0`.",
        ),
        (
            "rich-long-03",
            "long_context",
            5000,
            "bioprocess",
            4103,
            "Review the bioprocess telemetry specification above: synthesize the relationship between "
            "`bioreactor_vessel`, `dissolved_o2_loop`, and `tangential_filter`, list recurring period_ms "
            "patterns, and write a concise SOP revision recommending alarm thresholds.",
        ),
        (
            "rich-long-04",
            "long_context",
            7200,
            "rail_signaling",
            4104,
            "Analyze the rail signaling interlocking log above: summarize the six vital trackside "
            "components, highlight consistency checks required during handover, and produce a clean "
            "JSON summary schema for archiving these entries.",
        ),
    ]

    prompts: list[dict[str, Any]] = [
        {"id": pid, "category": cat, "messages": [{"role": "user", "content": content}]}
        for pid, cat, content in specs
    ]
    for pid, cat, tok_budget, domain, seed, instruction in long_specs:
        doc = _build_non_eval_long_doc(tok_budget, domain, seed)
        prompts.append(
            {
                "id": pid,
                "category": cat,
                "messages": [{"role": "user", "content": f"Technical dossier:\n{doc}\n---\n{instruction}"}],
            }
        )

    assert len(prompts) == 80, f"Expected 80 rich prompts, got {len(prompts)}"
    return prompts


def load_prompts_jsonl(path: Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load prompts from JSONL supporting either `messages` (chat) or `prompt` (raw)."""
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            item_id = str(row.get("id", f"prompt-{idx:04d}"))
            category = str(row.get("category", "general"))
            if "messages" in row and isinstance(row["messages"], list):
                items.append({"id": item_id, "category": category, "messages": row["messages"]})
            elif "prompt" in row and isinstance(row["prompt"], str):
                items.append(
                    {
                        "id": item_id,
                        "category": category,
                        "messages": [{"role": "user", "content": row["prompt"]}],
                        "raw_prompt": row["prompt"],
                    }
                )
            else:
                raise ValueError(f"{path}:{idx + 1}: expected 'messages' or 'prompt' key")
            if limit is not None and len(items) >= limit:
                break
    return items


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc


def detect_model_name(base_url: str, *, api_key: str | None = None, timeout: float = 30.0) -> str:
    """Auto-detect served model ID from `/v1/models`."""
    resp = _http_json(f"{base_url}/v1/models", api_key=api_key, timeout=timeout)
    models = resp.get("data") or []
    if not models:
        raise RuntimeError(f"No models reported by {base_url}/v1/models")
    return str(models[0]["id"])


def extract_draft_windows(
    prompt_ids: Sequence[int],
    completion_ids: Sequence[int],
    *,
    block_size: int = 6,
    stride: int = 1,
    prompt_tokens_override: int | None = None,
) -> list[dict[str, Any]]:
    """Slice a tokenized continuation into DFly2 `(anchor_id, anchor_pos, target_tokens[5])` windows."""
    n_slots = block_size - 1
    if n_slots <= 0:
        raise ValueError("block_size must be >= 2")
    if stride <= 0:
        raise ValueError("stride must be >= 1")

    if prompt_tokens_override is not None:
        # Exact server-aligned positions: completion_ids[k] is at anchor_pos = prompt_tokens_override + k.
        comp = [int(t) for t in completion_ids]
        windows: list[dict[str, Any]] = []
        for k in range(0, len(comp) - n_slots, stride):
            windows.append(
                {
                    "anchor_id": comp[k],
                    "anchor_pos": int(prompt_tokens_override + k),
                    "target_tokens": comp[k + 1 : k + 1 + n_slots],
                }
            )
        return windows

    full = list(prompt_ids) + list(completion_ids)
    start = max(1, len(prompt_ids))
    windows = []
    for pos in range(start, len(full) - n_slots + 1, stride):
        anchor_pos = pos - 1
        windows.append(
            {
                "anchor_id": int(full[anchor_pos]),
                "anchor_pos": int(anchor_pos),
                "target_tokens": [int(t) for t in full[pos : pos + n_slots]],
            }
        )
    return windows


def _format_prompt_text(item: dict[str, Any]) -> str:
    if "raw_prompt" in item:
        return str(item["raw_prompt"])
    parts = []
    for msg in item["messages"]:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        parts.append(f"{role}: {content}")
    return "\n".join(parts) + "\nassistant:"


def _current_frame_count(frames_file: Path | None) -> int | None:
    if frames_file is None:
        return None
    if not frames_file.exists():
        return 0
    return frames_file.stat().st_size // DFL2_RECORD_BYTES


def collect_openai_traces(
    *,
    url: str,
    prompts: Sequence[dict[str, Any]],
    tokenizer: LocalTokenizer | Callable[[str], list[int]],
    model: str | None = None,
    api_key: str | None = None,
    endpoint_mode: str = "chat",
    temperature: float = 0.0,
    max_tokens: int = 256,
    stride: int = 1,
    allow_lan: bool = False,
    timeout: float = 120.0,
    return_token_ids: bool = True,
    disable_thinking: bool = False,
    frames_file: Path | None = None,
) -> dict[str, Any]:
    """Query a local OpenAI endpoint sequentially (1 prompt at a time) and collect tokenized traces."""
    base_url = validate_local_endpoint_url(url, allow_lan=allow_lan)
    served_model = model or detect_model_name(base_url, api_key=api_key, timeout=timeout)
    encode_fn = tokenizer.encode if isinstance(tokenizer, LocalTokenizer) else tokenizer

    traces: list[dict[str, Any]] = []
    all_windows: list[dict[str, Any]] = []
    for item in prompts:
        frame_start = _current_frame_count(frames_file)
        t0 = time.monotonic()
        if endpoint_mode == "chat":
            payload: dict[str, Any] = {
                "model": served_model,
                "messages": item["messages"],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if return_token_ids:
                payload["return_token_ids"] = True
            if disable_thinking:
                payload["chat_template_kwargs"] = dict(THINKING_OFF_KWARGS)
            resp = _http_json(
                f"{base_url}/v1/chat/completions", payload=payload, api_key=api_key, timeout=timeout
            )
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            completion_text = str(msg.get("content") or "")
            reasoning_text = msg.get("reasoning_content")
            prompt_text = _format_prompt_text(item)
        elif endpoint_mode == "completions":
            prompt_text = _format_prompt_text(item)
            payload = {
                "model": served_model,
                "prompt": prompt_text,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            if return_token_ids:
                payload["return_token_ids"] = True
            resp = _http_json(
                f"{base_url}/v1/completions", payload=payload, api_key=api_key, timeout=timeout
            )
            choice = resp["choices"][0]
            completion_text = str(choice.get("text") or "")
            reasoning_text = None
        else:
            raise ValueError(f"Unsupported endpoint_mode: {endpoint_mode!r}")

        frame_end = _current_frame_count(frames_file)

        # Prefer exact server-side token IDs from TensorFold (`resp["tensorfold"]["token_ids"]`).
        tf_block = resp.get("tensorfold") if isinstance(resp.get("tensorfold"), dict) else {}
        server_ids = tf_block.get("token_ids")
        usage = resp.get("usage") if isinstance(resp.get("usage"), dict) else {}
        usage_prompt_tokens = usage.get("prompt_tokens")

        prompt_ids = [int(t) for t in encode_fn(prompt_text)]
        if isinstance(server_ids, list) and server_ids:
            completion_ids = [int(t) for t in server_ids]
            token_ids_source = "tensorfold"
        else:
            full_gen_text = (
                f"{reasoning_text}\n</think>\n{completion_text}"
                if reasoning_text
                else completion_text
            )
            completion_ids = [int(t) for t in encode_fn(full_gen_text)]
            token_ids_source = "local_tokenizer"

        prompt_tokens_exact = int(usage_prompt_tokens) if usage_prompt_tokens is not None else len(prompt_ids)
        windows = extract_draft_windows(
            prompt_ids,
            completion_ids,
            block_size=6,
            stride=stride,
            prompt_tokens_override=prompt_tokens_exact if token_ids_source == "tensorfold" else None,
        )
        for w in windows:
            w["trace_id"] = item["id"]
            w["category"] = item["category"]
        all_windows.extend(windows)

        trace_row: dict[str, Any] = {
            "id": item["id"],
            "category": item["category"],
            "model": served_model,
            "temperature": temperature,
            "prompt": prompt_text,
            "completion": completion_text,
            "prompt_tokens": prompt_tokens_exact,
            "completion_tokens": len(completion_ids),
            "token_ids_source": token_ids_source,
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "token_ids": prompt_ids + completion_ids,
            "num_windows": len(windows),
            "elapsed_s": round(time.monotonic() - t0, 4),
        }
        if frame_start is not None and frame_end is not None:
            trace_row["frame_start_idx"] = frame_start
            trace_row["frame_end_idx"] = frame_end
        traces.append(trace_row)

    if torch is not None:
        anchor_ids = torch.tensor([w["anchor_id"] for w in all_windows], dtype=torch.int64)
        anchor_pos = torch.tensor([w["anchor_pos"] for w in all_windows], dtype=torch.int64)
        target_tokens = (
            torch.tensor([w["target_tokens"] for w in all_windows], dtype=torch.int64)
            if all_windows
            else torch.empty((0, 5), dtype=torch.int64)
        )
    else:
        anchor_ids = [w["anchor_id"] for w in all_windows]
        anchor_pos = [w["anchor_pos"] for w in all_windows]
        target_tokens = [w["target_tokens"] for w in all_windows]
    return {
        "kind": "token_traces",
        "model": served_model,
        "url": base_url,
        "temperature": temperature,
        "traces": traces,
        "windows": all_windows,
        "samples": [
            {
                "case": f"traces_{len(traces)}",
                "has_hidden_state": False,
                "has_target_tokens": True,
                "anchor_ids": anchor_ids,
                "anchor_pos": anchor_pos,
                "target_tokens": target_tokens,
            }
        ],
    }


def _discover_fixture_dirs(fixture_root: Path) -> list[Path]:
    if (fixture_root / "manifest.json").is_file():
        return [fixture_root]
    dirs = sorted(p for p in fixture_root.iterdir() if p.is_dir() and (p / "manifest.json").is_file())
    if not dirs:
        raise FileNotFoundError(f"No fixture directories with manifest.json found under {fixture_root}")
    return dirs


def convert_fixtures_to_dataset(fixture_root: Path) -> dict[str, Any]:
    """Convert `dfly2_e2e_fixture` (or verifier-labelled fixture dumps) into training samples.

    Preserves exact `anchor_ids`, `anchor_pos`, `final_norm`, `rings`, `plane`, `indices`,
    `draft_tokens`, optional `target_tokens`, and optional `corr_step_{0..4}_out` teacher hiddens.
    """
    from dump_fixtures import load_fixture

    samples: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for case_dir in _discover_fixture_dirs(fixture_root):
        fx = load_fixture(case_dir)
        required = ("anchor_ids", "anchor_pos", "final_norm", "rings", "plane", "indices")
        missing = [k for k in required if k not in fx]
        if missing:
            raise ValueError(f"Fixture {case_dir} missing required tensors: {missing}")

        has_target = "target_tokens" in fx
        target_tokens = fx["target_tokens"].clone() if has_target else fx["draft_tokens"].clone()
        draft_tokens = fx["draft_tokens"].clone() if "draft_tokens" in fx else target_tokens.clone()

        teacher_corr = None
        if all(f"corr_step_{s}_out" in fx for s in range(5)):
            teacher_corr = torch.stack([fx[f"corr_step_{s}_out"].clone() for s in range(5)], dim=1)

        sample: dict[str, Any] = {
            "case": case_dir.name,
            "source_path": str(case_dir),
            "has_hidden_state": True,
            "has_target_tokens": has_target,
            "anchor_ids": fx["anchor_ids"].clone(),
            "anchor_pos": fx["anchor_pos"].clone(),
            "final_norm": fx["final_norm"].clone(),
            "rings": fx["rings"].clone(),
            "plane": fx["plane"].clone(),
            "indices": fx["indices"].clone(),
            "draft_tokens": draft_tokens,
            "target_tokens": target_tokens,
        }
        if "prev_hidden" in fx:
            sample["prev_hidden"] = fx["prev_hidden"].clone()
        if teacher_corr is not None:
            sample["teacher_corr_out"] = teacher_corr

        samples.append(sample)
        manifest_rows.append(
            {
                "id": case_dir.name,
                "category": "fixture_labelled" if has_target else "fixture_e2e",
                "source_path": str(case_dir),
                "batch": int(sample["anchor_ids"].shape[0]),
                "slots": int(target_tokens.numel()),
                "has_hidden_state": True,
                "has_target_tokens": has_target,
                "has_teacher_corr_out": teacher_corr is not None,
                "anchor_ids": sample["anchor_ids"].tolist(),
                "anchor_pos": sample["anchor_pos"].tolist(),
                "target_tokens": target_tokens.tolist(),
            }
        )

    return {
        "kind": "fixture_samples",
        "fixture_root": str(fixture_root),
        "samples": samples,
        "traces": manifest_rows,
    }


def save_trace_dataset(dataset: dict[str, Any], out_dir: Path, *, prefix: str = "r24_traces") -> tuple[Path, Path]:
    """Write `<prefix>.jsonl` (human-readable) and `<prefix>.pt` (PyTorch training tensors)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{prefix}.jsonl"
    pt_path = out_dir / f"{prefix}.pt"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in dataset.get("traces", []):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if torch is not None:
        torch.save(dataset, pt_path)
    return jsonl_path, pt_path


def load_trace_dataset(path: Path) -> dict[str, Any]:
    """Load a `.pt`, `.jsonl`, or fixture directory into a uniform training dataset dict."""
    if path.is_dir():
        return convert_fixtures_to_dataset(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location="cpu", weights_only=False)
    if path.suffix == ".jsonl":
        traces: list[dict[str, Any]] = []
        all_windows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                traces.append(row)
                if "prompt_ids" in row and "completion_ids" in row:
                    override = row.get("prompt_tokens") if row.get("token_ids_source") == "tensorfold" else None
                    all_windows.extend(
                        extract_draft_windows(
                            row["prompt_ids"],
                            row["completion_ids"],
                            block_size=6,
                            prompt_tokens_override=override,
                        )
                    )
                elif "anchor_ids" in row and "target_tokens" in row:
                    for a_id, a_pos, tgt in zip(
                        row["anchor_ids"], row["anchor_pos"], row["target_tokens"]
                    ):
                        all_windows.append(
                            {"anchor_id": int(a_id), "anchor_pos": int(a_pos), "target_tokens": list(tgt)}
                        )
        anchor_ids = torch.tensor([w["anchor_id"] for w in all_windows], dtype=torch.int64)
        anchor_pos = torch.tensor([w["anchor_pos"] for w in all_windows], dtype=torch.int64)
        target_tokens = (
            torch.tensor([w["target_tokens"] for w in all_windows], dtype=torch.int64)
            if all_windows
            else torch.empty((0, 5), dtype=torch.int64)
        )
        return {
            "kind": "token_traces",
            "traces": traces,
            "windows": all_windows,
            "samples": [
                {
                    "case": path.stem,
                    "has_hidden_state": False,
                    "has_target_tokens": True,
                    "anchor_ids": anchor_ids,
                    "anchor_pos": anchor_pos,
                    "target_tokens": target_tokens,
                }
            ],
        }
    raise ValueError(f"Unsupported dataset path: {path}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--url",
        type=str,
        help="Local OpenAI-compatible TensorFold endpoint (e.g. http://127.0.0.1:8890). Paid APIs blocked.",
    )
    source.add_argument(
        "--from-fixtures",
        type=Path,
        help=f"Convert DFly2 fixture dumps directly into training samples (e.g. {DEFAULT_FIXTURE_ROOT}).",
    )
    parser.add_argument("--key-file", type=Path, help="Optional local file containing Bearer API key.")
    parser.add_argument("--model", type=str, help="Served model name (auto-detected via /v1/models if omitted).")
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=DEFAULT_TOKENIZER_DIR,
        help="Local HF tokenizer directory or tokenizer.json path.",
    )
    parser.add_argument(
        "--preset",
        choices=("default", "rich"),
        default="default",
        help="Built-in prompt suite: 'default' (8 prompts) or 'rich' (80 diverse NON-eval prompts).",
    )
    parser.add_argument("--prompts-jsonl", type=Path, help="Optional external prompts JSONL file (overrides --preset).")
    parser.add_argument("--limit", type=int, help="Maximum number of prompts to collect.")
    parser.add_argument("--endpoint-mode", choices=("chat", "completions"), default="chat")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--stride", type=int, default=1, help="Window stride across completion tokens.")
    parser.add_argument(
        "--no-thinking",
        action="store_true",
        help="Send chat_template_kwargs disabling thinking mode (matches dfly2_eval.py).",
    )
    parser.add_argument(
        "--no-return-token-ids",
        action="store_true",
        help="Do not pass return_token_ids=true in request payload.",
    )
    parser.add_argument(
        "--frames-file",
        type=Path,
        help="Optional local DFL2 binary dump path to record per-trace frame_start_idx/frame_end_idx.",
    )
    parser.add_argument("--allow-lan", action="store_true", help="Allow private RFC1918 LAN endpoints.")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL + PT files.")
    parser.add_argument("--prefix", type=str, default="r24_traces", help="Output filename prefix.")
    args = parser.parse_args(argv)

    if args.from_fixtures is not None:
        dataset = convert_fixtures_to_dataset(args.from_fixtures)
        jsonl_path, pt_path = save_trace_dataset(dataset, args.out_dir, prefix=args.prefix)
        total_slots = sum(int(s["target_tokens"].numel()) for s in dataset["samples"])
        print(
            json.dumps(
                {
                    "kind": dataset["kind"],
                    "cases": len(dataset["samples"]),
                    "total_slots": total_slots,
                    "jsonl": str(jsonl_path),
                    "pt": str(pt_path),
                }
            )
        )
        return 0

    if args.prompts_jsonl is not None:
        prompts = load_prompts_jsonl(args.prompts_jsonl, limit=args.limit)
    else:
        prompts = build_rich_prompt_suite() if args.preset == "rich" else build_prompt_suite()
        if args.limit is not None:
            prompts = prompts[: args.limit]

    try:
        tokenizer = LocalTokenizer(args.tokenizer)
    except Exception:
        if args.no_return_token_ids:
            raise
        tokenizer = lambda _text: []
    api_key = load_key_file(args.key_file)
    dataset = collect_openai_traces(
        url=args.url,
        prompts=prompts,
        tokenizer=tokenizer,
        model=args.model,
        api_key=api_key,
        endpoint_mode=args.endpoint_mode,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        stride=args.stride,
        allow_lan=args.allow_lan,
        timeout=args.timeout,
        return_token_ids=not args.no_return_token_ids,
        disable_thinking=args.no_thinking,
        frames_file=args.frames_file,
    )
    jsonl_path, pt_path = save_trace_dataset(dataset, args.out_dir, prefix=args.prefix)
    print(
        json.dumps(
            {
                "kind": dataset["kind"],
                "preset": args.preset if args.prompts_jsonl is None else str(args.prompts_jsonl),
                "traces": len(dataset["traces"]),
                "windows": len(dataset["windows"]),
                "jsonl": str(jsonl_path),
                "pt": str(pt_path),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
