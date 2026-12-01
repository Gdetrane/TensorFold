"""Collect r24-30L-asym continuations from a local OpenAI endpoint or convert DFly2 fixtures.

Two modes:
1. Local OpenAI endpoint trace collection (`--url http://127.0.0.1:8890`, `--key-file`):
   - Queries a local TensorFold OpenAI endpoint (ZERO paid APIs; non-local hosts rejected).
   - Never requests `logprobs` (unsupported by TensorFold HTTP) and needs no HTTP hidden-state API.
   - Tokenizes prompt + continuation with the local HF tokenizer (`tokenizer.json`) into a
     JSONL + optional `.pt` dataset of 6-token DFly2 draft windows (`anchor_id`, `target_tokens[5]`).
2. Direct `dfly2_e2e_fixture` conversion (`--from-fixtures <FIX_ROOT>`):
   - Reads existing `dfly2_e2e_fixture` dumps (`anchor_ids`, `anchor_pos`, `final_norm`, `rings`,
     `plane`, `indices`, `draft_tokens`, optional `target_tokens` & `corr_step_{0..4}_out`) and
     emits a clean `.pt` training dataset + `.jsonl` index manifest.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

import torch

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
    # Support KEY=VALUE style files cleanly if present.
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
    """Built-in diverse prompt bank spanning code, prose, math, and long-context."""
    long_block = (
        "Module ledger entry: tensorfold-dfly2-r24 uses 30 asymmetric layers with W8A16 hidden_correction, "
        "MXFP4 routed experts (top_k=3, 128 experts, 3 layers), sliding window 128, sparse topk 512, "
        "and block_size=6 speculative drafting.\n"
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
                        f"Read the following technical log excerpt carefully:\n\n{long_doc}\n"
                        "Summarize the exact architectural constants stated in the log (expert count, top_k, "
                        "block_size, sliding window, sparse topk) and explain how removing attentive correction "
                        "affects per-round draft latency."
                    ),
                }
            ],
        },
    ]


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
) -> list[dict[str, Any]]:
    """Slice a tokenized continuation into DFly2 `(anchor_id, anchor_pos, target_tokens[5])` windows.

    For each step `j` in the continuation where `j + (block_size - 1) <= len(completion_ids)`:
      - `anchor_id` is the token immediately preceding `completion_ids[j]` (i.e. `prompt_ids[-1]`
        when `j == 0`, else `completion_ids[j - 1]`)
      - `anchor_pos` is its 0-based position in `prompt_ids + completion_ids`
      - `target_tokens` are the next `block_size - 1` (= 5) target tokens `completion_ids[j : j + 5]`
    """
    n_slots = block_size - 1
    if n_slots <= 0:
        raise ValueError("block_size must be >= 2")
    if stride <= 0:
        raise ValueError("stride must be >= 1")
    full = list(prompt_ids) + list(completion_ids)
    start = max(1, len(prompt_ids))
    windows: list[dict[str, Any]] = []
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
) -> dict[str, Any]:
    """Query a local OpenAI endpoint and return tokenized traces + 6-token training windows."""
    base_url = validate_local_endpoint_url(url, allow_lan=allow_lan)
    served_model = model or detect_model_name(base_url, api_key=api_key, timeout=timeout)
    encode_fn = tokenizer.encode if isinstance(tokenizer, LocalTokenizer) else tokenizer

    traces: list[dict[str, Any]] = []
    all_windows: list[dict[str, Any]] = []
    for item in prompts:
        t0 = time.monotonic()
        if endpoint_mode == "chat":
            payload: dict[str, Any] = {
                "model": served_model,
                "messages": item["messages"],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": False,
            }
            resp = _http_json(
                f"{base_url}/v1/chat/completions", payload=payload, api_key=api_key, timeout=timeout
            )
            choice = resp["choices"][0]
            msg = choice.get("message") or {}
            completion_text = str(msg.get("content") or "")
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
            resp = _http_json(
                f"{base_url}/v1/completions", payload=payload, api_key=api_key, timeout=timeout
            )
            choice = resp["choices"][0]
            completion_text = str(choice.get("text") or "")
        else:
            raise ValueError(f"Unsupported endpoint_mode: {endpoint_mode!r}")

        prompt_ids = [int(t) for t in encode_fn(prompt_text)]
        completion_ids = [int(t) for t in encode_fn(completion_text)]
        windows = extract_draft_windows(prompt_ids, completion_ids, block_size=6, stride=stride)
        for w in windows:
            w["trace_id"] = item["id"]
            w["category"] = item["category"]
        all_windows.extend(windows)
        traces.append(
            {
                "id": item["id"],
                "category": item["category"],
                "model": served_model,
                "temperature": temperature,
                "prompt": prompt_text,
                "completion": completion_text,
                "prompt_ids": prompt_ids,
                "completion_ids": completion_ids,
                "token_ids": prompt_ids + completion_ids,
                "num_windows": len(windows),
                "elapsed_s": round(time.monotonic() - t0, 4),
            }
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
                    all_windows.extend(
                        extract_draft_windows(row["prompt_ids"], row["completion_ids"], block_size=6)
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
    parser.add_argument("--prompts-jsonl", type=Path, help="Optional external prompts JSONL file.")
    parser.add_argument("--limit", type=int, help="Maximum number of prompts to collect.")
    parser.add_argument("--endpoint-mode", choices=("chat", "completions"), default="chat")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--stride", type=int, default=1, help="Window stride across completion tokens.")
    parser.add_argument("--allow-lan", action="store_true", help="Allow private RFC1918 LAN endpoints.")
    parser.add_argument("--timeout", type=float, default=120.0)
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

    prompts = (
        load_prompts_jsonl(args.prompts_jsonl, limit=args.limit)
        if args.prompts_jsonl is not None
        else build_prompt_suite()[: args.limit]
    )
    tokenizer = LocalTokenizer(args.tokenizer)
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
    )
    jsonl_path, pt_path = save_trace_dataset(dataset, args.out_dir, prefix=args.prefix)
    print(
        json.dumps(
            {
                "kind": dataset["kind"],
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
