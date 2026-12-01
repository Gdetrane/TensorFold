"""Targeted Distillation / LoRA pipeline for DFly2 against r24-30L-asym (2.33b).

Owned by r26 Track 4 (`scripts/dfly2/distill_r24/`).
"""
from __future__ import annotations

import sys
from pathlib import Path

DFLY2_DIR = Path(__file__).resolve().parent.parent
DISTILL_DIR = Path(__file__).resolve().parent

DEFAULT_MODEL_DIR = Path("/home/giorgio/work/spark-tfq3-20261125/data/dfly2-b6")
DEFAULT_TOKENIZER_DIR = Path("/home/giorgio/work/spark-tfq3-20261125/data/tokenizer")
DEFAULT_TARGET_DIR = Path("/mnt/truenas_nfs/models/deepseek-v41-flash-1017-release")
DEFAULT_FIXTURE_ROOT = Path(
    "/home/giorgio/.gemini/antigravity-cli/brain/61570494-2c4c-473f-9ec5-f410d33ecbaf"
    "/scratch/dfly2/fixtures/dfly2_e2e_fixture"
)

HC_PREFIX = "model.hidden_correction."
HC_ATTN_PREFIX = "model.hidden_correction.attention."

HC_MLP_WEIGHT_KEYS = (
    "model.hidden_correction.gate_proj.weight",
    "model.hidden_correction.up_proj.weight",
    "model.hidden_correction.down_proj.weight",
)
HC_NORM_KEYS = (
    "model.hidden_correction.hidden_norm.weight",
    "model.hidden_correction.embed_norm.weight",
)
HC_ATTN_WEIGHT_KEYS = (
    "model.hidden_correction.attention.q_in.weight",
    "model.hidden_correction.attention.wq_b.weight",
    "model.hidden_correction.attention.kv_in.weight",
    "model.hidden_correction.attention.wo_a.weight",
    "model.hidden_correction.attention.wo_b.weight",
    "model.hidden_correction.attention.block_gate.weight",
)
HC_ATTN_ALL_KEYS = HC_ATTN_WEIGHT_KEYS + (
    "model.hidden_correction.attention.q_norm.weight",
    "model.hidden_correction.attention.kv_norm.weight",
    "model.hidden_correction.attention.attn_sink",
    "model.hidden_correction.attention.block_sink",
    "model.hidden_correction.attention.block_rel_bias",
    "model.hidden_correction.attention.block_gate_bias",
)


def ensure_dfly2_path() -> None:
    """Ensure `scripts/dfly2` and `scripts/dfly2/distill_r24` are importable."""
    for p in (str(DFLY2_DIR), str(DISTILL_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
