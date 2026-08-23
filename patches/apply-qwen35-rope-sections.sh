#!/usr/bin/env bash
# qwen35 GGUF compatibility for newer library models (ornith-1.5, etc.) on ollama37.
#
# 1) rope.dimension_sections: accept length 3 or 4
# 2) ssm_dt: accept blk.N.ssm_dt.bias or blk.N.ssm_dt
# 3) recurrent layers: prefer head_count_kv==0 (Go inferRecurrentLayers), else interval
set -euo pipefail

f="${1:-llama/llama.cpp/src/llama-model.cpp}"
test -f "$f"

run_python() {
  local py="$1"
  "$py" - "$f" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
orig = text

# --- 1) rope.dimension_sections 3-or-4 ---
old_rope = (
    "                // qwen3.5 has 3 rope sections (not 4 like qwen2vl); pad 4th with 0\n"
    "                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);"
)
new_rope = (
    "                // Legacy qwen3.5 GGUF: length 3. Newer library exports (ornith-1.5): length 4.\n"
    "                // Accept both so existing qwen3.5 and ornith load on the same binary.\n"
    "                try {\n"
    "                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);\n"
    "                } catch (const std::runtime_error &) {\n"
    "                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);\n"
    "                }"
)
if "Newer library exports (ornith-1.5): length 4" not in text:
    if old_rope not in text:
        raise SystemExit(f"rope anchor not found in {path}")
    text = text.replace(old_rope, new_rope, 1)

# --- 2) recurrent layer detection from head_count_kv ---
old_rec = (
    "                // mark recurrent (DeltaNet) vs attention layers\n"
    "                for (uint32_t i = 0; i < hparams.n_layer; ++i) {\n"
    "                    // full attention layers are at positions where (i % interval) == (interval - 1)\n"
    "                    hparams.recurrent_layer_arr[i] = ((i + 1) % full_attn_interval != 0);\n"
    "                }"
)
new_rec = (
    "                // Prefer per-layer head_count_kv==0 as recurrent (matches Go inferRecurrentLayers).\n"
    "                // Fall back to full_attention_interval for older scalar KV imports.\n"
    "                {\n"
    "                    bool has_zero = false;\n"
    "                    bool has_full = false;\n"
    "                    for (uint32_t i = 0; i < hparams.n_layer; ++i) {\n"
    "                        if (hparams.n_head_kv(i) == 0) {\n"
    "                            has_zero = true;\n"
    "                        } else {\n"
    "                            has_full = true;\n"
    "                        }\n"
    "                    }\n"
    "                    if (has_zero && has_full) {\n"
    "                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {\n"
    "                            hparams.recurrent_layer_arr[i] = (hparams.n_head_kv(i) == 0);\n"
    "                        }\n"
    "                    } else {\n"
    "                        for (uint32_t i = 0; i < hparams.n_layer; ++i) {\n"
    "                            hparams.recurrent_layer_arr[i] = ((i + 1) % full_attn_interval != 0);\n"
    "                        }\n"
    "                    }\n"
    "                }"
)
if "Prefer per-layer head_count_kv==0 as recurrent" not in text:
    if old_rec not in text:
        raise SystemExit(f"recurrent-layer anchor not found in {path}")
    text = text.replace(old_rec, new_rec, 1)

# --- 3) ssm_dt: bias suffix or bare name ---
old_dt = (
    "                            // GGUF: ssm_dt [n_v_heads] (no \"bias\" suffix), ssm_a [n_v_heads] (1D)\n"
    "                            layer.ssm_dt       = create_tensor(tn(LLM_TENSOR_SSM_DT,              i), {n_v_heads}, 0);"
)
new_dt = (
    "                            // GGUF: ssm_dt may be blk.N.ssm_dt.bias (ornith) or blk.N.ssm_dt (legacy)\n"
    "                            layer.ssm_dt       = create_tensor(tn(LLM_TENSOR_SSM_DT, \"bias\", i), {n_v_heads}, TENSOR_NOT_REQUIRED);\n"
    "                            if (layer.ssm_dt == nullptr) {\n"
    "                                layer.ssm_dt   = create_tensor(tn(LLM_TENSOR_SSM_DT,              i), {n_v_heads}, 0);\n"
    "                            }"
)
if "ssm_dt may be blk.N.ssm_dt.bias" not in text:
    if old_dt not in text:
        raise SystemExit(f"ssm_dt anchor not found in {path}")
    text = text.replace(old_dt, new_dt, 1)

if text == orig:
    print(f"already patched {path}")
else:
    path.write_text(text)
    print(f"patched {path} (qwen35 rope/ssm_dt/recurrent compat)")
PY
}

if command -v python3 >/dev/null 2>&1; then
  run_python python3
  exit 0
fi
if command -v python >/dev/null 2>&1; then
  run_python python
  exit 0
fi

echo "python/python3 required to apply qwen35 GGUF compat patches" >&2
exit 1
