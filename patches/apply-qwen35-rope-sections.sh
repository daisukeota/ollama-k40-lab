#!/usr/bin/env bash
# Accept qwen35.rope.dimension_sections length 3 (legacy) or 4 (ornith / new library GGUF).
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
old = (
    "                // qwen3.5 has 3 rope sections (not 4 like qwen2vl); pad 4th with 0\n"
    "                ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);"
)
new = (
    "                // Legacy qwen3.5 GGUF: length 3. Newer library exports (ornith-1.5): length 4.\n"
    "                // Accept both so existing qwen3.5 and ornith load on the same binary.\n"
    "                try {\n"
    "                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);\n"
    "                } catch (const std::runtime_error &) {\n"
    "                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);\n"
    "                }"
)
if old not in text:
    raise SystemExit(f"anchor not found in {path}")
path.write_text(text.replace(old, new, 1))
print(f"patched {path} (qwen35 rope.dimension_sections 3-or-4)")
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

# Fallback: GNU sed (ollama37-builder is Rocky 8)
if ! grep -q 'qwen3.5 has 3 rope sections' "$f"; then
  echo "anchor not found in $f" >&2
  exit 1
fi

sed -i \
  '/qwen3.5 has 3 rope sections (not 4 like qwen2vl); pad 4th with 0/{
    N
    s|.*|                // Legacy qwen3.5 GGUF: length 3. Newer library exports (ornith-1.5): length 4.\n                // Accept both so existing qwen3.5 and ornith load on the same binary.\n                try {\n                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);\n                } catch (const std::runtime_error \&) {\n                    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 3, true);\n                }|
  }' "$f"

grep -q 'Newer library exports (ornith-1.5)' "$f"
echo "patched $f via sed (qwen35 rope.dimension_sections 3-or-4)"