#!/usr/bin/env bash
# For qwen35-family models that ship a split vision projector (e.g. ornith-1.5 with
# qwen3vl_merger): prefer text-only on the native ollama engine instead of falling
# back to llama_compat, which SIGSEGVs on unknown projector types.
set -euo pipefail

f="${1:-llm/server.go}"
test -f "$f"

run_python() {
  local py="$1"
  "$py" - "$f" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")
if "ignoring split vision projector; loading text-only" in text:
    print(f"already patched {path}")
    raise SystemExit(0)

# ollama37 >= v2.3.9 has upstream split-vision support for gemma4v and
# qwen35. Preserve our existing K40 text-only qwen policy without overriding
# the new gemma4v/gemma4uv routing or the projector loader.
if 'projectorType(projectors[0]) == "gemma4v"' in text:
    anchor = '\tif envconfig.NewEngine() || f.KV().OllamaEngineRequired() {\n'
    if text.count(anchor) != 1:
        raise SystemExit(f"engine gate anchor not unique in {path}")
    guard = (
        '\t\tif len(projectors) > 0 && (arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next") {\n'
        '\t\t\tslog.Warn("ignoring split vision projector; loading text-only", "arch", arch, "projectors", len(projectors))\n'
        '\t\t\tprojectors = nil\n'
        '\t\t}\n'
    )
    text = text.replace(anchor, anchor + guard, 1)
    path.write_text(text, encoding="utf-8")
    print(f"patched {path} (preserve qwen text-only, retain Gemma4 vision routing)")
    raise SystemExit(0)

# Flexible whitespace: tabs or spaces, any indent depth.
pattern = re.compile(
    r"^(?P<indent>[ \t]*)if len\(projectors\) == 0 \{\n"
    r"(?P=indent)(?P<inner>[ \t]+)textProcessor, err = model\.NewTextProcessor\(modelPath\)\n"
    r"(?P=indent)\} else \{\n"
    r"(?P=indent)(?P=inner)err = errors\.New\(\"split vision models aren't supported\"\)\n"
    r"(?P=indent)\}",
    re.MULTILINE,
)
m = pattern.search(text)
if not m:
    for i, line in enumerate(text.splitlines(), 1):
        if "projectors" in line or "split vision" in line or "NewTextProcessor" in line:
            if any(k in line for k in ("len(", "split vision", "NewTextProcessor", "else")):
                print(f"near {i}: {line!r}", file=sys.stderr)
    raise SystemExit(f"server.go projector anchor not found in {path}")

indent, inner = m.group("indent"), m.group("inner")
new = (
    f"{indent}if len(projectors) == 0 {{\n"
    f"{indent}{inner}textProcessor, err = model.NewTextProcessor(modelPath)\n"
    f"{indent}}} else if arch == \"qwen35\" || arch == \"qwen35moe\" || arch == \"qwen3next\" {{\n"
    f"{indent}{inner}// Library models like ornith-1.5 ship qwen3vl_merger. ollama37 llama clip\n"
    f"{indent}{inner}// does not support it (SIGSEGV after unknown projector type). Text-only\n"
    f"{indent}{inner}// on the native engine; vision remains unsupported on Kepler/K40.\n"
    f"{indent}{inner}slog.Warn(\"ignoring split vision projector; loading text-only\", \"arch\", arch, \"projectors\", len(projectors))\n"
    f"{indent}{inner}projectors = nil\n"
    f"{indent}{inner}textProcessor, err = model.NewTextProcessor(modelPath)\n"
    f"{indent}}} else {{\n"
    f"{indent}{inner}err = errors.New(\"split vision models aren't supported\")\n"
    f"{indent}}}"
)

text = pattern.sub(new, text, count=1)
path.write_text(text, encoding="utf-8")
print(f"patched {path} (qwen35 text-only when projector present)")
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

echo "python/python3 required" >&2
exit 1
