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
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
if "ignoring split vision projector; loading text-only" in text:
    print(f"already patched {path}")
    raise SystemExit(0)

old = """\tif len(projectors) == 0 {
\t\ttextProcessor, err = model.NewTextProcessor(modelPath)
\t} else {
\t\terr = errors.New("split vision models aren't supported")
\t}"""

new = """\tif len(projectors) == 0 {
\t\ttextProcessor, err = model.NewTextProcessor(modelPath)
\t} else if arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" {
\t\t// Library models like ornith-1.5 ship qwen3vl_merger. ollama37 llama clip
\t\t// does not support it (SIGSEGV after unknown projector type). Text-only
\t\t// on the native engine; vision remains unsupported on Kepler/K40.
\t\tslog.Warn("ignoring split vision projector; loading text-only", "arch", arch, "projectors", len(projectors))
\t\tprojectors = nil
\t\ttextProcessor, err = model.NewTextProcessor(modelPath)
\t} else {
\t\terr = errors.New("split vision models aren't supported")
\t}"""

# Also accept spaces-only indentation variants from some checkouts
if old not in text:
    old_sp = old.replace("\t", "    ")
    new_sp = new.replace("\t", "    ")
    if old_sp in text:
        text = text.replace(old_sp, new_sp, 1)
    else:
        raise SystemExit(f"server.go projector anchor not found in {path}")
else:
    text = text.replace(old, new, 1)

path.write_text(text)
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
