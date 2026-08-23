# Patches / deltas vs ollama37 (K80)

This lab builds [dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37) and applies only what K40 / library skew needs.

## CUDA architecture (required)

ollama37’s `CUDA 11 K80` preset compiles:

```text
37-real;50-real;52-real;60-real;61-real;70-real;75-real;80-real;86-real
```

The Dockerfile keeps that preset’s toolchain but overrides:

```text
-DCMAKE_CUDA_ARCHITECTURES=35-real
```

so the image contains native CUBIN for Tesla K40 (`sm_35`) only.

**Do not** run `dogkeeper886/ollama37` from Docker Hub on a K40 — those binaries have no `sm_35` CUBIN.

## `apply-qwen35-rope-sections.sh` (required for ornith-1.5)

ollama37 (through `v2.3.0`)’s llama.cpp path still mismatches newer library GGUFs:

| Skew | Without patch | With patch |
|------|---------------|------------|
| `qwen35.rope.dimension_sections` | expects length **3** | accept **3 or 4** |
| `blk.N.ssm_dt` | requires bare `ssm_dt` | also accept `ssm_dt.bias` |
| hybrid layers | interval heuristic only | prefer `head_count_kv==0` (Go-compatible) |

Without the ssm_dt fix:

```text
missing tensor 'blk.0.ssm_dt'
```

Native Go engine already accepts `ssm_dt,alt:ssm_dt.bias`; K40 often still hits the llama.cpp loader, so this rewrite is required.

## `apply-qwen35-text-only-projector.sh` (required for ornith-1.5)

`ornith-1.5` ships a split vision projector (`qwen3vl_merger`). ollama37’s llama clip path does not support it and **SIGSEGVs** after:

```text
unknown projector type: qwen3vl_merger
```

The script makes qwen35-family loads **ignore the projector** and use the native ollama engine text-only.

Compose also sets `OLLAMA_SKIP_PROJECTOR=1` so a llama_compat fallback cannot re-enter the crashing clip path.

## Go CC floor (optional / legacy)

Older Ollama trees exposed:

```go
var (
	CudaComputeMajorMin = "5"
	CudaComputeMinorMin = "0"
)
```

The Dockerfile greps for `CudaComputeMajorMin` and, if present, rewrites major/minor toward **3.5**.
On ollama37 v2.x this symbol is typically absent; CUBIN match is what matters.
