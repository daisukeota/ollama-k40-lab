# Ollama K40 Lab (CC 3.5 / sm_35)

NVIDIA **Tesla K40** (Compute Capability **3.5**) 向けに、[dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37)（K80 / sm_37 向け Kepler フォーク）を **`sm_35` CUBIN** でビルドし、Dokploy 上で動かす実験リポジトリです。

上流 Ollama も公開 `dogkeeper886/ollama37` イメージも、K40 ではそのまま使えません。

- 上流: Kepler（CC 3.5/3.7）非サポート
- Hub の ollama37: **sm_37 起点**（`sm_35` なし）→ K40 不可
- 本リポジトリ: ollama37 **v2.3.9** ソース + `CMAKE_CUDA_ARCHITECTURES=35-real` + K40 用 rope / projector パッチ

## ゴール

| 項目 | 内容 |
|------|------|
| GPU | Tesla K40 (`sm_35`) |
| ホストドライバ | **470 系**（Kepler 最終） |
| CUDA（ビルド） | **11.4**（`dogkeeper886/ollama37-builder`） |
| Ollama 系 | **ollama37 v2.3.9** ベース（`ollama -v` → `2.3.9-k40`） |
| デプロイ | Dokploy Compose |

Qwen3.5 / `ornith-1.5` / Gemma 4 など ollama37 が追従している世代を K40 で動かすことが目的です。

### NVIDIA 470 系ライブラリの補完（Dokploy パッチ不要）

ホストの NVIDIA ドライバが正常でも、NVIDIA Container Toolkit が `libcuda.so.1` や `libnvidia-ml.so.1` を注入しない場合があります。本 Compose はホストのドライバディレクトリを読み取り専用でマウントし、通常のライブラリ検索パスに追加します。ホストの NVIDIA ドライバや Docker のグローバル設定は変更しません。

- 既定のパス: `/usr/lib/x86_64-linux-gnu/nvidia/tesla-470`（sapphire の Debian 系 470.256.02 で検証）
- 異なる配置の K40 ホストでは、`NVIDIA_LEGACY_DRIVER_DIR` を **実際の 470 系ライブラリディレクトリ** に設定してください。Dokploy の環境変数またはローカルの `.env` で指定できます。
- ディレクトリには `libcuda.so.1` と `libnvidia-ml.so.1` および各リンク先の実体が必要です。ホストのドライバと異なるバージョンのライブラリを混在させないでください。
- パスが存在しない場合は Compose を失敗させ、空のディレクトリの自動作成を防ぎます。ホストの `/usr/lib` 全体や Docker ソケットはマウントしません。
- 以前の Dokploy `docker-compose.yml` パッチを解除し、GitHub の `main` の Compose を利用してください。既存の `ollama_k40_data` モデルボリュームと GPU 指定は保持されます。

ホストでパスを確認する例:

```bash
nvidia-smi
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1
readlink -f /usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1
```

デプロイ後に `docker exec ollama-k40c nvidia-smi` と `docker exec ollama-k40c ollama ps` で GPU の認識・モデルの割り当てを確認してください。別ホストでの動作を保証するものではありません。

## クイックスタート（Dokploy）

1. 本リポジトリを Dokploy の Compose サービスとして追加
2. **Compose Path:** `./docker-compose.yml`
3. Build を有効化して Deploy（**初回は長い** — builder イメージ取得 + CUDA コンパイルで数十分〜）
4. 確認:

```bash
docker exec ollama-k40c ollama -v
docker exec ollama-k40c nvidia-smi
docker exec ollama-k40c ollama pull ornith-1.5:9b
curl -s http://127.0.0.1:11434/api/tags | head -c 300
```

Structured Outputs の簡単な確認（モデルは pull 済みのものに合わせて変更）:

```bash
curl -s http://127.0.0.1:11434/api/chat -d '{
  "model": "deepseek-r1",
  "stream": false,
  "format": {
    "type": "object",
    "properties": {
      "name": { "type": "string" },
      "ok": { "type": "boolean" }
    },
    "required": ["name", "ok"]
  },
  "messages": [
    { "role": "user", "content": "Say hello as JSON with name and ok=true" }
  ]
}'
```

## ローカル / サーバでのビルド

```bash
git clone https://github.com/daisukeota/ollama-k40-lab.git
cd ollama-k40-lab
docker compose build
docker compose up -d
```

ollama37 のタグを上げる場合:

```bash
docker compose build --build-arg OLLAMA37_REF=v2.3.9 --build-arg OLLAMA_VERSION=2.3.9-k40
```

> Hub の `dogkeeper886/ollama37` を pull して K40 で動かさないでください。必ず本 Dockerfile で `35-real` をビルドします。

## ビルドでやっていること

1. `dogkeeper886/ollama37-builder`（Rocky 8 / CUDA 11.4 / GCC 10 / CMake 4 / Go）を利用
2. `dogkeeper886/ollama37` を `OLLAMA37_REF`（既定 `v2.3.9`）で shallow clone
3. `apply-qwen35-rope-sections.sh` で rope.dimension_sections の 3/4 両対応を入れる
4. CMake preset `CUDA 11 K80` のツールチェーンを使い、**`-DCMAKE_CUDA_ARCHITECTURES=35-real`** で上書き
5. `cmake --build` / `--install` で `dist/lib/ollama` を生成
6. `go build` して `2.3.9-k40` をバージョン文字列に焼き込み
7. slim な Rocky 8 minimal ランタイムへバイナリ・GGML/CUDA・libstdc++ をコピー

詳細は [docs/build-notes.md](docs/build-notes.md)。

## OpenFoodFlow との接続

OpenFoodFlow staging はホスト公開の `11434` を `host.docker.internal:11434` 経由で呼びます。

- 本 Compose を **既存の `ollama-k40c-v0314` の置き換え**として使う場合、ポート `11434` の衝突に注意
- モデルボリュームを引き継ぐ場合は `docker-compose.yml` の volume 名を合わせてください
- **GPU 0（K40）を本サービスが専有**する想定。PaddleOCR などには GPU 1 か CPU を割り当てる（[docs/troubleshooting.md](docs/troubleshooting.md)）

## トラブルシュート

詳細は [docs/troubleshooting.md](docs/troubleshooting.md)（`nvidia-uvm`、VRAM が増えない、デュアル GPU、412）。

```bash
# ホスト（CUDA に必須）
nvidia-modprobe -u -c=0

docker exec ollama-k40c nvidia-smi
docker exec ollama-k40c ollama ps
```

## 制限・リスク

- 上流非サポート構成です。モデルや ollama37 タグによってビルド／実行が壊れることがあります
- K40 12GB では 7–8B 級（Q4）が現実的な上限に近いです（`deepseek-r1:latest` ~5.2GB は狙える）
- Kepler 向けドライバ 470 と新しいカーネルの相性に注意してください
- [ollama37](https://github.com/dogkeeper886/ollama37) の Docker Hub イメージは **K80 (sm_37) 向け**であり、K40 では使えません

## ライセンス

Ollama / ollama37 本体は MIT。本リポジトリの Dockerfile / ドキュメントも MIT とします。

## 関連リンク

- [ollama/ollama](https://github.com/ollama/ollama)
- [dogkeeper886/ollama37](https://github.com/dogkeeper886/ollama37)
- [dogkeeper886/ollama-k80-lab](https://github.com/dogkeeper886/ollama-k80-lab)
- [daisukeota/ollama-v0.3.14-cc35-dokploy](https://github.com/daisukeota/ollama-v0.3.14-cc35-dokploy)
- [OpenFoodFlow ollama-structured-outputs](https://github.com/daisukeota/openfoodflow/blob/main/docs/operations/ollama-structured-outputs.md)（プライベートの場合はローカル docs を参照）


## Gemma 4 E4B: GPU レイヤー固定と CPU 表示の解釈

sapphire の Tesla K40c (11,441 MiB)、ollama37 v2.3.9-k40 で `gemma4:e4b-it-q4_K_M` を検証しました。Open WebUI の管理者 > モデル > 対象モデルの高度なパラメータを以下に設定します。

| パラメータ | 設定 |
|---|---|
| Function Calling | Native |
| `num_ctx` | 16384 |
| `num_gpu` | 43（E4B の全推論レイヤー数） |

明示的な `num_gpu=43` でロードが成功し、ログは `offloaded 43/43 layers to GPU`。VRAM 使用量 4,312 MiB、空き 7,129 MiB（他モデルなし）。`ollama ps` の 40%/60% CPU/GPU は推論レイヤーの CPU 実行率ではありません。

- 入力埋め込み、per-layer token embedding、および画像・音声の重みの一部は設計上ホストメモリに配置されます（[上流の実装](https://github.com/dogkeeper886/ollama37/blob/v2.3.9/ml/backend/ggml/ggml.go#L387-L403)）。
- 実ログではモデル重み GPU 2.9 GiB / CPU 3.6 GiB、KV キャッシュ GPU 318.5 MiB、compute graph GPU 728.6 MiB / CPU 26 MiB。CPU 使用が完全にゼロになるわけではありません。
- GPU レイヤー数を明示すると、GPU メモリ割り当て失敗時に自動でレイヤー数を減らす動作を抑制できます。ただし GPU 認識失敗時なども絶対に CPU 実行しない保証ではありません。ロードログで実配置を確認してください。他モデルに 43 を一律適用しないでください。
- このフォークの CUDA 11.4 向け Flash Attention 判定は CC 7.0 のみ許可しており、K40 (CC 3.5) は対象外です（[上流の実装](https://github.com/dogkeeper886/ollama37/blob/v2.3.9/ml/device.go#L442-L465)）。Flash Attention に依存する KV 量子化も未適用です。
- 環境変数やコンテナの全診断ログには認証情報が含まれる可能性があるため、共有せず限定ログで確認してください。

```bash
docker exec ollama-k40c ollama ps
docker exec ollama-k40c nvidia-smi
docker logs --since 10m ollama-k40c 2>&1 | grep -E 'msg="offloaded [0-9]+/[0-9]+ layers to GPU"'
```

API を直接利用する場合も `options: {"num_ctx":16384,"num_gpu":43}` を指定してください。Open WebUI のモデル固有設定であり、他ホストへ共通展開する Compose の既定値は変更しません。


### E4B: long MCP tool schema の `num_batch` チューニング（2026-12-20 JST）

同じ 40 個の人工ツール定義（プロンプト評価 10,552 tokens）を Ollama の `/api/chat` へ送信し、`num_ctx=16384`、`num_gpu=43`、`think=false`、`num_predict=8` を固定した。各回 `keep_alive=0` でモデルを解放し、512 → 1024 → 2048 と逆順で各 2 回測定。VRAM は nvidia-smi の定期サンプリングによる最大観測値。

| num_batch | Prefill tokens/s (1回目 / 2回目) | 平均 tokens/s | 平均 prefill 時間 | 最大観測 VRAM |
|---:|---:|---:|---:|---:|
| 512 | 366.02 / 366.02 | 366.02 | 28.829 s | 4314 MiB |
| 1024 | 373.08 / 372.86 | 372.97 | 28.292 s | 4827 MiB |
| 2048 | 372.18 / 371.08 | 371.63 | 28.394 s | 5385 MiB |

6 回すべて成功、43/43 GPU レイヤーを維持。1024 は 512 より平均約 1.9% 高速。2048 に増やしても改善せず VRAM 消費が増えるため、Open WebUI の E4B 固有設定に **num_batch=1024** を保存した。さらに 52 個の人工ツール定義（13,725 tokens）で指定した関数名・引数による Native Function Calling の生成を確認（37.695 s、364.11 tokens/s、最大観測 VRAM 4831 MiB）。ツール自体は実行していない。

これは人工入力による比較であり、実際の MCP スキーマや画像付き入力の処理速度・VRAM 使用量は異なる。Compose、Ollama バイナリ、他モデル、他ホストの共通設定は変更しない。
