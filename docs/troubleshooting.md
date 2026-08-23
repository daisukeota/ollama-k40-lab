# Host / runtime troubleshooting — Ollama K40 Lab

Patterns adapted from [dogkeeper886/ollama37 docker README](https://github.com/dogkeeper886/ollama37/blob/main/docker/README.md)
and the k80-lab workflow, specialized for **Tesla K40 (sm_35)** on driver **470**.

## sapphire デュアル GPU（推奨割り当て）

| GPU | 例 | 用途 |
|-----|-----|------|
| **0** | Tesla K40c 12GB | **本リポジトリの Ollama**（`NVIDIA_VISIBLE_DEVICES=0`） |
| **1** | GeForce ~2GB | OpenFoodFlow `paddle-ocr` など（別 Compose） |

`NVIDIA_VISIBLE_DEVICES=all` のままだと、Ollama が GeForce を選んだり、Paddle が K40 を掴んで **CUDA 非対応で CPU フォールバック**したりします。

## GPU が見えない / モデルが VRAM を使わない

### 1. コンテナから nvidia-smi

```bash
docker exec ollama-k40c nvidia-smi
```

K40 だけ見えること（GeForce が混ざらないこと）を確認。

### 2. nvidia-uvm デバイス欠落（k80-lab と同症状）

**症状:** コンテナ内で `nvidia-smi` は動くが、Ollama が **0 GPUs** / 推論が CPU。

**原因:** ホストで `/dev/nvidia-uvm` が無い。`nvidia-smi` は不要だが CUDA アプリは必要。

**ホストで:**

```bash
nvidia-modprobe -u -c=0
ls -l /dev/nvidia-uvm*
docker restart ollama-k40c
```

ログ例:

```text
Nvidia GPU detected ... Tesla K40c ... vram=11441 MiB
```

### 3. ドライバと CUDA

| 項目 | 値 |
|------|-----|
| ホストドライバ | **470.x**（Kepler 最終） |
| ビルド CUDA | **11.4** |
| CUBIN | **sm_35 のみ** |

ドライバを 525+ に上げると **K40 が消えます**。上げないでください。

### 3b. モデル未ロードなのに K40 が GPU-Util 100% / VRAM 0 / Processes 空

**症状:**

```text
| 0 Tesla K40c ... | 0MiB / 11441MiB | 100% |
| Processes: (GPU 0 に何も無い) |
```

電力もアイドルより高い（例: ~70W）。GeForce（GPU 1）の python は無関係。

**原因:** 直前の CUDA 異常終了（例: ornith の `qwen3vl_merger` SIGSEGV）後に、ドライバ 470 + Kepler で **計算状態だけ残る**ことがある。プロセス表に出ない「ゾンビ busy」。

**対処（ホスト sapphire、この順）:**

```bash
# 誰が /dev/nvidia0 を掴んでいるか（psmisc が無い場合は apt install psmisc）
sudo fuser -v /dev/nvidia0 /dev/nvidia-uvm 2>&1 || true
docker ps --format '{{.Names}}' | grep -i ollama || true

# Ollama を止めてから GPU reset
docker stop ollama-k40c 2>/dev/null || true
sudo nvidia-smi --gpu-reset -i 0
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used,power.draw,pstate --format=csv

# Persistence Mode（K40 で Util 100% / P0 張り付きを抑える）
# -pm 1 が Unknown Error → persistenced が動いていない
sudo apt-get install -y nvidia-persistenced psmisc 2>/dev/null || true
sudo systemctl enable --now nvidia-persistenced
# または: sudo nvidia-persistenced --user
sudo nvidia-smi -i 0 -pm 1
nvidia-modprobe -u -c=0
nvidia-smi -i 0 --query-gpu=utilization.gpu,memory.used,power.draw,pstate,persistence_mode --format=csv

docker start ollama-k40c
```

復旧の目安: **Persistence-M = On**、Util が低い、電力が下がる（アイドルで ~20–40W 付近が多い）。  
reset 後も VRAM 0 のまま Util 100% / P0 / ~70W で `-pm 1` 失敗、という組み合わせは「ゾンビ計算」より **persistenced 不整合 + Kepler のメーター張り付き**が多いです。

**`-pm 1` → Unknown Error（sapphire で実測）:**

`nvidia-smi` が **Driver 470.x** なのに、Debian の `nvidia-persistenced` が **550.x** など別世代だと失敗する。

```bash
nvidia-smi | head -3
nvidia-persistenced --version 2>&1 || true
dpkg -l 'nvidia-persistenced' 'nvidia-driver*' 'nvidia-legacy*' 2>/dev/null | grep -E '^ii|^hi'

# 550 系 daemon を止め、470 と同世代の persistenced を使う
sudo systemctl stop nvidia-persistenced
sudo systemctl disable nvidia-persistenced

# 470 の .run / CUDA 11.4 系を入れている場合、同梱バイナリを探す
type -a nvidia-persistenced
ls -l /usr/bin/nvidia-persistenced /usr/lib/nvidia*/bin/nvidia-persistenced 2>/dev/null

# 470 付属で起動（パスは環境に合わせる）
sudo /usr/bin/nvidia-persistenced --verbose
# または NVIDIA 470 ブランチの nvidia-persistenced を入れ直す

sudo nvidia-smi -i 0 -pm 1
nvidia-smi -i 0 --query-gpu=persistence_mode,utilization.gpu,power.draw,pstate --format=csv
```

550 のパッケージを残したまま 470 モジュールだけ使う混在は避ける。K40 は **470 系ユーザー空間に揃える**。

`gpu-reset` が「in use」で失敗したら:

```bash
sudo fuser -k /dev/nvidia0
# それでもダメなら nvidia_uvm 再ロード（他 GPU コンテナも一瞬止まる）
sudo systemctl stop docker
sudo rmmod nvidia_uvm
sudo nvidia-modprobe -u -c=0
sudo systemctl start docker
sudo nvidia-smi --gpu-reset -i 0
sudo nvidia-smi -i 0 -pm 1
```

復旧後は Util が数 %〜数十 % 未満、VRAM 0、電力が下がることを確認。

### 4. 推論中に VRAM が増えない

```bash
# 別ターミナルで監視
watch -n1 nvidia-smi

docker exec ollama-k40c ollama run deepseek-r1 "hello"
docker exec ollama-k40c ollama ps
docker logs ollama-k40c 2>&1 | grep -iE 'gpu|cuda|vram|layer'
```

CPU フォールバック時は GPU Memory がほぼ増えません。

### 5. ポート衝突

```bash
sudo ss -lptn 'sport = :11434'
# 旧 ollama-k40c-v0314 を止めてから本 Compose を上げる
```

### 6. `pull model manifest: 412`（newer version of Ollama）

**症状:**

```text
Error: pull model manifest: 412:
The model you are attempting to pull requires a newer version of Ollama.
```

**原因:** コンテナが古いバイナリ（例: 上流 Ollama v0.5.4）のまま。`deepseek-r1`（latest）は Qwen3 系で、ollama37 世代のサーバが必要。

**対処:**

```bash
docker exec ollama-k40c ollama -v
# 期待例: 2.3.0-k40
# まだ 0.5.x / 2.2.x なら本リポジトリの Dockerfile で再ビルド / 再デプロイ
```

ビルド待ちの一時回避（Qwen2.5 蒸留）:

```bash
docker exec ollama-k40c ollama pull deepseek-r1:7b
```

### 7. `qwen35.rope…` / `ssm_dt` / `exit status 2` + `qwen3vl_merger`（ornith）

**症状 A/B:** rope length / missing `ssm_dt` → GGUF 互換パッチ（再ビルド）が必要。

**症状 C（ロード後 SIGSEGV）:**

```text
clip_init: failed ... unknown projector type: qwen3vl_merger
SIGSEGV: segmentation violation
... NewMtmdContext ...
```

**原因:** `ornith-1.5` は text + vision projector 同梱。ollama37 の clip は `qwen3vl_merger` 未対応。vision 付きだと llama_compat に落ちてクラッシュ。

**対処:** 本リポジトリの `apply-qwen35-text-only-projector.sh` 入りイメージを使う（qwen35 系は projector を無視し、ネイティブ engine でテキスト専用ロード）。画像入力は非対応。

```bash
docker exec ollama-k40c ollama run ornith-1.5:9b "hi"
```

### 8. Hub の `dogkeeper886/ollama37` を K40 に載せた

**症状:** モデルロード失敗、CUBIN / arch 不一致、GPU フォールバック。

**原因:** 公開イメージは `sm_37` 起点で **`sm_35` を含まない**。

**対処:** 必ず本リポジトリの Compose で `35-real` ビルドした `ollama-k40-lab:local` を使う。

## デプロイ後の確認コマンド

```bash
docker exec ollama-k40c ollama -v
docker exec ollama-k40c nvidia-smi
docker exec ollama-k40c ollama pull ornith-1.5:9b
docker exec ollama-k40c ollama run ornith-1.5:9b "1+1は？"
curl -s http://127.0.0.1:11434/api/tags | head -c 300
```

## OpenFoodFlow との共存

- OpenFoodFlow は `OLLAMA_BASE_URL=http://host.docker.internal:11434`
- PaddleOCR は **K40 では動かない**（現行 wheel が sm_35 / ドライバ 470×cu118 非対応）
- Paddle は **CPU** か、対応するなら **GPU 1 + CUDA 11.2 系 wheel**（openfoodflow 側 docs 参照）

## デバッグ環境変数

`docker-compose.yml` で一時的に:

```yaml
- OLLAMA_DEBUG=1
- GGML_CUDA_DEBUG=1
```
