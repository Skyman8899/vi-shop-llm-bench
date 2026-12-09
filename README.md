# vi-shop-llm-bench

Benchmark open-weight instruction models on Vietnamese product copy for small online shops, using vLLM on AMD Instinct GPUs (ROCm).

**Status:** harness only. This repository has no measured GPU numbers. The results table is empty until a real run on AMD Developer Cloud is exported.

## Intended use

This project benchmarks open-weight instruction models (vLLM on ROCm) at writing Vietnamese product descriptions for small online shops: Shopee-style bullets, a short Facebook/TikTok post, and five title options, from structured product facts.

On AMD Developer Cloud (one MI300X) it will measure throughput and latency (tokens/s, p50/p95, several client batch sizes) and run automatic checks for Vietnamese diacritics, length, attribute coverage, and unverifiable health claims. Generated samples are kept for human review.

The catalog is synthetic. No GPU figures are claimed here until a real run is exported. The comparison is for choosing a practical open model for that copywriting workflow.

## Motivation

Small Vietnamese shops on Shopee, TikTok Shop, and Facebook need product text that follows the facts they already have: name, material, weight, price. This repo is a small, repeatable way to compare open instruction models on that task, and to measure tokens per second on an MI300X under a fixed protocol when that GPU run happens.

The comparison is cost, speed, and a few automatic quality screens, plus samples a person can read. It is an independent project. It is not an AMD partnership, and it does not report customers, revenue, or a winner.

## Tóm tắt bằng tiếng Việt

Repo này so sánh mô hình ngôn ngữ mở khi viết mô tả sản phẩm tiếng Việt cho shop nhỏ (Shopee, TikTok Shop, Facebook): mô tả gạch đầu dòng, bài bán ngắn, và 5 tiêu đề. Dữ liệu trong `data/products_vi.jsonl` là hàng **giả lập**, không phải sản phẩm hay shop có thật.

Phần chạy trên AMD Developer Cloud (GPU MI300X, vLLM, ROCm) sẽ đo token/giây, độ trễ p50/p95, vài mức batch, cùng các kiểm tra tự động: có dấu tiếng Việt, độ dài, có nêu thuộc tính đã cho, và có câu hứa công dụng y tế hay không. Mẫu sinh ra để người đọc lại.

Chưa có số đo GPU. Bảng kết quả cố ý để trống cho đến khi chạy thật xong.

## Layout

```
bench/                  benchmark code (prompts, checks, vLLM client, mock backend)
data/products_vi.jsonl  30 synthetic products
scripts/run_amd_cloud.sh
tests/                  pytest
results/                placeholder only; real runs are gitignored until you publish them
```

## Synthetic products

`data/products_vi.jsonl` has 30 rows: handmade goods, dried food, clothing, and cosmetics. Each row has `name`, `category`, `attributes`, `price_vnd`, `target_platform` (`Shopee`, `TikTok Shop`, or `Facebook`), and `"synthetic": true`.

Workshop names in the titles (Nhà Mơ, Tiệm Chỉ Nhỏ, Gốm Sương, Xưởng Bé, Vườn Nhà Lan, Gác Nhỏ, Tiệm Môi Nhỏ) are fictional. Place names are only scene-setting. Do not treat any row as a real listing. `python -m bench validate-data` fails if a row is not marked synthetic.

## Models

Ids were read from the public Hugging Face model API on 2026-12-09. Recheck them if a repo is renamed before the GPU run. Nothing in this table is a benchmark score.

| Key | Hugging Face id | In the default GPU set | Notes |
| --- | --- | --- | --- |
| `qwen2.5-7b-instruct` | `Qwen/Qwen2.5-7B-Instruct` | yes | Apache-2.0 on the model card. Ungated. |
| `qwen3-8b` | `Qwen/Qwen3-8B` | yes | Apache-2.0. Post-trained 8.2B model (there is no separate `-Instruct` repo). The server is started with thinking mode off. Not yet executed on ROCm in this repo. |
| `seallms-v3-7b-chat` | `SeaLLMs/SeaLLMs-v3-7B-Chat` | yes | SEA chat model that includes Vietnamese. HF license field is `other`; read the card before use. |
| `llama-3.1-8b-instruct` | `meta-llama/Llama-3.1-8B-Instruct` | no | Llama 3.1 license, gated. Needs an accepted HF gate and `HF_TOKEN`. |
| `gemma-2-9b-it` | `google/gemma-2-9b-it` | no | Gemma license, gated. Same token requirement. This is the Gemma-class 9B entry. |
| `vistral-7b-chat` | `Viet-Mistral/Vistral-7B-Chat` | no | Vietnamese chat model, AFL-3.0, gated. The model card says a specific chat template matters. Marked runtime-uncertain until a smoke load on vLLM. |
| `qwen2.5-0.5b-instruct` | `Qwen/Qwen2.5-0.5B-Instruct` | no | Tiny model for an optional CPU or first-container smoke. Different size class. Keep it out of the 7B–9B table. |

`SeaLLMs/SeaLLM-7B-v2.5` exists but is not in the catalog. Its card requires a strict BOS and a custom chat string. v3-Chat is the SeaLLM-family entry used here.

`python -m bench list-models` prints the catalog.

## Tasks and checks

Prompts live in `bench/prompts.py` (Vietnamese):

1. **shopee** — bullet description in the Shopee style.
2. **social** — short Facebook/TikTok sales post.
3. **titles** — exactly five title lines.

Every product is run through all three tasks. The product's `target_platform` is included in the prompt so the voice can follow the shop's main channel.

The brief states target lengths. Automatic gates are wider, so near-miss copy is kept for review:

- Vietnamese diacritic ratio (share of letters that carry a Vietnamese mark, including `đ`).
- Character length, and for titles an exact count of five lines.
- Attribute coverage: share of attribute values that appear verbatim.
- Name coverage: exact name, or most of the significant tokens.
- Price present (raw digits or `159.000` style) on the Shopee and social tasks.
- Banned-claim screen for unverifiable medical wording (`chữa khỏi`, `100% hiệu quả`, `thần dược`, and a few English equivalents). A nearby `không` / `chẳng` suppresses the hit. This screen misses paraphrases, so read the samples.

A row can have a real speed measurement and still fail these screens. The screens are not a writing score.

## Metrics

For each model, task, and client batch size the run records:

- completion tokens/s over the wall-clock makespan of that group
- latency p50 and p95 (linear percentile on successful requests only)
- token counts from vLLM's `usage` field when the server sends it
- the automatic check rates above

Batch size is how many requests are in flight. vLLM batches them on the server. Failed requests count as errors and are left out of latency and token totals. Their time still sits inside the makespan.

Output of one run:

- `run_meta.json` — protocol, model ids, disclaimer
- `metrics.json` / `metrics.csv`
- `quality_summary.csv`
- `samples.jsonl` — prompt, text, and checks for human review
- `READ_ME_FIRST.txt`

`publishable` is true only when the backend was a live server, token counts came from server usage, every request in that row succeeded, and the process was started with `--gpu-run-confirmed` (the GPU path of the shell script sets this after it sees `/dev/kfd`). Mock rows are never publishable. A publishable row is still not an MI300X number until you read `host_rocminfo.txt` from that run.

## How to run

Python 3.10+ is enough for the dry run. No GPU library is installed.

```bash
python -m bench validate-data data/products_vi.jsonl
python -m bench list-models
python -m bench run --dry-run --output-dir /tmp/vi-shop-dry
pytest -q
bash scripts/run_amd_cloud.sh --dry-run --output-dir /tmp/vi-shop-dry-sh
```

The dry run writes two products, one default model key, and all three tasks through the mock backend. The files are labeled `metrics_are_real=false`. They are a pipeline check.

### Optional CPU server

This script does not download weights. Start a server yourself if you want real tokens on CPU, then point the client at it:

```bash
# example only — needs a local vLLM install and a downloaded tiny model
vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000
bash scripts/run_amd_cloud.sh --cpu --base-url http://127.0.0.1:8000/v1
```

The request's `model` field is the Hugging Face id. It must match the server. CPU output is a real server measurement and is still not an MI300X result (`gpu_run_confirmed` stays false).

### AMD Developer Cloud (MI300X)

On the GPU VM, from this repo:

```bash
# only for gated models, after you accept the license on Hugging Face
export HF_TOKEN=hf_...

# optional: confirm the image tag/digest the day you run
# export VLLM_IMAGE=vllm/vllm-openai-rocm:v0.35.0
# or the AMD-documented tag if that is what the VM expects:
# export VLLM_IMAGE=rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0

# short smoke before the full download of 7B weights
bash scripts/run_amd_cloud.sh --gpu --models qwen2.5-0.5b-instruct --limit 2 --batch-sizes 1

# default comparison: Qwen2.5 7B Instruct, Qwen3 8B, SeaLLMs-v3 7B Chat
# batch sizes 1, 4, and 8; all 30 products; all 3 tasks
bash scripts/run_amd_cloud.sh --gpu
```

The script checks `/dev/kfd` and `/dev/dri`, pulls the image, saves `rocminfo` when the command exists, and serves each model in `vllm/vllm-openai-rocm:v0.35.0` (override with `VLLM_IMAGE`). Server flags are `--dtype bfloat16`, `--max-model-len 4096`, `--gpu-memory-utilization 0.90`, tensor parallel size 1. Qwen3 also gets `--default-chat-template-kwargs {"enable_thinking": false}`. `--trust-remote-code` is not turned on.

Gated models, after the HF gate is accepted:

```bash
bash scripts/run_amd_cloud.sh --gpu \
  --models llama-3.1-8b-instruct,gemma-2-9b-it,vistral-7b-chat
```

Keep Vistral out of the comparison table until a smoke load shows the chat template is behaving. A 7B–9B model in bf16 is on the order of 15 GB of weights; the default trio needs that disk space three times, plus cache.

## Planned experiment

Protocol frozen so the first MI300X run is comparable:

- One GPU, bf16, max model length 4096, client batch sizes 1, 4, and 8.
- Temperature 0.2, top_p 0.9, seed 1. The seed is sent; GPU kernels can still be nondeterministic. If the spread is large, a later run can repeat at temperature 0. That run has not happened.
- Shared sampling for every model, including Qwen3 with thinking disabled, so the timing comparison is the same brief rather than each vendor's demo settings.
- All 30 synthetic products and all 3 tasks.
- First set: the three ungated default models. Llama 3.1 8B Instruct and Gemma 2 9B IT are the follow-up if the account has accepted their gates inside the same credit window.
- Record the image digest, vLLM version, and `rocminfo` next to the CSV. Fill the table below by copying publishable rows, not by typing from memory.

## Results

Pending — will be filled after runs on AMD Developer Cloud.

No GPU run has been executed in this repository. Do not read dry-run files as measurements.

| Model | GPU | Batch | Task | tokens/s | latency p50 (ms) | latency p95 (ms) | quality pass rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | pending | pending | pending | pending |

When a run exists, copy a row from `metrics.csv` only if `publishable` is `true`, and only after `host_rocminfo.txt` shows the GPU you intend to report. Keep `samples.jsonl` for review. Suggested human notes, unscored here: whether the copy is usable for a small shop, whether it sticks to the given attributes, and whether the Vietnamese reads naturally.

## Roadmap

1. This harness (prompts, synthetic set, checks, mock CI path, ROCm launch script).
2. First measurement on one MI300X VM from AMD Developer Cloud, using the protocol above. Update this README from the exported files of that run only.
3. Human read of the samples, with the notes above written down next to the automatic rates.
4. Optional second pass at temperature 0 if the first run's copy varies too much to compare.
5. Decide whether Vistral's chat template is trustworthy enough to add to the table.

## Development

```bash
pip install -e ".[dev]"
pytest -q
```

GitHub Actions runs pytest, `validate-data`, and `scripts/run_amd_cloud.sh --dry-run` on CPU. The workflow does not download model weights.

## License

MIT. See [LICENSE](LICENSE).

Model weights are not included. Their licenses are the ones named in the model table and on each Hugging Face card.
