# booru-consensus

![booru-consensus: Calibrated multi-model ONNX anime tagging engine](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/jacket.wide.jpg)

Calibrated multi-model ONNX anime tagging engine with pre-sigmoid logit fusion, cross-model consensus refinement, and Danbooru 2026 ontology decoding.

Instead of relying on a single tagger's raw sigmoid outputs, `booru-consensus` extracts pre-sigmoid logits from 4 to 13 heterogeneous anime vision models, aligns their vocabularies into a unified Danbooru tag space (up to 114,447 tags), fuses per-tag confidence with a lightweight learned consensus head, and enforces Danbooru implication and mutual-exclusion rules during decoding.

## Benchmark Results

Evaluated once on a locked test set of **3,225 SFW anime illustrations** spanning **1,094 unseen artist clusters** (zero artist overlap between calibration and test sets; paired bootstrap `B = 1000`).

![Benchmark Results: WD14 SwinV2 v3, v2_balanced6 and v2_full13](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/benchmark-proof.wide.png)

| Configuration | Models | Bundle Size | Union Vocab | Union F1 | Core F1 (8,106) | Union mAP | Core mAP | Union Char F1 | Core Char F1 | Rating Macro F1 | Rating Brier ↓ | Rating ECE ↓ | SCR % ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| WD14 SwinV2 v3 (baseline) | 1 | n/a | 114,447 | 0.6413 | 0.6549 | 0.3201 | 0.4588 | 0.5145 | 0.8767 | 0.8090 | 0.2632 | 0.0326 | 34.88% |
| **`v2_balanced6`** (recommended) | 6 | 31 MB | 104,735 | **0.7365** (`+9.48 pp`†) | **0.7424** (`+8.75 pp`) | **0.6929** | **0.6729** | **0.9592** | **0.9621** | **0.9344** | **0.0810** | **0.0060** | **4.68%** |
| **`v2_full13`** (max accuracy) | 13 | 36 MB | 114,447 | **0.7368** (`+9.55 pp`) | **0.7431** (`+8.82 pp`) | **0.6958** | **0.6816** | **0.9603** | **0.9635** | **0.9377** | **0.0815** | **0.0121** | **4.59%** |

Notes on metrics:
- **Core** evaluates on the shared 8,106-tag Danbooru core vocabulary common across models; **Union** evaluates on each bundle's full aligned tag space. †On the matched 104,735-tag union space of `v2_balanced6`, WD14 SwinV2 v3 scores `0.6417` Union F1 (`+9.48 pp` delta; `+9.52 pp` vs the 114,447-tag baseline row), `0.3265` Union mAP, and `0.5162` Union Char F1.
- **SCR %** (Self-Contradiction Rate) measures ontology violations such as predicting mutually exclusive hair/eye counts or missing implied parent tags.

### Operating Profiles (`dev`: 1,200 images, 494 unseen artists)

Every bundle ships with three pre-calibrated decision profiles tuned for distinct downstream workflows:

![Calibration Bundles and Operating Profiles](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/bundles-profiles.wide.png)

| Bundle | Profile | Union F1 | Precision | Recall | Character F1 | Typical Use |
|---|---|---:|---:|---:|---:|---|
| `v2_balanced6` | `balanced_f1` | 0.7292 | 72.24% | 73.61% | 0.9465 | General-purpose dataset tagging |
| `v2_balanced6` | `high_precision_lora` | 0.7041 | **80.81%** | 62.38% | 0.9333 | LoRA training captions (low false-positive noise) |
| `v2_balanced6` | `high_recall_search` | 0.7025 | 61.28% | **82.31%** | 0.9472 | Booru indexing and retrieval |
| `v2_full13` | `balanced_f1` | 0.7296 | 72.59% | 73.33% | 0.9465 | Maximum-coverage dataset tagging |
| `v2_full13` | `high_precision_lora` | 0.7017 | **80.94%** | 61.93% | 0.9337 | High-precision LoRA captioning |
| `v2_full13` | `high_recall_search` | 0.7049 | 61.62% | **82.34%** | 0.9445 | Exhaustive tag search indexing |
| `v2_fast4` | `balanced_f1` | 0.6938 | 68.53% | 70.26% | 0.9398 | Fast 4-model option (no 1008px backbone) |
| `v2_fast4` | `high_precision_lora` | 0.6496 | **80.37%** | 54.51% | 0.9317 | Fast CPU / low-VRAM LoRA filtering |

## How It Works

1. **Lossless Pre-Sigmoid ONNX Surgery**: Sigmoid-output models (such as WD14 and PixAI v1.0) saturate near `0` and `1`, discarding confidence separation. At load time, `booru-consensus` inspects the ONNX graph and exposes the pre-sigmoid logit tensor without modifying the cached upstream file.
2. **Calibrated Multi-Model Fusion + Consensus Network**: Per-model logit calibrations are combined with `CrossModelConsensusNet`, a compact residual network over aligned model logits, cross-model agreement statistics, and tag metadata.
3. **Self-Contained Ontology Bundles**: Each calibration bundle packages its fitted calibration weights, consensus network, threshold profiles, and Danbooru 2026 implication/exclusion graph (`ontology.npz`) under a SHA-256 manifest verified at load time.
4. **Partial-Observation Bayesian Rating Calibration**: Public bundles are calibrated strictly on SFW (`general` + `sensitive`) images. The rating stacker models observed classes conditionally and backs off cleanly on unobserved classes (`questionable`, `explicit`) instead of collapsing them into `sensitive`, preserving full 4-class rating accuracy.
5. **Deterministic Hardware Defaults**: Supports ONNX Runtime `cuda`, `cpu`, and opt-in `coreml`. On macOS, `provider="auto"` defaults to CPU for numerical parity and memory stability; `pixai_v10_fp16` automatically caps CPU microbatch size to 1.

## Calibration Bundles

Pre-fitted pure-SFW bundles (calibration weights and ontology graphs only; no upstream model weights or images) are hosted on Hugging Face at `kefallrain/booru-consensus-bundles`:

| Bundle | Models | Size | Vocab | Included Models |
|---|---:|---:|---:|---|
| **`v2_balanced6`** | 6 | 31 MB | 104,735 | `wd14_swinv2_v3`, `pixai_v10_fp16`, `animetimm_eva02_large`, `haruka_tagger`, `dtq_l16`, `wd_eva02_2026_canary` |
| **`v2_full13`** | 13 | 36 MB | 114,447 | All 6 above + `animetimm_caformer_b36`, `kagami_24k`, `wd14_eva02_large`, `wd14_vit_large_v3`, `wd14_convnext_v3`, `cl_tagger_1_02`, `pixai_v09` |
| **`v2_fast4`** | 4 | 30 MB | 101,725 | `wd14_swinv2_v3`, `haruka_tagger`, `animetimm_caformer_b36`, `kagami_24k` |

## Installation

Requires Python 3.11+.

```bash
pip install -e ".[runtime]"
```

For CUDA inference, replace `onnxruntime` with `onnxruntime-gpu` matching your CUDA runtime:

```bash
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
```

## Quick Start

### 1. Download a Calibration Bundle

```bash
hf download kefallrain/booru-consensus-bundles \
  --include "v2_balanced6/*" \
  --local-dir ./bundles
```

### 2. Cache Upstream ONNX Models

`booru-consensus` reads standard Hugging Face Hub cache directories (`~/.cache/huggingface/hub`, or pass `--cache-root PATH`). Download the upstream models listed in your chosen bundle from Hugging Face, then verify local availability:

```bash
python -m anime_tagger models
```

### 3. CLI Tagging

```bash
# General tagging (balanced F1)
python -m anime_tagger tag \
  --bundle ./bundles/v2_balanced6 \
  --decision-profile balanced_f1 \
  --provider auto \
  --compact \
  image.png

# High-precision LoRA dataset captioning
python -m anime_tagger tag \
  --bundle ./bundles/v2_balanced6 \
  --decision-profile high_precision_lora \
  --batch-size 4 \
  --compact \
  dataset/*.png > tags.jsonl
```

### 4. Python API

```python
from anime_tagger import AnimeTagger

tagger = AnimeTagger(
    bundle="./bundles/v2_balanced6",
    decision_profile="high_precision_lora",
    provider="auto",
)

result = tagger.tag("image.png")
print("Rating:", result.rating)
print("Characters:", list(result.character.keys()))
print("General:", list(result.general.keys())[:15])
```

For batch inference, pass a list of image paths or PIL Images to `tagger.tag_batch(images)`.

### 5. Drawing Style (optional)

`--auxiliary style` reports which artist's style each image resembles. It runs alone or next to any bundle, and leaves tags and captions unchanged.

```bash
hf download Mooshie/kaloscope-web kaloscope3_v1_artist_web.onnx labels_v3.json LICENSE.md

# Style only
python -m anime_tagger tag --models "" --auxiliary style --compact image.png

# Tags and style together
python -m anime_tagger tag --bundle ./bundles/v2_balanced6 --auxiliary style --compact image.png
```

| Field | Meaning |
|---|---|
| `artist` | The matching artist out of 44,129, or `null` when none is a credible match |
| `confidence` | Estimated chance that the first name in `closest` is right |
| `closest` | The five nearest artists, always listed |
| `embedding` | 256 numbers for comparing the style of two images, including artists outside the list |

```python
import numpy as np
from anime_tagger import AnimeTagger

tagger = AnimeTagger(models=(), auxiliary=("style",))
a, b = (r.auxiliary.style for r in tagger.tag_batch(["first.png", "second.png"]))
print(a.artist, b.artist)
print("Likely the same artist:", np.dot(a.embedding, b.embedding) >= 0.5)
```

Measured on 2,140 SFW illustrations, 596 of them by artists outside the list:

| Question | Result |
|---|---:|
| When an artist is named, how often is the name right? | 95% |
| How often is a listed artist named correctly? | 74% |
| How often does an unlisted artist get someone else's name? | 7% |
| Same artist, different characters: how many pairs reach 0.5? | 67% |
| Different artists, same character: how many pairs reach 0.5? | 0.8% |

A pair below 0.5 is undecided rather than proven different. Some of the listed artists' images may have been in the upstream model's training data. Use original files, because JPEG recompression shifts the embedding.

## Upstream Models and Licenses

This repository distributes code and calibration parameters only. Upstream ONNX model weights are fetched directly from their original Hugging Face repositories and remain governed by their respective licenses:

| Model ID | Hugging Face Repository | Upstream License | Bundles |
|---|---|---|---|
| `wd14_swinv2_v3` | `SmilingWolf/wd-swinv2-tagger-v3` | Apache-2.0 | `fast4`, `balanced6`, `full13` |
| `wd14_eva02_large` | `SmilingWolf/wd-eva02-large-tagger-v3` | Apache-2.0 | `full13` |
| `wd14_vit_large_v3` | `SmilingWolf/wd-vit-large-tagger-v3` | Apache-2.0 | `full13` |
| `wd14_convnext_v3` | `SmilingWolf/wd-convnext-tagger-v3` | Apache-2.0 | `full13` |
| `wd_eva02_2026_canary` | `Misaka41Z/wd-eva02-tagger-2026-canary-onnx` (upstream: `ashen-sensored/wd-eva02-tagger-2026-canary`) | Apache-2.0 (upstream) | `balanced6`, `full13` |
| `haruka_tagger` | `KaraKaraWitch/haruka-tagger` | Apache-2.0 | `fast4`, `balanced6`, `full13` |
| `pixai_v10_fp16` | `Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8` | Apache-2.0 | `balanced6`, `full13` |
| `pixai_v09` | `deepghs/pixai-tagger-v0.9-onnx` | Apache-2.0 | `full13` |
| `kagami_24k` | `Redstonexs/kagami-24k` | Apache-2.0 | `fast4`, `full13` |
| `cl_tagger_1_02` | `cella110n/cl_tagger` | Apache-2.0 | `full13` |
| `animetimm_caformer_b36` | `animetimm/caformer_b36.dbv4-full` | GPL-3.0 | `fast4`, `full13` |
| `animetimm_eva02_large` | `animetimm/eva02_large_patch14_448.dbv4-full` | GPL-3.0 | `balanced6`, `full13` |
| `dtq_l16` | `realphongha/danbooru-tag-query` | Meta DINOv3 License | `balanced6`, `full13` |
| `camie_v2` (optional) | `Camais03/camie-tagger-v2` | GPL-3.0 | custom |
| `cl_tagger_v2` (optional) | `cella110n/cl_tagger_v2` | CL Tagger v2 License v1.0 | custom |
| `yolo26m_body` (optional ROI) | `krau/anime-body-part-yolo26m` | AGPL-3.0 | optional detector |
| `style` (optional) | `Mooshie/kaloscope-web` (upstream: `heathcliff01/Kaloscope3.0-preview`) | Meta DINOv3 License | optional style reader |

Users deploying bundles commercially should verify the license terms of each upstream backbone they choose to enable (for example, `animetimm/*` carries GPL-3.0 and `danbooru-tag-query` carries the Meta DINOv3 License).

## Scope and Limitations

`booru-consensus` is built for high-accuracy offline and batch tagging (dataset curation, LoRA caption cleaning, and tag search indexing), not as a single-model real-time drop-in. Running `v2_balanced6` or `v2_full13` requires downloading 6 to 13 upstream ONNX checkpoints and benefits strongly from a CUDA GPU; on CPU-only machines, `pixai_v10_fp16` (1008px input) runs at roughly 25 seconds per image, so `v2_fast4` is recommended when no GPU is available.

The style reader reports resemblance. It is not evidence of who drew an image.

## License

Code in this repository is licensed under the [Apache License 2.0](LICENSE).
