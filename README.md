# booru-consensus

![booru-consensus: Calibrated multi-model ONNX anime tagging engine](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/jacket.wide.jpg)

Tags anime images with 4 to 13 public ONNX taggers at once and merges the results into one list of Danbooru tags, characters and a rating.

The taggers use different tag lists. This tool lines them up (up to 114,447 tags), combines the scores, and removes contradictions using Danbooru's own tag rules.

## Benchmark Results

Tested on **3,225 SFW anime illustrations** by **1,094 artists** not used for calibration.

![Benchmark Results: WD14 SwinV2 v3, v2_balanced6 and v2_full13](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/benchmark-proof.wide.png)

| Configuration | Models | Core F1 | Core Char F1 | Rating Macro F1 | Contradictions ↓ |
|---|---:|---:|---:|---:|---:|
| WD14 SwinV2 v3 (baseline) | 1 | 0.6549 | 0.8767 | 0.8090 | 34.88% |
| **`v2_balanced6`** (recommended) | 6 | **0.7424** | **0.9621** | **0.9344** | **4.68%** |
| **`v2_full13`** (max accuracy) | 13 | **0.7431** | **0.9635** | **0.9377** | **4.59%** |

- **Core F1** covers the 8,106 tags that all the models share. **Core Char F1** covers the character tags among them.
- **Contradictions** is the share of images whose tags break Danbooru's tag rules, for example two tags that exclude each other or a missing parent tag.

### Decision Profiles (measured on a separate set of 1,200 images)

Each bundle has decision profiles for different uses:

![Calibration bundles and decision profiles](https://huggingface.co/kefallrain/booru-consensus-bundles/resolve/main/card/bundles-profiles.wide.png)

| Bundle | Profile | F1 (all tags) | Precision | Recall | Character F1 | Typical Use |
|---|---|---:|---:|---:|---:|---|
| `v2_balanced6` | `balanced_f1` | 0.7292 | 72.24% | 73.61% | 0.9465 | General-purpose dataset tagging |
| `v2_balanced6` | `high_precision_lora` | 0.7041 | **80.81%** | 62.38% | 0.9333 | LoRA training captions (low false-positive noise) |
| `v2_balanced6` | `high_recall_search` | 0.7025 | 61.28% | **82.31%** | 0.9472 | Booru indexing and retrieval |
| `v2_full13` | `balanced_f1` | 0.7296 | 72.59% | 73.33% | 0.9465 | Maximum-coverage dataset tagging |
| `v2_full13` | `high_precision_lora` | 0.7017 | **80.94%** | 61.93% | 0.9337 | High-precision LoRA captioning |
| `v2_full13` | `high_recall_search` | 0.7049 | 61.62% | **82.34%** | 0.9445 | Exhaustive tag search indexing |
| `v2_fast4` | `balanced_f1` | 0.6938 | 68.53% | 70.26% | 0.9398 | Fast 4-model option (no 1008px backbone) |
| `v2_fast4` | `high_precision_lora` | 0.6496 | **80.37%** | 54.51% | 0.9317 | Fast CPU / low-VRAM LoRA filtering |

F1 here covers every tag in the bundle, so it is not comparable with Core F1 above.

## How It Works

1. **Raw scores.** Some taggers only output probabilities, which bunch up near 0 and 1, so the tool reads the scores one step earlier. Your downloaded models are not modified.
2. **Merging.** Each tagger's scores are calibrated, then a small network combines them, using how much the taggers agree on each tag.
3. **Bundles.** A bundle holds the calibration weights, the network, the decision profiles and the Danbooru tag rules. Checksums are verified when it loads.
4. **Ratings.** Ratings are calibrated on `general` and `sensitive` images. `questionable` and `explicit` use the upstream models' scores without calibration.
5. **Hardware.** ONNX Runtime `cuda`, `cpu` and `coreml` are supported. On macOS, `--provider auto` uses the CPU; pass `--provider coreml` to use Core ML.

## Calibration Bundles

Bundles (calibration weights and tag rules, no model weights) are on Hugging Face at [`kefallrain/booru-consensus-bundles`](https://huggingface.co/kefallrain/booru-consensus-bundles):

| Bundle | Models | Size | Vocab | Included Models |
|---|---:|---:|---:|---|
| **`v2_balanced6`** | 6 | 31 MB | 104,735 | `wd14_swinv2_v3`, `pixai_v10_fp16`, `animetimm_eva02_large`, `haruka_tagger`, `dtq_l16`, `wd_eva02_2026_canary` |
| **`v2_full13`** | 13 | 36 MB | 114,447 | All 6 above + `animetimm_caformer_b36`, `kagami_24k`, `wd14_eva02_large`, `wd14_vit_large_v3`, `wd14_convnext_v3`, `cl_tagger_1_02`, `pixai_v09` |
| **`v2_fast4`** | 4 | 30 MB | 101,725 | `wd14_swinv2_v3`, `haruka_tagger`, `animetimm_caformer_b36`, `kagami_24k` |

## Installation

Requires Python 3.11+. From a clone of this repository:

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

A bundle needs every model it lists. Download them into the standard Hugging Face cache (`~/.cache/huggingface/hub`; for another location, pass `--cache-root PATH`). `animetimm/eva02_large_patch14_448.dbv4-full` asks you to accept its conditions first: open its [Hugging Face page](https://huggingface.co/animetimm/eva02_large_patch14_448.dbv4-full), accept them, and run `hf auth login`. For `v2_balanced6`:

```bash
hf download SmilingWolf/wd-swinv2-tagger-v3 model.onnx selected_tags.csv
hf download Misaka41Z/wd-eva02-tagger-2026-canary-onnx model.onnx selected_tags.csv
hf download KaraKaraWitch/haruka-tagger haruka-tagger.onnx haruka-tagger_metadata.json
hf download Mexes/pixai-tagger-v1.0-onnx-fp32-fp16-int8 model_fp16.onnx selected_tags.csv
hf download animetimm/eva02_large_patch14_448.dbv4-full model.onnx selected_tags.csv preprocess.json config.json
hf download realphongha/danbooru-tag-query --include "models/DanbooruTagQuery_l16_448x448/*"
```

For the other bundles, the repositories are in the [table below](#upstream-models-and-licenses) and the file names are in [`runtime.py`](src/anime_tagger/runtime.py). Then check that each model shows `"cached": true`:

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
