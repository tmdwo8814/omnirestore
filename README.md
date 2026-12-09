# [CVPRW 2026] OmniRestore: A Parameter-Efficient Framework for Universal Adverse-Weather Image Restoration

[Paper](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/papers/Njoku_OmniRestore_A_Parameter-Efficient_Framework_for_Universal_Adverse-Weather_Image_Restoration_CVPRW_2026_paper.pdf) | [Supplementary](https://openaccess.thecvf.com/content/CVPR2026W/NTIRE/supplemental/Njoku_OmniRestore_A_Parameter-Efficient_CVPRW_2026_supplemental.pdf) | [Project Page](https://judith989.github.io/CVPRW2026_OmniRestore/) | [Poster](https://judith989.github.io/CVPRW2026_OmniRestore/assets/poster.png) | [LinkedIn](https://www.linkedin.com/in/judith989/)

## OmniRestore: A Parameter-Efficient Framework for Universal Adverse-Weather Image Restoration

**Judith N. Njoku, Diksha Shukla**
Department of Electrical Engineering & Computer Science, University of Wyoming, USA

Accepted to **CVPR 2026 Workshops, NTIRE**.

---


<p align="center">
  <img src="assets/teaser.png" width="95%">
</p>

**Figure 1.** OmniRestore addresses adverse-weather image restoration under rain, snow, fog, low-light, and composite degradations. Compared with single-task restoration models and existing unified restoration frameworks, OmniRestore achieves superior restoration quality while requiring only 2.6M parameters.

---


## Abstract

Reliable perception under adverse weather remains a significant challenge for vision systems. While state-of-the-art multi-weather image restoration models achieve strong performance, they often rely on large architectures with high parameter counts, limiting their utility for real-time and edge deployment. To address this efficiency gap, we propose **OmniRestore**, a lightweight multimodal framework specifically designed for adverse-weather image restoration across rain, fog, snow, low-light conditions, and challenging composite degradations.

OmniRestore consists of two key components: **(i)** a multimodal weather-scene embedder that aligns CLIP-derived text prototypes with image features via a ResNet encoder, refined offline by a Kolmogorov-Arnold Network (KAN) adapter to produce compact, weather-discriminative condition embeddings, and **(ii)** a parameter-efficient restoration backbone that injects these embeddings through hybrid attention blocks integrating embedding-conditioned cross-attention, shifted-window self-attention, and channel recalibration.

Evaluated on **CDD-11**, **Snow100K**, **LOL**, and **WeatherBench**, OmniRestore achieves state-of-the-art restoration fidelity and perceptual quality, outperforming the leading unified restoration framework **OneRestore** by **+1.14 dB PSNR** and **41% in LPIPS** on CDD-11. Notably, OmniRestore requires only **2.6M inference-time parameters**, representing a **56.5% reduction** compared to OneRestore (5.98M), while simultaneously improving restoration quality.

These results demonstrate that accurate universal adverse-weather restoration can be achieved without sacrificing efficiency, making OmniRestore a practical solution for resource-constrained and edge-deployment environments.

---


## News

* **2026.05.29**: Code and pre-trained weights released.
* **2026.05.27**: Project page released.
* **2026.05.15**: OmniRestore published in the CVPR 2026 Workshop Proceedings.
* **2026.04.12**: OmniRestore accepted to CVPR 2026 Workshops.


---

## Highlights

* Universal restoration for rain, fog, snow, low-light, and composite weather degradations.
* Only **2.60M inference-time parameters**.
* **+1.14 dB PSNR** improvement over OneRestore on CDD-11.
* **6.3 ms** per-image inference latency on 256 × 256 inputs.
* CLIP-guided weather semantic conditioning with KAN refinement.
* No text encoder or VLM executed per image during inference.

---

## Network Architecture

<p align="center">
  <img src="assets/framework.png" width="95%">
</p>

OmniRestore consists of:

1. **Multimodal Weather-Scene Embedder**
   Aligns degraded image features with CLIP-derived weather text prototypes using a ResNet image stream and KAN adapter.

2. **Lightweight Restoration Backbone**
   Uses embedding-conditioned cross-attention, shifted-window self-attention, compact FFN pruning, and channel recalibration.

3. **Adaptive Refinement Stage**
   Applies style modulation using condition-dependent gain and bias parameters to improve perceptual restoration quality.

---

## Qualitative Results

<p align="center">
  <img src="assets/qualitative.png" width="100%">
</p>

Qualitative comparison across CDD-11, Snow100K, WeatherBench, and LOL. From left to right: Input, SRResNet, SwinIR, Restormer, PromptIR, OneRestore, M2Restore, AdaIR, OmniRestore, and Ground Truth.

---

## Quick Start

### Installation

```bash
git clone https://github.com/Judith989/omnirestore.git
cd omnirestore

conda create -n omnirestore python=3.10
conda activate omnirestore

pip install torch torchvision torchaudio
pip install timm einops pykan open_clip_torch lpips
pip install pillow numpy matplotlib opencv-python scikit-image pandas scikit-learn tqdm
```

---

## Pre-trained Models

Please place the pre-trained weights in the corresponding folders.

| Model             | Path                                                                                        | Description                              |
| ----------------- | ------------------------------------------------------------------------------------------- | ---------------------------------------- |
| Restoration model | `ckpts/best.ckpt`                                                                           | OmniRestore restoration backbone         |
| Embedder model    | `logs/embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt` | ResNet18 CLIP-KAN weather-scene embedder |

---

## Directory Structure

```text
OmniRestore/
├── ckpts/
│   └── best.ckpt
├── data/
│   └── cdd11/
│       └── splits/
├── logs/
│   └── embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt
├── model/
│   ├── embedder.py
│   ├── wadt_net_shift.py
│   └── wadt_net_no_shift.py
├── utils/
│   ├── dataset_loader.py
│   ├── losses.py
│   └── utils.py
├── eval_embedder.py
├── test_only_images.py
└── test_with_text.py
```

---

## Dataset Preparation

Please prepare the CDD-11 dataset as follows:

```text
data/
└── cdd11/
    ├── train/
    ├── val/
    ├── test/
    └── splits/
```

Additional datasets used for evaluation include:

* Snow100K
* LOL
* WeatherBench

---

## Inference

### 1. Multimodal Restoration, Image + Text

```bash
python test_with_text.py \
    --embedder-model-path logs/embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt \
    --best-ckpt ckpts/best.ckpt \
    --cdd-root path/to/your/cdd11 \
    --output ./results_full_test_with_text \
    --bs 4 \
    --num-works 4 \
    --image-size-h 224 \
    --image-size-w 224
```

### 2. Blind Restoration, Image Only

```bash
python test_only_images.py \
    --embedder-model-path logs/embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt \
    --best-ckpt ckpts/best.ckpt \
    --cdd-root path/to/your/cdd11 \
    --output ./results_full_test_only_images \
    --bs 4 \
    --num-works 4 \
    --image-size-h 224 \
    --image-size-w 224
```

---

## Embedder Evaluation

To evaluate semantic clustering and weather classification accuracy:

```bash
python eval_embedder.py \
    --cdd_test_root path/to/your/cdd11 \
    --checkpoint logs/embedder_resnet18_bs64_optadamw_lr1.00e-05_cw1.0_conw0.1_temp0.07_20260101-190539.pt \
    --emb_out_dir embedder_eval_out \
    --backbone resnet18 \
    --stage 1
```

Depending on your local configuration, run `--stage 1` to extract embeddings and `--stage 2` to compute metrics and generate t-SNE/confusion matrix plots.

---

## Performance

### CDD-11

| Method          | Venue      |    PSNR ↑ |     SSIM ↑ |    Params |
| --------------- | ---------- | --------: | ---------: | --------: |
| OneRestore      | ECCV 2024  |     28.72 |     0.8821 |     5.98M |
| M2Restore       | TIP 2025   |     27.38 |     0.8614 |     47.5M |
| AdaIR           | ICLR 2025  |     28.54 |     0.8779 |    28.77M |
| **OmniRestore** | CVPRW 2026 | **29.86** | **0.9244** | **2.60M** |

### Inference Latency

| Method          |    Params |    Latency |
| --------------- | --------: | ---------: |
| M2Restore       |     47.5M |    95.4 ms |
| AdaIR           |    28.77M |    42.1 ms |
| OneRestore      |     5.98M |    14.2 ms |
| **OmniRestore** | **2.60M** | **6.3 ms** |

---

## Citation

If you find this work useful, please cite:

```bibtex
@InProceedings{Njoku_2026_CVPR,
    author    = {Njoku, Judith and Shukla, Diksha},
    title     = {OmniRestore: A Parameter-Efficient Framework for Universal Adverse-Weather Image Restoration},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops},
    month     = {June},
    year      = {2026},
    pages     = {2236--2246}
}
```

---

## Contact

For questions, please contact:

**Judith N. Njoku**
Website: https://www.judithnnjoku.me
LinkedIn: https://www.linkedin.com/in/judith989/

## RSH: scratch joint training, RGB-only and RGB+text validation

`train_rsh_joint.py` is a separate training entry point for the local RSH
experiment. It does not use the legacy `main_train.py`, CDD loader, CLIP loader,
or the missing `utils/ckpt_utils.py` / `model/wadt_net.py` modules.

The ResNet18 image encoder and WADNet start with random weights. Only the
`haze`, `rain`, and `snow` rows of the existing checkpoint's `text_embeddings`
are reused, normalized, and stored as a frozen buffer. No CLIP/ImageNet weights
are downloaded. This is scratch training of the RGB model with pretrained
text-derived supervision, not an experiment without any pretrained information.

Training uses the existing **15,000 train pairs**. Validation must contain
**1,250 pairs per weather, 3,750 pairs in total**; the loader fails if the count
differs. All pairs are evaluated in each mode, without a 500-image subset:

```text
/dataset/yk/semiwir_rsh/
  labeled/{Outdoor-Rain,RESIDE-OTS,Snow100K-L}/{input,gt}/
  val/{Outdoor-Rain,RESIDE_OTS,Snow100K-L}/{input,gt}/
```

Pairs match relative filenames without extensions, then unique stems. Haze
inputs can additionally use RESIDE names such as `scene_0.8_0.2.png` paired
with `scene.png`. Missing/ambiguous targets and mismatched dimensions are errors;
the loader never substitutes a degraded image for its GT.

Run from this repository on the training server:

The RSH trainer supports both `torch.amp.GradScaler` and the older
`torch.cuda.amp.GradScaler` API (PyTorch >=1.13 with a matching torchvision).
An existing Python 3.8 / CUDA environment does not need a PyTorch upgrade just
to resolve the missing `torch.amp.GradScaler` attribute. Keep the existing
compatible CUDA-enabled torch/torchvision installation when dependencies are
already satisfied.

```bash
python3 -m pip install -r requirements-rsh.txt
python3 train_rsh_joint.py --check-data-only --check-overlap-hashes
python3 -m unittest discover -s tests -v
NPROC=2 bash scripts/train_rsh_joint.sh
```

The default development schedule uses **2 GPUs**, batch size **4 per GPU**
(global batch size 8), **100 total epochs**, and validation every **5 epochs**.
`--max-epochs` includes preparation: the default is 2 encoder preparation epochs
plus 98 joint epochs. Preparation epochs do not validate the random restorer.
Validation runs at total epochs 5, 10, ..., 100 in both modes on all 3,750 pairs
per mode. The final epoch is always evaluated even when it is not a multiple of
the interval. These are starting settings, not tuned hyperparameters; 100 epochs
is an initial experiment budget, not a claim that training has converged.
Restoration crops are 256 pixels and global conditioning is resized to 224.
Set `--warmup-epochs 0` for joint training from the first epoch.

```bash
# Recommended default: 2 GPUs, 100 total epochs, both modes every 5 epochs.
bash scripts/train_rsh_joint.sh

# Explicitly choose the epoch budget and validation interval.
NPROC=2 bash scripts/train_rsh_joint.sh --max-epochs 100 --val-interval 5

# Equivalent launcher environment settings; device selection remains caller-controlled.
MAX_EPOCHS=100 VAL_INTERVAL=5 WARMUP_EPOCHS=2 BATCH_SIZE=4 NPROC=2 \
  bash scripts/train_rsh_joint.sh
```

For compatibility, direct Python invocation still accepts `--joint-epochs N`
instead of `--max-epochs`; the former excludes preparation. Do not specify both.
The launcher uses `--max-epochs`. Resume requires the same total training budget
and preparation length; the validation interval may be changed on resume and
continues to use the absolute epoch number.
The frozen prototypes provide a 3-class CE loss and a weak cosine alignment loss;
the restoration loss (Charbonnier + edge + range penalty) updates **both** RGB
encoder and restorer during joint epochs. A single encoder/optimizer run covers
both phases. Clean validation GT images are used only for metrics.

The default `--conditioning dual` trains two restoration paths on each batch:

```text
RGB only:  z = RGBEncoder(x); condition = z
RGB+text:  condition = normalize(z + TextFusion([z, frozen_prototype[weather]]))
```

Both paths use the same RGB encoder and WADNet. TextFusion is a trainable
1024-to-512 residual linear layer initialized to zero; prototypes remain frozen.
The two reconstruction losses are averaged, and auxiliary CE/alignment losses
are added once. The RGB-only path never takes a weather label. The text path
uses the known weather label from the dataset folder, not the clean GT image or
a prediction. It measures performance with additional weather information and
is not the deployment condition when only RGB is available. It is not guaranteed
to outperform RGB only. Dual training roughly doubles restoration forward/backward
work relative to a single restoration path. `--conditioning rgb_only` preserves
the earlier auxiliary-text-only training ablation.

ImageNet normalization is applied only to the ResNet input. WADNet receives
RGB in `[0,1]` and uses its own internal normalization. This differs from the
supplied older RSH wrapper's extra ImageNet normalization of WADNet inputs;
match preprocessing when comparing training methods. Shifted windows are
explicitly off by default, matching the older wrapper's constructor call;
`--shifted-windows` enables them in both training and checkpoint-based evaluation.

`runs/rsh_joint/best.pt` is selected by mean validation PSNR across the three
weather classes, excluding preparation epochs. The complete RGB model and
frozen prototype table are saved together, so evaluation needs no CLIP model or
original embedder checkpoint. `metrics_v2.csv`, pair manifests, and
`best_validation.json` record the run. `last.pt` is saved **every epoch**, including
epochs without validation, and includes optimizer/scheduler state for explicit
epoch-level resume (not bitwise RNG replay). Its `validation` is null when that
epoch was not evaluated, so old metrics are not attributed to new weights.
`best.pt` updates only after scheduled validation. Per-evaluation reports are
saved under `validation/epoch_0005.json`, etc. Validation columns in
`metrics_v2.csv` are blank on unevaluated epochs.

```bash
# Same original options plus --resume are required for training resume.
NPROC=2 bash scripts/train_rsh_joint.sh --resume runs/rsh_joint/last.pt

# Final validation: BOTH modes on the SAME checkpoint and all 3,750 pairs each.
NPROC=2 bash scripts/eval_rsh_joint.sh

# Or select one mode explicitly.
NPROC=2 bash scripts/eval_rsh_joint.sh --eval-modes rgb_only
NPROC=2 bash scripts/eval_rsh_joint.sh --eval-modes rgb_text
```

`best.pt` is always selected by RGB-only PSNR, and both modes are reported from
that same checkpoint. Evaluation writes `validation_report.json` (including
text-minus-RGB deltas), `validation_rgb_only.json`, `validation_rgb_text.json`,
and `validation_per_image.csv` (7,500 rows for two modes on 3,750 images).
Distributed validation partitions all indices without duplicate padding and
asserts that each mode's reduced counts equal the loaded counts.

Legacy `rsh_joint_rgb_v1` checkpoints have no trained fusion layer. They can be
evaluated only with `--eval-modes rgb_only`; train the new dual model to compare
both modes. A fusion layer is never added to old weights only at evaluation.

Reports contain per-weather and macro/micro PSNR, SSIM, counts, and auxiliary
weather accuracy for each mode. PSNR uses RGB `[0,1]`, no border crop, a per-image mean, and a
120 dB ceiling for exact reconstruction. SSIM uses scikit-image defaults with
`data_range=1`. Use the same tile settings for checkpoint selection and reporting;
`--val-tile-size 0` evaluates whole images if GPU memory permits. Optional
`--prediction-dir runs/rsh_joint/predictions` saves validation outputs during
`--eval-only`, under separate mode/weather directories. Cross-domain real-image
sets and `val500` are not used in this run. For synthetic smoke-test datasets only,
`--expected-val-per-weather 0` disables the 1,250-pair assertion; all loaded pairs
are still evaluated. Production runs should retain the default count assertion.

## RSH v3: separated stages, ImageNet initialization and adapted CLIP prototypes

The new experiment uses `train_rsh_staged.py`, `model/rsh_staged.py`, and the
`*_rsh_staged.sh` launchers. The preceding joint trainer remains a separate v2
experiment; its checkpoints are not compatible with v3.

The default launcher restricts visible physical GPUs to **0,1,2** and starts
**3 workers**. Batch size is **8 per GPU**, doubled from the previous 4; the
global batch is **24**, compared with the former 8 on two GPUs. Data remains
15,000 training pairs and all 1,250 validation pairs per weather (3,750 total).

1. **Prepare once.** A frozen OpenAI CLIP ViT-B-32 text encoder encodes the
   fixed haze/rain/snow prompt bank. Normalized mean features are cached in
   `clip_text_features.pt`. These are direct CLIP features, not the old KAN-adapted
   prototypes. CLIP can download its standard weights if not cached.
2. **Stage 1 (default maximum 30 epochs).** Start the RGB ResNet18 backbone
   from ImageNet1K V1 weights and fine-tune it. Image projection heads start
   randomly. Learn one zero-initialized residual vector per class:
   `T = normalize(T_CLIP + text_delta)`. The base CLIP features are fixed.
   Every training RGB is weakly perturbed: Gaussian noise with sigma 0.01,
   brightness offset in [-0.03,0.03], and contrast factor in [0.95,1.05],
   clamped to [0,1]. Classification validation uses clean RGB.
3. **Stage 2 (maximum 200 epochs).** Load the best Stage 1 encoder and adapted
   prototypes, freeze their parameters **and BatchNorm statistics**, and train
   a fresh WADNet plus an ordinary `Linear(1024,512)`. There is no residual
   embedding addition or L2 normalization after this Linear. Stage 2 never
   calls the photometric perturbation function; normal paired crop/flip/rotation
   augmentation remains aligned between input and GT.

By default the two trained conditions are:

```text
RGB only: e_rgb = Linear([zeros_like(T), z])
RGB+text: e_txt = Linear([T[known_weather], z])
```

Both use the same learned Linear and WADNet, so RGB-only still has a trained
conditioning path. Set `RGB_ONLY_CONDITION=predicted` in the training launcher
to instead use `Linear([T[predicted_weather],z])` for RGB-only input, matching the
paper's automatic class/prototype retrieval concept. This policy applies in
training and evaluation, is stored in the checkpoint, and cannot be silently
changed on resume. Both policies require only RGB at deployment. With the
predicted policy, correctly classified images have the same condition in the
two modes, so their outputs can be identical.

Stage 1 minimizes `CE + 0.1*cosine_alignment + 0.01*text_anchor`, with temperature
0.07. The anchor keeps adapted prototypes near the fixed CLIP features.
Stage 2 minimizes `(L_rgb + L_txt)/2`, where each reconstruction loss is
`Charbonnier + 0.1*edge + 0.01*range_penalty`. Stage 2 adds no classification
loss and passes no reconstruction gradients into the frozen Stage 1 model.
Default learning rates are 1e-5 for the ImageNet backbone, 1e-4 for Stage 1
heads/text deltas, and 2e-4 for Stage 2 restorer/projection, with cosine decay.

Validation runs every **20 epochs** and at each stage's final epoch. Stage 1
selects by clean-weather accuracy, breaking ties by lower CE. Stage 2 evaluates
**both modes on all 3,750 pairs** and selects its best checkpoint by RGB-only
macro PSNR. Each stage saves `last.pt` every epoch and `best.pt` on improvement.
Epoch budgets are per stage: default **30 + 200**, not 200 combined. Override
`STAGE1_EPOCHS` and `MAX_EPOCHS` independently if a different split is desired.

```bash
# Use the existing compatible CUDA torch/torchvision installation.
# open_clip is needed only for the one-time preparation step.
python3 -m pip install -r requirements-rsh-staged.txt
python3 -m unittest discover -s tests -p 'test_rsh_staged.py' -v

# Prepare CLIP cache, train Stage 1, then train Stage 2.
NPROC=3 bash scripts/train_rsh_staged.sh

# Explicit defaults; extra command-line arguments apply to Stage 2 only.
NPROC=3 STAGE1_EPOCHS=30 MAX_EPOCHS=200 VAL_INTERVAL=20 BATCH_SIZE=8 \
  bash scripts/train_rsh_staged.sh

# Final evaluation of the same best checkpoint in both modes.
NPROC=3 bash scripts/eval_rsh_staged.sh
```

The default output root is `runs/rsh_staged_v3`, containing the CLIP feature
cache, `stage1/{best,last}.pt`, `stage2/{best,last}.pt`, and `report/`.
Reports retain per-weather PSNR/SSIM, full evaluated counts, per-image CSV,
and RGB+text minus RGB-only differences. Stage 2 checkpoints contain the entire
frozen encoder and adapted prototypes, so final evaluation needs neither the
CLIP cache nor a separate Stage 1 checkpoint.

For explicit resume, launch the desired stage separately with its own `last.pt`
and the same original training options; prepare/model downloads are skipped:

```bash
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_rsh_staged.py \
  --stage stage1 --output runs/rsh_staged_v3/stage1 --max-epochs 30 \
  --resume runs/rsh_staged_v3/stage1/last.pt

CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 train_rsh_staged.py \
  --stage stage2 --output runs/rsh_staged_v3/stage2 --max-epochs 200 \
  --resume runs/rsh_staged_v3/stage2/last.pt
```
