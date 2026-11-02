# Visual Grounding with DINOv2 and SigLIP

This project studies **visual grounding**: given an image and a natural-language expression, predict the image region containing the described object. It compares frozen DINOv2 and SigLIP2 features, individually and fused, on the RefCOCO+ and RefCOCOg datasets.

The central question is whether combining complementary visual features improves language-conditioned localization over either feature source alone. Experiments also compare trained heads with zero-shot localization baselines and measure the efficiency/accuracy trade-off of quantized backbones.

## Experiment flow

The reproducible pipeline is:

1. Download COCO 2014 training images and load RefCOCO annotations.
2. Extract DINOv2 and SigLIP2 image features and SigLIP2 text embeddings into local caches.
3. Optionally sweep learning rates, then train a small grounding head using cached train and validation features.
4. Evaluate the reference, zero-shot, and trained methods on the test split.
5. Optionally evaluate quantized backbones and benchmark model latency/weight memory.

The encoders are frozen. The trainable `GroundingHead` combines a projected text embedding with a spatial visual feature map and predicts a localization heatmap and a normalized box `[x0, y0, x1, y1]`. Training minimizes generalized-IoU box loss plus heatmap binary cross-entropy.

## Code map

- `cache_features.py` builds per-split feature caches.
- `train.py` trains one head (`dino`, `siglip`, or `combined`) and saves the best validation-IoU checkpoint.
- `lr_sweep.py` compares learning rates using the training code and selects a near-best candidate.
- `evaluate.py` computes test metrics, zero-shot comparisons, prediction transitions, visual examples, and optional quantization results.
- `compute.py` benchmarks all nine DINOv2/SigLIP precision combinations on synthetic inputs.
- `src/dataset.py`, `src/model.py`, `src/boxes.py`, and the other `src/` modules implement data loading, encoders, grounding, metrics, and visualization.

## Requirements and data

Use Python 3.10 or newer. A CUDA-capable NVIDIA GPU is strongly recommended for feature extraction, zero-shot evaluation, and quantization. Training can use `--device cpu`, but is substantially slower. The quantization stage and `compute.py` require CUDA and a compatible `bitsandbytes` installation.

The checked-in `requirements.txt` is empty, so install PyTorch and the Python packages explicitly. Install a PyTorch build that matches your OS and CUDA setup first, then install the remaining dependencies:

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# Install a suitable PyTorch build for your machine before this command.
python -m pip install numpy pillow matplotlib datasets transformers
```

For quantization, also install:

```bash
python -m pip install bitsandbytes
```

Package versions and pretrained-model revisions are not pinned, so hardware and dependency differences can affect exact metrics. The first run downloads the annotation datasets and pretrained encoder/processor files. The dataset identifiers are `jxu124/refcocoplus` and `jxu124/refcocog`. The encoders are `facebook/dinov2-base` and `google/siglip2-base-patch16-224`; zero-shot comparison also uses `google/siglip-base-patch16-224`. These identifiers are defined in `src/dataset.py` and `src/model.py`.

The annotation metadata does not include local COCO image files. Download and extract the COCO 2014 train archive into the repository root so images are under `train2014/`. For example:

```powershell
# Windows PowerShell
curl.exe -L https://images.cocodataset.org/zips/train2014.zip -o train2014.zip
Expand-Archive -Path train2014.zip -DestinationPath .
```

```bash
# macOS/Linux
curl -L https://images.cocodataset.org/zips/train2014.zip -o train2014.zip
unzip train2014.zip
```

Expected image paths look like `train2014/COCO_train2014_000000000009.jpg`. If the images are elsewhere, pass their containing directory using `--coco_dir` to `evaluate.py`. `cache_features.py` currently uses `train2014` as its image directory in code.

Feature caches can require substantial disk space and time to create. The cache and all model, dataset, and result artifacts are generated locally; none are required to be committed to reproduce the experiment.

## Reproduce the experiments

Run commands from the repository root. The full workflow below uses the scripts' default output directories.

### 1. Build train, validation, and test feature caches

Run this once for each dataset:

```bash
python cache_features.py --dataset "refcoco+" --splits train val test --cache_dir cache
python cache_features.py --dataset refcocog --splits train val test --cache_dir cache
```

Each split produces feature arrays and accompanying metadata/text/file lists in `cache/`. Features include DINOv2 image tokens, SigLIP2 image tokens, and SigLIP2 text embeddings. Training needs `train` and `val`; evaluation of trained heads needs `test`. Do not set `--max_images` when preparing a complete cache: test evaluation checks that the pixel dataset and cached test examples align.

### 2. (Optional) Sweep learning rates

The default sweep tests `1e-2`, `1e-3`, `1e-4`, and `1e-5` for eight epochs. It chooses the lowest learning rate within `0.01` validation mean IoU of the best complete run:

```bash
python lr_sweep.py --dataset "refcoco+" --mode combined --cache_dir cache
python lr_sweep.py --dataset refcocog --mode combined --cache_dir cache
```

Outputs are written to `results/lr_sweep/<dataset>_<mode>/`, including the curves, summary CSV, plot, and selected `best_lr.json`. To use the sweep's selected value for training, pass that value with `--lr`. Otherwise, the training default is `1e-4`.

### 3. Train the grounding heads

For the primary fused model:

```bash
python train.py --dataset "refcoco+" --mode combined --cache_dir cache --epochs 60 --lr 1e-4 --checkpoint_dir jxu124_checkpoints --run_name final
python train.py --dataset refcocog --mode combined --cache_dir cache --epochs 60 --lr 1e-4 --checkpoint_dir jxu124_checkpoints --run_name final
```

To reproduce the single-feature comparisons as well, run the same command for each dataset with `--mode dino` and `--mode siglip`. Supported modes are `dino`, `siglip`, and `combined`.

The default setup uses AdamW with batch size 128, weight decay `1e-3`, hidden dimension 256, dropout `0.1`, three connector layers, and up to 60 epochs. Training uses at most 80,512 train and 4,896 validation expressions (or all examples if a cache is smaller), keeps the checkpoint with the best validation mean IoU, and early-stops after eight stale epochs. The best head, training log, and learning curve are saved under `jxu124_checkpoints/`, for example `refcoco+_combined_final_head.pt`.

### 4. Evaluate on the test split

The default evaluator runs `understanding`, `trained`, and `quantization`. Run it once per dataset:

```bash
python evaluate.py --dataset "refcoco+" --cache_dir cache --checkpoint_dir jxu124_checkpoints --run_name final
python evaluate.py --dataset refcocog --cache_dir cache --checkpoint_dir jxu124_checkpoints --run_name final
```

The default output directories are `results/final/refcoco+/` and `results/final/refcocog/`. Evaluation reports mean IoU/GIoU, accuracy at IoU 0.5 and 0.75, pointing accuracy, center distance, object-size breakdown, prompt breakdown, transitions, and per-example prediction rows. It also writes selected before/after and best/worst visualizations.

The stages have different prerequisites:

- `understanding` compares a reference mean-box baseline with zero-shot SigLIP v1, SigLIP2, and fused heatmap methods. It needs the COCO images and downloads the required pretrained models.
- `trained` evaluates any available `dino`, `siglip`, and `combined` checkpoints against the cached test split. Missing checkpoint modes are skipped. For full test-set evaluation, leave `--max_samples` unset and build an untruncated test cache.
- `quantization` evaluates the combined checkpoint with FP16 and selected INT8/INT4 backbone configurations using the test images. It requires CUDA and compatible `bitsandbytes`.

For only the trained checkpoint metrics (without the zero-shot or quantization stages), use:

```bash
python evaluate.py --dataset "refcoco+" --cache_dir cache --checkpoint_dir jxu124_checkpoints --run_name final --stages trained
```

### 5. (Optional) Benchmark precision and inference cost

`compute.py` benchmarks the nine combinations of FP16, INT8, and NF4 DINOv2/SigLIP backbones with synthetic one-image inputs; it is not a RefCOCO accuracy evaluation. Run on a CUDA machine with compatible `bitsandbytes`:

```bash
python compute.py --output results/compute.csv
```

It accepts `--warmup` and `--iters` (defaults: 20 warm-up and 100 timed iterations per configuration). The CSV records latency, encoder weight memory, and compression ratio.

## Generated files and reproducibility

The `.gitignore` excludes local datasets (`train2014/`), feature caches (`cache/` and NumPy arrays), checkpoints/model-weight files, and local Python/model-download caches. It deliberately does **not** ignore `results/`, so evaluation CSVs, plots, and visualizations can be reviewed and committed when useful. Result files are outputs, not prerequisites: a fresh clone can reproduce them by following the workflow above.

On a fresh clone, recreate artifacts in order. In particular, build the full test cache and train the desired checkpoints before evaluating; the trained and quantization stages intentionally skip checkpoint modes whose files are missing. Keep dataset split, cache, checkpoint mode, and run name consistent. Training and model revisions are not pinned sufficiently for guaranteed bit-for-bit reproduction; results may vary with package versions, hardware, and model revisions.
