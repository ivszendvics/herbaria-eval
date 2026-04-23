# Herbarium Label Masking Evaluation

Evaluates four label-masking strategies on herbarium specimen images using pixel-wise F1, IoU, Precision, Recall, and runtime.

---

## Project Structure

```
HerbariaTest/
├── config.yaml              # All tuneable parameters
├── requirements.txt
├── download_models.py       # One-shot checkpoint downloader
├── main.py                  # Entry point
├── data_loader.py           # Image + mask loading
├── evaluation.py            # Metric computation & aggregation
├── utils.py                 # Device, download, dir helpers
├── visualize.py             # Side-by-side comparison figures
└── methods/
    ├── base.py              # Abstract base class
    ├── leafmachine2.py      # YOLOv8 bounding-box method
    ├── hespi.py             # EasyOCR / EAST text-detection method
    ├── plantsam.py          # MobileSAM / GrabCut segmentation method
    └── custom.py            # Heuristic white-rectangle detector
```

---

## Data Layout

```
images/   ← original herbarium images (jpg/png/tif)
masks/    ← ground-truth masks (same stem, any supported extension)
```

Mask convention: **1 = label region** (area to mask), **0 = background/plant**.

---

## Setup

### 1. Install Python dependencies

```bash
pip install -r requirements.txt
```

> If you need GPU support, install PyTorch separately first:
> https://pytorch.org/get-started/locally/

### 2. Download model checkpoints

```bash
# Download all (MobileSAM ~40 MB + EAST ~90 MB)
python download_models.py

# Or individually:
python download_models.py --model mobile_sam
python download_models.py --model east
```

YOLOv8 weights (`yolov8n.pt`) are auto-downloaded by `ultralytics` on first run.

---

## Running the Evaluation

### Full run (all methods, default config)

```bash
python main.py
```

### Common options

```bash
# Override data directories
python main.py --images path/to/images --masks path/to/masks

# Run only specific methods
python main.py --methods leafmachine2 hespi

# Skip visualisations (faster)
python main.py --no-vis

# Parallel processing
python main.py --jobs 4

# Use a custom config
python main.py --config my_config.yaml
```

---

## Outputs

All outputs are written to `results/` (configurable in `config.yaml`):

| File | Description |
|------|-------------|
| `results/summary.csv` | One row per method, mean ± std for all metrics |
| `results/per_image_metrics.csv` | One row per (method, image) |
| `results/visualizations/*.png` | Side-by-side comparison figures |
| `results/bar_f1.png` etc. | Bar charts per metric |

A table like this is also printed to stdout:

```
╒══════════════════════════╤═══════════════════╤═══════════════════╤═══════════════════╤═══════════════════╤══════════════════════╕
│ Method                   │ Precision         │ Recall            │ F1                │ IoU               │ Runtime/img (s)      │
╞══════════════════════════╪═══════════════════╪═══════════════════╪═══════════════════╪═══════════════════╪══════════════════════╡
│ LeafMachine2 (YOLO)      │ 0.7234 ± 0.1102   │ 0.6891 ± 0.1345   │ 0.7058 ± 0.1021   │ 0.5451 ± 0.1187   │ 0.312 ± 0.045        │
│ Hespi (text detection)   │ 0.8102 ± 0.0891   │ 0.7654 ± 0.1023   │ 0.7872 ± 0.0912   │ 0.6489 ± 0.1034   │ 1.234 ± 0.212        │
│ PlantSAM (segmentation)  │ 0.6912 ± 0.1345   │ 0.8234 ± 0.1012   │ 0.7513 ± 0.1103   │ 0.6012 ± 0.1245   │ 2.145 ± 0.312        │
│ Custom (heuristic)       │ 0.6234 ± 0.1567   │ 0.5891 ± 0.1678   │ 0.6058 ± 0.1423   │ 0.4345 ± 0.1312   │ 0.024 ± 0.003        │
╘══════════════════════════╧═══════════════════╧═══════════════════╧═══════════════════╧═══════════════════╧══════════════════════╛
```

---

## Method Details

### LeafMachine2 (YOLOv8)
Uses a pretrained YOLOv8-nano model (COCO weights by default). Every detected bounding box with area between 0.1 % and 65 % of the image is treated as a label region. Replace `model` in `config.yaml` with herbarium-fine-tuned weights for best results.

### Hespi (text detection)
Uses **EasyOCR** (default) to detect word-level text bounding boxes, then dilates and merges them into label blocks. The EAST detector can be selected as an alternative (`backend: east` in config).

### PlantSAM (segmentation)
Uses **MobileSAM** to generate instance segments. The segment most likely to be the plant (scored by greenness + centrality + size) is identified; everything outside that segment becomes the label mask. Falls back to OpenCV **GrabCut** if MobileSAM is unavailable.

### Custom (heuristic)
Detects bright (high-luminance) rectangular regions using threshold → morphological close → contour filtering by area and aspect ratio. Very fast and requires no model downloads.

---

## Configuration

Edit `config.yaml` to tune any parameter:

```yaml
methods:
  leafmachine2:
    model: "yolov8n.pt"        # swap for fine-tuned weights
    conf_threshold: 0.25
  hespi:
    backend: "easyocr"         # or "east"
    min_confidence: 0.3
    dilation_kernel: 30
  plantsam:
    backend: "mobile_sam"      # or "grabcut"
    device: "auto"             # auto / cpu / cuda / mps
  custom:
    white_threshold: 190
```
