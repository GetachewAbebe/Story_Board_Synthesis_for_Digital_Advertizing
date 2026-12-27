# Storyboard Synthesis for Digital Advertising

Turning textual ad concepts and creative assets into storyboards (10 Academy, Week 12 challenge with Adludio).

## Status

Working today:

- Exploratory analysis of ad performance (ER, CTR) and the concepts JSON
- Image helpers: dimensions, OCR, dominant colours, background removal, resizing and text overlay
- Object detection: finds everyday objects (cars, people, bottles) and where they are in the image
- Concept checks: ad copy, gestures, total length, and places where a concept contradicts itself
- Storyboards: a concept from the JSON becomes a set of ad frames and one storyboard image

Not built yet: written summaries, agents and critic, and image generation.

## Technology

The challenge was written in 2024. Where its suggestions have aged, this project uses or plans a current replacement.

| Need | 2024 brief | This project | Why |
|---|---|---|---|
| Storyboard layout | - | HTML/CSS, Jinja2, Playwright | Real text layout, any ad size, sharp output |
| Concept data | - | Pydantic | Malformed concepts are reported clearly |
| Packaging | - | `pyproject.toml` and `uv` | Repeatable installs |
| Agents (planned) | AutoGen | Microsoft Agent Framework | AutoGen is in maintenance mode; this is its successor |
| Object detection | YOLO, UNET++ | RF-DETR Nano on ONNX Runtime | Apache 2.0, runs on a CPU, no PyTorch |
| Image generation (planned) | Stable Diffusion | Hosted API | No GPU needed |

## Setup

Needs Python 3.12 or newer (tested on 3.14), [uv](https://docs.astral.sh/uv/getting-started/installation/) and Google Chrome. OCR also needs [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) (`sudo apt install tesseract-ocr` on Ubuntu/Debian).

```bash
uv sync
```

Without Chrome, run `uv run playwright install chromium` once instead.

## Data

The dataset is not in the repository. Put it in `data/`:

```
data/
├── Assets/<creative id>/landing.*, endframe.*, ...
├── concepts.json
└── performance_data.csv
```

## Usage

### Storyboard

Try it with the included example, no dataset needed:

```bash
uv run storyboard examples/concepts.json -o output
```

This writes `storyboard.png`, one image per frame and the editable `storyboard.html`. With the real data:

```bash
uv run storyboard data/concepts.json --concept 3 --variant 1 --assets my_images --format MPU --brand "#d01012"
```

Concepts and variants are numbered from 0. Formats are `FS` (320x480) and `MPU` (300x250).

Images in the `--assets` folder are matched by name. For a "Brand Logo" in `frame_1`, these are tried in order:

1. `frame_1/brand-logo.png`
2. `brand-logo.png`
3. `frame_1/logo.png`
4. `logo.png`

The last two use the asset's role: `background`, `logo`, `headline`, `visual`, `interaction`, `cta` or `timer`. JPG and WebP work too. Anything not found is drawn as a labelled placeholder.

### Analysis

```python
from storyboard.analysis.image import analyze_image
from storyboard.analysis.text import analyze_concept
from storyboard.concept import load_concept

analyze_image("landing.jpg")  # size, colours, text and objects
analyze_concept(load_concept("examples/concepts.json", index=1)).issues  # button text that does not match
```

The detector knows the 80 COCO classes, so it will not find logos or buttons. It downloads a 29 MB model the first time it runs.

Background removal (`storyboard.editing.remove_background`) downloads a model the first time it runs.

## Tests

```bash
uv run pytest                  # everything; downloads the detection model once
uv run pytest -m "not model"   # skip the detection model
```

## Why the storyboard looks this way

Frames sit in one row in the order of the concept's `next_frame` links, because an ad is a timed sequence and left to right shows it at a glance. The user's gesture is written on the arrow between frames, so what causes each change is separate from what is on screen. A dashed arrow means the ad moves on by itself. A grid would fit a page better, but breaks the sequence at every row.

## Layout

- `storyboard/concept.py`: reads and checks concepts
- `storyboard/assets.py`: matches suggested assets to roles and image files
- `storyboard/render.py` and `templates/`: draw the frames and the storyboard
- `storyboard/analysis/`: image dimensions, OCR, colours and objects, plus concept checks
- `storyboard/editing.py`: background removal, resizing and text
- `examples/`: two sample concepts taken from the dataset
- `notebooks/`: exploratory analysis and feature extraction
- `tests/`: test suite
