"""Find objects in images with RF-DETR Nano, running on the CPU.

The model knows the 80 everyday COCO classes (people, cars, bottles, animals...).
It does not know ad elements such as logos or buttons.
"""
from functools import cache
from pathlib import Path

import numpy as np
import onnxruntime
import pooch
from PIL import Image
from pydantic import BaseModel

# Apache-2.0 export, pinned to one revision and verified by checksum
MODEL_URL = (
    "https://huggingface.co/onnx-community/rfdetr_nano-ONNX/resolve/"
    "eae21cee0687a91bcf9fa071605c48d7705d2d91/onnx/model_int8.onnx"
)
MODEL_HASH = "sha256:b7ac65b911fdb07b2f3f17b4a4e3bfada76e202f8b9c536b91159945c9fea7e1"
INPUT_SIZE = 384
# ImageNet statistics. The export's config turns normalisation off, but in our
# benchmark detections were more confident and more often right with it on.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane", 6: "bus", 7: "train",
    8: "truck", 9: "boat", 10: "traffic light", 11: "fire hydrant", 13: "stop sign",
    14: "parking meter", 15: "bench", 16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe", 27: "backpack",
    28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase", 34: "frisbee", 35: "skis",
    36: "snowboard", 37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle", 46: "wine glass",
    47: "cup", 48: "fork", 49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza",
    60: "donut", 61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop", 74: "mouse", 75: "remote",
    76: "keyboard", 77: "cell phone", 78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush",
}


class DetectedObject(BaseModel):
    label: str
    confidence: float
    box: tuple[int, int, int, int]  # left, top, right, bottom in pixels
    position: str  # e.g. "top left"


@cache
def _session() -> onnxruntime.InferenceSession:
    """Load the model once, downloading it (29 MB) the first time."""
    path = pooch.retrieve(MODEL_URL, known_hash=MODEL_HASH, path=pooch.os_cache("storyboard"))
    return onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])


def flatten(image: Image.Image) -> Image.Image:
    """Return an RGB copy with transparent areas on white."""
    image = image.convert("RGBA")
    background = Image.new("RGBA", image.size, "white")
    return Image.alpha_composite(background, image).convert("RGB")


def describe_position(box: tuple[int, int, int, int], size: tuple[int, int]) -> str:
    """Name the third of the image that holds the centre of a box."""
    column = min(2, int(3 * (box[0] + box[2]) / 2 / size[0]))
    row = min(2, int(3 * (box[1] + box[3]) / 2 / size[1]))
    if row == column == 1:
        return "center"
    return " ".join(part for part in (("top", "", "bottom")[row], ("left", "", "right")[column]) if part)


def decode(logits: np.ndarray, boxes: np.ndarray, size: tuple[int, int], threshold: float) -> list[DetectedObject]:
    """Turn raw model output for one image into objects, most confident first."""
    scores = 1 / (1 + np.exp(-logits))
    best = scores.argmax(axis=1)
    confidence = scores.max(axis=1)
    objects = []
    for i in np.argsort(-confidence):
        if confidence[i] < threshold:
            break
        if int(best[i]) not in COCO_LABELS:
            continue
        x, y, w, h = boxes[i]
        corners = np.clip([x - w / 2, y - h / 2, x + w / 2, y + h / 2], 0, 1) * (size * 2)
        box = tuple(int(round(value)) for value in corners)
        objects.append(DetectedObject(
            label=COCO_LABELS[int(best[i])], confidence=round(float(confidence[i]), 3),
            box=box, position=describe_position(box, size),
        ))
    return objects


def detect_objects(image_path: str | Path, threshold: float = 0.5) -> list[DetectedObject]:
    """Find everyday objects in an image."""
    with Image.open(image_path) as image:
        image = flatten(image)
    resized = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    normalized = (np.asarray(resized, dtype=np.float32) / 255 - MEAN) / STD
    pixels = normalized.transpose(2, 0, 1)[None]
    logits, boxes = _session().run(["logits", "pred_boxes"], {"pixel_values": pixels})
    return decode(logits[0], boxes[0], image.size, threshold)
