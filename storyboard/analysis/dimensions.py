"""Measure images."""
import logging
from typing import Tuple

import cv2

logger = logging.getLogger(__name__)


def get_image_dimensions(image_path: str) -> Tuple[int, int]:
    """
    Get the width and height of an image.

    Args:
    - image_path (str): The path to the image file.

    Returns:
    - tuple: A tuple containing the width and height of the image.
    """
    try:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Unable to load image from {image_path}")

        height, width, _ = image.shape
        logger.info(f"Image dimensions retrieved successfully for {image_path}")
        return width, height
    except Exception as e:
        logger.error(f"An error occurred while getting image dimensions: {e}")
        return None, None
