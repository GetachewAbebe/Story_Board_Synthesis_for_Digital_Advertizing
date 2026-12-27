"""Read text in images."""
import logging
from typing import List

import cv2
import pytesseract

logger = logging.getLogger(__name__)


def extract_text_on_image(image_location: str) -> List[str]:
    """
    Extract text written on images using OCR (Optical Character Recognition).

    Args:
    - image_location (str): The path to the image file.

    Returns:
    - List[str]: A list of strings containing the extracted text from the image.
    """
    try:
        image = cv2.imread(image_location)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        _, thresh1 = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU | cv2.THRESH_BINARY_INV)
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (18, 18))
        dilation = cv2.dilate(thresh1, rect_kernel, iterations=1)
        contours, _ = cv2.findContours(dilation, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        string_array = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            cropped = image[y:y + h, x:x + w]
            text = pytesseract.image_to_string(cropped)
            string_array.append(text)

        clean_array = [str(s).replace("\n", " ").replace("\x0c", "").replace("  ", " ").strip() for s in string_array if str(s).strip()]
        logger.info("Text extracted from image successfully")
        return clean_array
    except Exception as e:
        logger.error(f"An unexpected error occurred while extracting text from image: {e}")
        return []
