"""Edit image assets: background removal, resizing and text."""
import logging
import os
from typing import Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def remove_background(image_path: str, output_path: str) -> Image.Image:
    """
    Removes the background from an image and saves the result.

    :param image_path: Path to the input image file.
    :param output_path: Path to save the output image file.
    :return: The image with background removed.
    """
    try:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image file '{image_path}' not found.")

        # Imported here because rembg is slow to load and only needed by this function
        from rembg import remove

        input_image = Image.open(image_path)
        output_image = remove(input_image)
        output_image.save(output_path)

        logger.info(f"Background removed from image '{image_path}'. Result saved to '{output_path}'.")
        return output_image
    except Exception as e:
        logger.error(f"An error occurred while removing the background from image '{image_path}': {e}")
        return None


def fit_within(image: Image.Image, target_width: int, target_height: int) -> Image.Image:
    """Return a copy of the image scaled to fit the target box, keeping its proportions."""
    if target_width <= 0 or target_height <= 0:
        raise ValueError("Target width and height must be positive integers.")
    ratio = min(target_width / image.width, target_height / image.height)
    new_size = (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
    return image.resize(new_size, Image.LANCZOS)


def save_image(image: Image.Image, output_path: str) -> None:
    """Save an image, dropping transparency for formats that cannot store it."""
    if os.path.splitext(output_path)[1].lower() in (".jpg", ".jpeg"):
        image = image.convert("RGB")
    image.save(output_path)


def resize_image(image_path: str, target_width: int, target_height: int, output_path: str) -> str:
    """
    Resize an image to fit within target dimensions while maintaining aspect ratio.

    Args:
        image_path (str): The path to the image file.
        target_width (int): The desired width of the resized image.
        target_height (int): The desired height of the resized image.
        output_path (str): Path to save the output image file.

    Returns:
        str: The path to the resized image.

    Raises:
        ValueError: If either the target width or height is non-positive.
        FileNotFoundError: If the image file does not exist.
        Exception: For any other unexpected error.
    """
    try:
        image = Image.open(image_path).convert("RGBA")
        save_image(fit_within(image, target_width, target_height), output_path)

        logger.info(f"Image resized and saved to {output_path}")
        return output_path
    except ValueError as ve:
        logger.error(f"Error in resizing image: {ve}")
        raise ve
    except FileNotFoundError as fnfe:
        logger.error(f"Image file not found: {image_path}")
        raise fnfe
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}")
        raise e


def add_text_to_image(image_path: str, text: str, text_color: Tuple[int, int, int] = (255, 255, 255),
                      font_path: Optional[str] = None, font_size: int = 24,
                      position: Tuple[int, int] = (10, 10), font_weight: str = "normal") -> None:
    """
    Adds text to an image with specified color, font, and position.

    Args:
        image_path (str): Path to the input image file.
        text (str): Text to be added to the image.
        text_color (Tuple[int, int, int]): RGB color tuple for the text (default is white).
        font_path (str): Path to a TrueType font file (default is Pillow's built-in font).
        font_size (int): Font size (default is 24).
        position (Tuple[int, int]): Position where the text will be placed on the image (default is top-left corner).
        font_weight (str): Font weight ("normal" or "bold", default is "normal").

    Returns:
        None. The image with added text is saved in place.

    Raises:
        FileNotFoundError: If the font file specified by `font_path` is not found.
        Exception: For any other unexpected errors during text addition.
    """
    try:
        # Open the image
        image = Image.open(image_path).convert("RGBA")
        
        # Ensure the font path exists
        if font_path and not os.path.exists(font_path):
            raise FileNotFoundError(f"Font file '{font_path}' not found.")

        # Load the font
        font = ImageFont.truetype(font_path, font_size) if font_path else ImageFont.load_default(font_size)

        # Create ImageDraw object
        draw = ImageDraw.Draw(image)

        # Draw the text on the image
        draw.text(position, text, font=font, fill=text_color, stroke_width=1 if font_weight == "bold" else 0)

        # Save the image with text
        save_image(image, image_path)

        logger.info(f"Text '{text}' added to image '{image_path}' successfully.")

    except FileNotFoundError as fnf_error:
        logger.error(f"Font file '{font_path}' not found: {fnf_error}")
        raise fnf_error

    except Exception as e:
        logger.error(f"An unexpected error occurred while adding text to image '{image_path}': {e}")
        raise e
