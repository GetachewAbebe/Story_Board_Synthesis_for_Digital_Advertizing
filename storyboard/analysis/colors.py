"""Find the dominant colours in images."""
import logging
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import webcolors
from PIL import Image

logger = logging.getLogger(__name__)

# CSS3 colour palette as an (n, 3) array, used to snap pixels to named colours.
CSS3_RGB = np.array([tuple(webcolors.name_to_rgb(name)) for name in webcolors.names("css3")])


def closest_colour(requested_colour: Tuple[int, int, int]) -> Tuple[int, int, int]:
    """
    Find the CSS3 named colour closest to a given RGB colour.

    Args:
    - requested_colour (Tuple[int, int, int]): The RGB colour to match.

    Returns:
    - Tuple[int, int, int]: The RGB value of the closest CSS3 colour.
    """
    distances = ((CSS3_RGB - np.array(requested_colour)) ** 2).sum(axis=1)
    return tuple(int(channel) for channel in CSS3_RGB[distances.argmin()])


def top_colors(image: Image.Image, n: int) -> pd.Series:
    """
    Determine the dominant colors in an image.

    Args:
    - image (Image.Image): The input image.
    - n (int): The number of dominant colors to retrieve.

    Returns:
    - pd.Series: A pandas Series containing the dominant colors and their percentages in the image.
    """
    try:
        image = image.convert('RGB').resize((300, 300))
        # Match each distinct colour once instead of once per pixel
        pixels, inverse = np.unique(np.asarray(image).reshape(-1, 3), axis=0, return_inverse=True)
        matches = [closest_colour(pixel) for pixel in pixels.astype(int)]
        detected_colors = [matches[i] for i in inverse.ravel()]
        Series_Colors = pd.Series(detected_colors)
        output = Series_Colors.value_counts() / len(Series_Colors)
        logger.info("Dominant colors determined successfully")
        return output.head(n)
    except Exception as e:
        logger.error(f"An unexpected error occurred while determining dominant colors: {e}")
        return pd.Series({})


def extract_dominant_colors(image_location: str) -> pd.Series:
    """
    Determine the dominant colors in an image.

    Args:
    - image_location (str): The path to the image file.

    Returns:
    - pd.Series: A pandas Series containing the dominant colors and their percentages in the image.
    """
    try:
        img = Image.open(image_location)
        result = top_colors(img, 10)
        logger.info("Dominant colors extracted from image successfully")
        return result
    except Exception as e:
        logger.error(f"An unexpected error occurred while determining dominant colors: {e}")
        return pd.Series({})


def plot_dominant_colors(series: pd.Series) -> None:
    """
    Plot a pie chart showing the composition of dominant colors.

    Args:
    - series (pd.Series): A pandas Series containing the dominant colors and their percentages.
    """
    try:
        plt.figure(figsize=(8, 8))
        colors = [tuple(channel / 255 for channel in rgb) for rgb in series.index]
        series.plot(kind='pie', colors=colors, autopct='%1.1f%%', startangle=140)
        plt.title('Dominant Colors Composition')
        plt.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
        plt.ylabel('')
        plt.show()
    except Exception as e:
        logger.error(f"An unexpected error occurred while plotting dominant colors: {e}")
