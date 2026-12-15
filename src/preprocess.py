import cv2
import numpy as np


def preprocess_image(
    image: np.ndarray,
    blur_kernel: int = 5,
    invert: bool = True,
    morph_kernel: int = 3,
    morph_iterations: int = 2,
) -> np.ndarray:
    """
    Convert an image to a clean binary mask for contour detection.
    Set invert=True when particles/objects are darker than the background.
    """
    # 1. Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2. Gaussian blur to reduce high-frequency noise
    k = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
    blurred = cv2.GaussianBlur(gray, (k, k), 0)

    # 3. Otsu's automatic thresholding
    thresh_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, binary = cv2.threshold(blurred, 0, 255, thresh_type + cv2.THRESH_OTSU)

    # 4. Morphological opening (removes tiny noise) + closing (fills small holes)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
    )
    opened = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, kernel, iterations=morph_iterations
    )
    cleaned = cv2.morphologyEx(
        opened, cv2.MORPH_CLOSE, kernel, iterations=1
    )

    return cleaned