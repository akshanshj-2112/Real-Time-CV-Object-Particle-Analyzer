import sys
from pathlib import Path
import cv2
import numpy as np

from src.preprocess import preprocess_image


def detect_objects(
    image: np.ndarray,
    min_area: int = 100,
    invert: bool = True,
):
    """
    Detect separated objects using OpenCV contours.
    Returns (annotated_image, binary_mask, results_list).
    """
    mask = preprocess_image(image, invert=invert)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    annotated = image.copy()
    results = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        obj_id = len(results) + 1
        x, y, w, h = cv2.boundingRect(cnt)

        results.append(
            {
                "id": obj_id,
                "area_px": round(float(area), 2),
                "bbox": (x, y, w, h),
            }
        )

        # Draw contour (green), bounding box (blue), and label (red)
        cv2.drawContours(annotated, [cnt], -1, (0, 255, 0), 2)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(
            annotated,
            f"#{obj_id} ({int(area)} px)",
            (x, max(y - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    return annotated, mask, results


def generate_synthetic_sample(output_path: str = "sample_images/synthetic_particles.png"):
    """Generate a clean synthetic particle image for quick testing."""
    canvas = np.full((600, 800, 3), 240, dtype=np.uint8)
    rng = np.random.default_rng(42)

    centers = [
        (120, 120, 35), (280, 140, 22), (450, 110, 45), (650, 150, 30),
        (150, 320, 50), (350, 300, 28), (540, 330, 40), (700, 350, 18),
        (200, 490, 32), (420, 480, 55), (620, 500, 26),
    ]
    for cx, cy, r in centers:
        shade = int(rng.integers(40, 110))
        cv2.circle(canvas, (cx, cy), r, (shade, shade, shade), -1)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(output_path, canvas)
    return output_path


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else generate_synthetic_sample()
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    annotated, mask, results = detect_objects(img, min_area=100, invert=True)

    print(f"Image: {img_path}")
    print(f"Total objects detected: {len(results)}")
    for r in results:
        print(f"  Object #{r['id']}: area = {r['area_px']} px, bbox = {r['bbox']}")

    out_path = "sample_images/output_detected.png"
    cv2.imwrite(out_path, annotated)
    print(f"Saved annotated result to {out_path}")

    cv2.imshow("Binary Mask", mask)
    cv2.imshow("Detected Objects", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()