import sys
import cv2
import numpy as np

from src.preprocess import preprocess_image
from src.metrics import compute_particle_metrics


def segment_watershed(
    image: np.ndarray,
    min_area: int = 100,
    invert: bool = True,
    dist_thresh_ratio: float = 0.5,
    pixel_to_micron: float = 1.0,
):
    """
    Split touching/overlapping particles using Marker-Controlled Watershed.
    dist_thresh_ratio: fraction of max distance transform used to find particle centers (0.3–0.7).
    """
    # 1. Reuse Week 1 preprocessing to get a clean binary mask
    mask = preprocess_image(image, invert=invert)

    # 2. Sure background: expand white blobs outward so everything outside is guaranteed background
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    sure_bg = cv2.dilate(mask, kernel, iterations=3)

    # 3. Distance transform: measure how far each white pixel is from the nearest black edge
    dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    # 4. Sure foreground (seeds): keep only the deepest centers of each particle
    _, sure_fg = cv2.threshold(
        dist_transform, dist_thresh_ratio * dist_transform.max(), 255, 0
    )
    sure_fg = np.uint8(sure_fg)

    # 5. Unknown region: the border zone between sure centers and sure background
    unknown = cv2.subtract(sure_bg, sure_fg)

    # 6. Label each disconnected center seed with a unique ID (1, 2, 3...)
    num_labels, markers = cv2.connectedComponents(sure_fg)

    # Shift all labels up by 1 so background becomes 1 (Watershed reserves 0 for "unknown")
    markers = markers + 1
    markers[unknown == 255] = 0

    # 7. Run Watershed flooding: boundaries between colliding particles get marked as -1
    markers = cv2.watershed(image.copy(), markers)

    # 8. Extract each individual particle, compute metrics, and draw results
    annotated = image.copy()
    results = []
    rng = np.random.default_rng(42)

    for label in range(2, num_labels + 1):
        particle_mask = np.uint8(markers == label) * 255
        contours, _ = cv2.findContours(
            particle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)
        if cv2.contourArea(cnt) < min_area:
            continue

        metrics = compute_particle_metrics(cnt, pixel_to_micron=pixel_to_micron)
        obj_id = len(results) + 1
        metrics["id"] = obj_id
        results.append(metrics)

        # Give each separated particle a distinct outline color
        color = tuple(int(c) for c in rng.integers(40, 230, size=3))
        cv2.drawContours(annotated, [cnt], -1, color, 2)

        cx, cy = metrics["centroid"]
        cv2.putText(
            annotated,
            f"#{obj_id}",
            (cx - 10, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Normalize distance transform to 0-255 so we can visualize it clearly
    dist_vis = cv2.normalize(dist_transform, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    return annotated, dist_vis, sure_fg, results


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "sample_images/bio_nano_1.jpg"
    ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    annotated, dist_vis, sure_fg, results = segment_watershed(
        img, min_area=100, invert=True, dist_thresh_ratio=ratio
    )

    print(f"Image: {img_path} (dist_thresh_ratio={ratio})")
    print(f"Total particles segmented: {len(results)}")
    for r in results:
        print(
            f"  #{r['id']:2d} | Area: {r['area_px']:7.1f} px | "
            f"Eq. Diam: {r['eq_diameter_px']:5.1f} px | AR: {r['aspect_ratio']:.2f}"
        )

    cv2.imwrite("sample_images/output_watershed.png", annotated)
    cv2.imshow("1. Distance Transform (Peaks = Centers)", dist_vis)
    cv2.imshow("2. Sure Foreground (Disconnected Seeds)", sure_fg)
    cv2.imshow("3. Watershed Segmented Particles", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()