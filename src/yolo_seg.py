import sys
import cv2
import numpy as np
from ultralytics import YOLO

from src.metrics import (
    compute_particle_metrics,
    results_to_dataframe,
    compute_distribution_stats,
)


def segment_yolo(
    image: np.ndarray,
    model_path: str = "yolov8n-seg.pt",
    conf: float = 0.25,
    min_area: int = 100,
    pixel_to_micron: float = 1.0,
):
    """
    Run Ultralytics YOLO instance segmentation and compute unified particle metrics.
    Returns (annotated_image, results_list, dataframe, stats_dict).
    """
    model = YOLO(model_path)
    predictions = model.predict(source=image, conf=conf, verbose=False)
    result = predictions[0]

    annotated = image.copy()
    results = []
    rng = np.random.default_rng(42)

    if result.masks is not None:
        polygons = result.masks.xy
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confs = result.boxes.conf.cpu().numpy()
        names = result.names

        for poly, cls_id, score in zip(polygons, classes, confs):
            if len(poly) < 3:
                continue

            # Convert YOLO (P, 2) float polygon into OpenCV contour shape (P, 1, 2)
            cnt = np.round(poly).astype(np.int32).reshape((-1, 1, 2))
            if cv2.contourArea(cnt) < min_area:
                continue

            metrics = compute_particle_metrics(cnt, pixel_to_micron=pixel_to_micron)
            obj_id = len(results) + 1
            metrics["id"] = obj_id
            metrics["class"] = names[cls_id]
            metrics["confidence"] = round(float(score), 3)
            results.append(metrics)

            color = tuple(int(c) for c in rng.integers(40, 230, size=3))
            cv2.drawContours(annotated, [cnt], -1, color, 2)

            cx, cy = metrics["centroid"]
            label = f"#{obj_id} ({score:.2f})"
            cv2.putText(
                annotated,
                label,
                (max(cx - 25, 5), max(cy, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )

    df = results_to_dataframe(results)
    stats = compute_distribution_stats(df, unit="px" if pixel_to_micron == 1.0 else "um")
    return annotated, results, df, stats


if __name__ == "__main__":
    img_path = sys.argv[1] if len(sys.argv) > 1 else "sample_images/bio_nano_1.jpg"
    conf = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
    model_path = sys.argv[3] if len(sys.argv) > 3 else "models/bionano_yolov8n_seg.pt"

    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {img_path}")

    annotated, results, df, stats = segment_yolo(img, model_path=model_path, conf=conf)

    print(f"\nImage: {img_path} | Model: {model_path} | conf={conf}")
    print(f"Summary Stats: {stats}\n")
    if not df.empty:
        print(df.to_string(index=False))
    else:
        print("No objects detected above confidence threshold.")

    cv2.imwrite("sample_images/output_yolo.png", annotated)
    cv2.imshow("YOLOv8-seg Output", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()