import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


BASE_DIR = Path(__file__).parent
DATA_YAML = BASE_DIR / "dataset" / "data.yaml"
WEIGHTS_DIR = BASE_DIR / "weights"
BEST_WEIGHTS = WEIGHTS_DIR / "best.pt"
RESULTS_DIR = BASE_DIR / "results"
TEST_IMAGES_DIR = BASE_DIR / "dataset" / "test" / "images"

# Class IDs from data.yaml: 0 = Price, 1 = Product
PRICE_CLASS_ID = 0
PRODUCT_CLASS_ID = 1


def train_model(epochs: int = 25, imgsz: int = 640, batch: int = 8) -> Path:
    """Fine-tune YOLOv8n on the supermarket shelf dataset and save best weights."""
    model = YOLO("yolov8n.pt")
    train_results = model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=str(BASE_DIR / "runs"),
        name="shelf_yolov8n",
        exist_ok=True,
    )

    save_dir = Path(train_results.save_dir)
    trained_best = save_dir / "weights" / "best.pt"
    if not trained_best.exists():
        raise FileNotFoundError(f"Expected trained weights not found at: {trained_best}")

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(trained_best, BEST_WEIGHTS)

    for plot_name in ("results.png", "confusion_matrix.png"):
        plot_src = save_dir / plot_name
        if plot_src.exists():
            shutil.copy2(plot_src, RESULTS_DIR / plot_name)

    print(f"Training complete. Best weights saved to: {BEST_WEIGHTS}")
    return BEST_WEIGHTS


def evaluate_model(weights_path: Path = BEST_WEIGHTS) -> dict:
    """Run validation on the trained model and print key detection metrics."""
    model = YOLO(str(weights_path))
    metrics = model.val(data=str(DATA_YAML), verbose=False)

    summary = {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50-95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }

    print("\n=== VALIDATION METRICS ===")
    print(f"mAP@50:    {summary['mAP50']:.4f}")
    print(f"mAP@50-95: {summary['mAP50-95']:.4f}")
    print(f"Precision: {summary['precision']:.4f}")
    print(f"Recall:    {summary['recall']:.4f}")
    return summary


def detect_empty_shelf_gaps(
    product_boxes: list[tuple[int, int, int, int]],
    price_boxes: list[tuple[int, int, int, int]],
    img_shape: tuple[int, int, int],
) -> list[tuple[int, int, int, int]]:
    """Estimate empty shelf spots using price-tag alignment and horizontal product gaps."""
    img_h, img_w = img_shape[:2]
    if not product_boxes:
        return []

    widths = [x2 - x1 for x1, _, x2, _ in product_boxes]
    heights = [y2 - y1 for _, y1, _, y2 in product_boxes]
    med_w = float(np.median(widths))
    med_h = float(np.median(heights))

    empty_spots: list[tuple[int, int, int, int]] = []

    # 1. Check price tags that do not have a product detected directly above them
    for px1, py1, px2, py2 in price_boxes:
        p_cx = (px1 + px2) / 2.0
        has_product_above = False
        for x1, y1, x2, y2 in product_boxes:
            horiz_match = (x1 - med_w * 0.25) <= p_cx <= (x2 + med_w * 0.25)
            vert_match = (py1 - med_h * 2.2) <= y2 <= (py2 + med_h * 0.35)
            if horiz_match and vert_match:
                has_product_above = True
                break

        if not has_product_above:
            ex1 = max(0, int(p_cx - med_w * 0.45))
            ex2 = min(img_w - 1, int(p_cx + med_w * 0.45))
            ey2 = max(1, py1 - 4)
            ey1 = max(0, int(ey2 - med_h * 0.85))
            if ex2 - ex1 > 12 and ey2 - ey1 > 12:
                empty_spots.append((ex1, ey1, ex2, ey2))

    # 2. Check wide horizontal gaps between adjacent products on the same shelf row
    rows: list[list[tuple[int, int, int, int]]] = []
    for box in sorted(product_boxes, key=lambda b: (b[1] + b[3]) / 2.0):
        cy = (box[1] + box[3]) / 2.0
        placed = False
        for row in rows:
            row_cy = float(np.mean([(b[1] + b[3]) / 2.0 for b in row]))
            if abs(cy - row_cy) < med_h * 0.6:
                row.append(box)
                placed = True
                break
        if not placed:
            rows.append([box])

    for row in rows:
        row_sorted = sorted(row, key=lambda b: b[0])
        for left_box, right_box in zip(row_sorted, row_sorted[1:]):
            gap_x1 = left_box[2]
            gap_x2 = right_box[0]
            if (gap_x2 - gap_x1) >= med_w * 1.35:
                gap_y1 = min(left_box[1], right_box[1])
                gap_y2 = max(left_box[3], right_box[3])
                gap_cx = (gap_x1 + gap_x2) / 2.0
                gap_cy = (gap_y1 + gap_y2) / 2.0
                already_marked = any(
                    ex1 <= gap_cx <= ex2 and ey1 <= gap_cy <= ey2
                    for ex1, ey1, ex2, ey2 in empty_spots
                )
                if not already_marked:
                    empty_spots.append((gap_x1 + 4, gap_y1, gap_x2 - 4, gap_y2))

    return empty_spots


def analyze_shelf_image(
    model: YOLO,
    image_path: Path,
    output_path: Path,
    conf: float = 0.25,
) -> dict:
    """Detect products and price tags, estimate empty shelf spots, and save annotated image."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    results = model.predict(source=img, conf=conf, verbose=False)[0]

    product_boxes: list[tuple[int, int, int, int]] = []
    price_boxes: list[tuple[int, int, int, int]] = []

    for box in results.boxes:
        cls_id = int(box.cls[0].item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        if cls_id == PRODUCT_CLASS_ID:
            product_boxes.append((x1, y1, x2, y2))
        elif cls_id == PRICE_CLASS_ID:
            price_boxes.append((x1, y1, x2, y2))

    empty_spots = detect_empty_shelf_gaps(product_boxes, price_boxes, img.shape)

    annotated = img.copy()
    for x1, y1, x2, y2 in product_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 200, 0), 2)

    for x1, y1, x2, y2 in price_boxes:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 160, 0), 2)

    for x1, y1, x2, y2 in empty_spots:
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            annotated,
            "EMPTY",
            (x1 + 4, max(y1 + 18, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )

    # HUD summary overlay
    cv2.rectangle(annotated, (12, 12), (310, 128), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        f"PRODUCTS: {len(product_boxes)}",
        (24, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 230, 0),
        2,
    )
    cv2.putText(
        annotated,
        f"PRICE TAGS: {len(price_boxes)}",
        (24, 76),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 180, 0),
        2,
    )
    cv2.putText(
        annotated,
        f"EMPTY SPOTS: {len(empty_spots)}",
        (24, 110),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 80, 255),
        2,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)

    stats = {
        "image": image_path.name,
        "products": len(product_boxes),
        "price_tags": len(price_boxes),
        "empty_spots": len(empty_spots),
    }
    print(
        f"[{image_path.name}] Products: {stats['products']} | "
        f"Price tags: {stats['price_tags']} | Empty spots: {stats['empty_spots']}"
    )
    return stats


def run_test_inference(weights_path: Path = BEST_WEIGHTS, conf: float = 0.25) -> None:
    """Run shelf analysis on all images in the test split."""
    model = YOLO(str(weights_path))
    test_images = sorted(TEST_IMAGES_DIR.glob("*"))
    if not test_images:
        raise FileNotFoundError(f"No test images found in: {TEST_IMAGES_DIR}")

    print("\n=== SHELF ANALYTICS (TEST SET) ===")
    for idx, img_path in enumerate(test_images, start=1):
        out_path = RESULTS_DIR / f"pred_test_{idx}.jpg"
        analyze_shelf_image(model, img_path, out_path, conf=conf)
    print(f"Annotated test images saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 Supermarket Shelf Detection & Analytics")
    parser.add_argument("--train", action="store_true", help="Train YOLOv8n model on the dataset")
    parser.add_argument("--eval", action="store_true", help="Evaluate trained model on validation set")
    parser.add_argument("--predict", action="store_true", help="Run shelf analytics on test images")
    parser.add_argument("--epochs", type=int, default=25, help="Number of training epochs")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    args = parser.parse_args()

    run_all = not (args.train or args.eval or args.predict)

    if args.train or (run_all and not BEST_WEIGHTS.exists()):
        train_model(epochs=args.epochs)

    if args.eval or run_all:
        evaluate_model(BEST_WEIGHTS)

    if args.predict or run_all:
        run_test_inference(BEST_WEIGHTS, conf=args.conf)
