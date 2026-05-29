#!/usr/bin/env python3
import argparse
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.charset import load_character_dict


NULL_CHAR = "口"


def clean_text(text, *, case_sensitive=False, strip_spaces=False, remove_null=True):
    text = "" if text is None else str(text)
    if remove_null:
        text = text.replace(NULL_CHAR, "")
    text = text.strip()
    if strip_spaces:
        text = re.sub(r"\s+", "", text)
    if not case_sensitive:
        text = text.upper()
    return text


def decode_recognition(rec, charset):
    if isinstance(rec, str):
        return rec
    if not isinstance(rec, list):
        return ""
    chars = []
    for item in rec:
        try:
            idx = int(item)
        except (TypeError, ValueError):
            continue
        if 0 <= idx < len(charset):
            chars.append(charset[idx])
    return "".join(chars)


def bbox_to_polygon(bbox):
    x, y, w, h = [float(v) for v in bbox]
    return [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]


def normalize_polygon(points):
    if not points:
        return []

    if all(isinstance(v, (int, float)) for v in points):
        flat = [float(v) for v in points]
        return list(zip(flat[0::2], flat[1::2]))

    polygon = []
    for point in points:
        if isinstance(point, (list, tuple)) and len(point) >= 2:
            polygon.append((float(point[0]), float(point[1])))
    return polygon


def signed_area(points):
    if len(points) < 3:
        return 0.0
    area = 0.0
    for idx, (x1, y1) in enumerate(points):
        x2, y2 = points[(idx + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return area / 2.0


def polygon_area(points):
    return abs(signed_area(points))


def ensure_ccw(points):
    if signed_area(points) < 0:
        return list(reversed(points))
    return points


def line_intersection(p1, p2, q1, q2):
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return p2
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def inside_half_plane(point, edge_start, edge_end):
    px, py = point
    x1, y1 = edge_start
    x2, y2 = edge_end
    return (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) >= -1e-9


def convex_intersection(subject, clip):
    subject = ensure_ccw(subject)
    clip = ensure_ccw(clip)
    output = subject
    for idx, edge_start in enumerate(clip):
        edge_end = clip[(idx + 1) % len(clip)]
        input_points = output
        output = []
        if not input_points:
            break
        previous = input_points[-1]
        for current in input_points:
            current_inside = inside_half_plane(current, edge_start, edge_end)
            previous_inside = inside_half_plane(previous, edge_start, edge_end)
            if current_inside:
                if not previous_inside:
                    output.append(line_intersection(previous, current, edge_start, edge_end))
                output.append(current)
            elif previous_inside:
                output.append(line_intersection(previous, current, edge_start, edge_end))
            previous = current
    return output


def polygon_iou(poly_a, poly_b):
    poly_a = normalize_polygon(poly_a)
    poly_b = normalize_polygon(poly_b)
    if len(poly_a) < 3 or len(poly_b) < 3:
        return 0.0
    area_a = polygon_area(poly_a)
    area_b = polygon_area(poly_b)
    if area_a <= 0 or area_b <= 0:
        return 0.0
    inter = convex_intersection(poly_a, poly_b)
    inter_area = polygon_area(inter)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def edit_distance(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, char_b in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (char_a != char_b),
            )
        prev = curr
    return prev[-1]


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def median(values):
    values = sorted(values)
    if not values:
        return 0.0
    mid = len(values) // 2
    if len(values) % 2:
        return values[mid]
    return (values[mid - 1] + values[mid]) / 2.0


def harmonic_mean(precision, recall):
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def load_annotations(annotation_path, charset, args):
    data = json.loads(Path(annotation_path).read_text(encoding="utf-8"))
    id_to_file = {image["id"]: image["file_name"] for image in data.get("images", [])}
    gts_by_file = defaultdict(list)

    for ann in data.get("annotations", []):
        image_name = id_to_file.get(ann.get("image_id"))
        if not image_name:
            continue
        polygon = normalize_polygon(ann.get("segmentation", [[]])[0] if ann.get("segmentation") else [])
        if len(polygon) < 3:
            polygon = bbox_to_polygon(ann["bbox"])
        raw_text = decode_recognition(ann.get("rec", ""), charset)
        text = clean_text(
            raw_text,
            case_sensitive=args.case_sensitive,
            strip_spaces=args.strip_spaces,
            remove_null=not args.keep_null,
        )
        gts_by_file[image_name].append(
            {
                "id": ann.get("id"),
                "image_id": ann.get("image_id"),
                "image_name": image_name,
                "polygon": polygon,
                "bbox": ann.get("bbox"),
                "raw_text": raw_text,
                "text": text,
                "matched": False,
            }
        )
    return gts_by_file


def path_after_marker(path, marker):
    if not path or not marker:
        return None
    path = str(path)
    marker = str(marker).rstrip("/") + "/"
    if marker in path:
        return path.split(marker, 1)[1]
    return None


def path_after_known_image_root(path):
    if not path:
        return None
    path = str(path).replace("\\", "/")
    markers = [
        "/frames/test/",
        "/frames/train/",
        "/test_images/",
        "/train_images/",
    ]
    for marker in markers:
        if marker in path:
            return path.split(marker, 1)[1]
    return None


def infer_file_name(item, image_root=None):
    image_path = item.get("image_path")
    if image_path and image_root:
        rel = path_after_marker(image_path, image_root)
        if rel:
            return rel
    rel = path_after_known_image_root(image_path)
    if rel:
        return rel

    for key in ("image_rel_path", "file_name", "image_name"):
        value = item.get(key)
        if value:
            return str(value)
    if image_path:
        return Path(image_path).name
    return None


def flatten_predictions(prediction_path, args):
    raw = json.loads(Path(prediction_path).read_text(encoding="utf-8"))
    rows = []

    if isinstance(raw, list):
        for pred in raw:
            if isinstance(pred, dict):
                rows.append(pred)
        return rows

    if not isinstance(raw, dict):
        return rows

    if "results" in raw:
        for item in raw["results"]:
            image_name = infer_file_name(item, args.image_root)
            for inst in item.get("instances", []) or []:
                row = dict(inst)
                row["image_name"] = image_name
                rows.append(row)
        return rows

    for group_items in raw.values():
        if not isinstance(group_items, list):
            continue
        for item in group_items:
            if not isinstance(item, dict):
                continue
            image_name = infer_file_name(item, args.image_root)
            for inst in item.get("instances", []) or []:
                row = dict(inst)
                row["image_name"] = image_name
                rows.append(row)
    return rows


def load_predictions(prediction_path, args):
    preds_by_file = defaultdict(list)
    for idx, pred in enumerate(flatten_predictions(prediction_path, args)):
        score = float(pred.get("score", 1.0))
        if score < args.score_threshold:
            continue

        polygon = pred.get("polygon") or pred.get("polys") or []
        polygon = normalize_polygon(polygon)
        if len(polygon) < 3 and pred.get("box"):
            box = pred["box"]
            if len(box) == 4:
                x1, y1, x2, y2 = [float(v) for v in box]
                polygon = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        if len(polygon) < 3:
            continue

        image_name = pred.get("image_name")
        if not image_name and pred.get("image_id") is not None:
            image_name = str(pred.get("image_id"))
        if not image_name:
            continue

        raw_text = pred.get("text", pred.get("rec", ""))
        text = clean_text(
            raw_text,
            case_sensitive=args.case_sensitive,
            strip_spaces=args.strip_spaces,
            remove_null=not args.keep_null,
        )
        preds_by_file[image_name].append(
            {
                "id": idx,
                "image_name": image_name,
                "polygon": polygon,
                "score": score,
                "raw_text": raw_text,
                "text": text,
            }
        )

    for preds in preds_by_file.values():
        preds.sort(key=lambda item: item["score"], reverse=True)
    return preds_by_file


def match_predictions(gts_by_file, preds_by_file, args):
    matches = []
    false_positives = []
    per_image = {}

    all_files = sorted(set(gts_by_file) | set(preds_by_file))
    for image_name in all_files:
        gts = gts_by_file.get(image_name, [])
        preds = preds_by_file.get(image_name, [])
        for gt in gts:
            gt["matched"] = False

        image_matches = []
        image_false_positives = []
        for pred in preds:
            best_gt = None
            best_iou = 0.0
            for gt in gts:
                if gt["matched"]:
                    continue
                iou = polygon_iou(pred["polygon"], gt["polygon"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt

            if best_gt is not None and best_iou >= args.iou_threshold:
                best_gt["matched"] = True
                pred_text = pred["text"]
                gt_text = best_gt["text"]
                distance = edit_distance(pred_text, gt_text)
                denom = max(1, len(gt_text))
                record = {
                    "image_name": image_name,
                    "gt_id": best_gt.get("id"),
                    "pred_id": pred.get("id"),
                    "score": pred["score"],
                    "iou": best_iou,
                    "pred_text": pred_text,
                    "gt_text": gt_text,
                    "pred_raw_text": pred["raw_text"],
                    "gt_raw_text": best_gt["raw_text"],
                    "edit_distance": distance,
                    "normalized_edit_distance": distance / denom,
                    "exact": pred_text == gt_text,
                }
                matches.append(record)
                image_matches.append(record)
            else:
                fp = {
                    "image_name": image_name,
                    "pred_id": pred.get("id"),
                    "score": pred["score"],
                    "pred_text": pred["text"],
                    "pred_raw_text": pred["raw_text"],
                    "best_iou": best_iou,
                }
                false_positives.append(fp)
                image_false_positives.append(fp)

        matched_gt = sum(1 for gt in gts if gt["matched"])
        per_image[image_name] = {
            "gt": len(gts),
            "pred": len(preds),
            "matched": len(image_matches),
            "false_positive": len(image_false_positives),
            "false_negative": len(gts) - matched_gt,
            "recognition_exact": sum(1 for item in image_matches if item["exact"]),
            "mean_iou": mean(item["iou"] for item in image_matches),
            "mean_normalized_edit_distance": mean(
                item["normalized_edit_distance"] for item in image_matches
            ),
        }
    return matches, false_positives, per_image


def compute_metrics(gts_by_file, preds_by_file, matches, false_positives, args):
    gt_count = sum(len(items) for items in gts_by_file.values())
    pred_count = sum(len(items) for items in preds_by_file.values())
    matched = len(matches)
    fp_count = len(false_positives)
    fn_count = gt_count - matched

    det_precision = matched / pred_count if pred_count else 0.0
    det_recall = matched / gt_count if gt_count else 0.0
    det_f1 = harmonic_mean(det_precision, det_recall)

    exact = sum(1 for item in matches if item["exact"])
    rec_accuracy = exact / matched if matched else 0.0
    rec_precision = exact / pred_count if pred_count else 0.0
    rec_recall = exact / gt_count if gt_count else 0.0
    rec_f1 = harmonic_mean(rec_precision, rec_recall)

    edit_distances = [item["edit_distance"] for item in matches]
    normalized_distances = [item["normalized_edit_distance"] for item in matches]
    ious = [item["iou"] for item in matches]

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "prediction_path": str(args.predictions),
        "annotation_path": str(args.annotations),
        "charset_path": str(args.charset),
        "score_threshold": args.score_threshold,
        "iou_threshold": args.iou_threshold,
        "case_sensitive": args.case_sensitive,
        "strip_spaces": args.strip_spaces,
        "keep_null": args.keep_null,
        "counts": {
            "images_with_gt": len(gts_by_file),
            "images_with_predictions": len(preds_by_file),
            "gt": gt_count,
            "predictions": pred_count,
            "matched": matched,
            "false_positive": fp_count,
            "false_negative": fn_count,
            "recognition_exact": exact,
        },
        "detection": {
            "precision": det_precision,
            "recall": det_recall,
            "f1": det_f1,
            "mean_iou": mean(ious),
            "median_iou": median(ious),
        },
        "recognition_on_matched": {
            "accuracy": rec_accuracy,
            "exact": exact,
            "matched": matched,
            "mean_edit_distance": mean(edit_distances),
            "median_edit_distance": median(edit_distances),
            "mean_normalized_edit_distance": mean(normalized_distances),
            "median_normalized_edit_distance": median(normalized_distances),
            "one_minus_mean_normalized_edit_distance": 1.0 - mean(normalized_distances),
        },
        "end_to_end": {
            "precision": rec_precision,
            "recall": rec_recall,
            "f1": rec_f1,
        },
    }


def write_outputs(metrics, matches, false_positives, per_image, args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    log_path = output_dir / "metrics.jsonl"
    with log_path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(metrics, ensure_ascii=False) + "\n")

    if args.save_matches:
        match_path = output_dir / "matches.json"
        match_payload = {
            "matches": matches,
            "false_positives": false_positives,
        }
        match_path.write_text(
            json.dumps(match_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.save_per_image:
        per_image_path = output_dir / "per_image.json"
        per_image_path.write_text(
            json.dumps(per_image, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return metrics_path, log_path


def print_summary(metrics, metrics_path, log_path):
    counts = metrics["counts"]
    detection = metrics["detection"]
    recognition = metrics["recognition_on_matched"]
    e2e = metrics["end_to_end"]

    print("BovText evaluation")
    print(f"  predictions: {metrics['prediction_path']}")
    print(f"  annotations: {metrics['annotation_path']}")
    print(
        "  counts: "
        f"gt={counts['gt']} pred={counts['predictions']} matched={counts['matched']} "
        f"fp={counts['false_positive']} fn={counts['false_negative']}"
    )
    print(
        "  detection: "
        f"P={detection['precision']:.4f} R={detection['recall']:.4f} "
        f"F1={detection['f1']:.4f} meanIoU={detection['mean_iou']:.4f}"
    )
    print(
        "  recognition@matched: "
        f"acc={recognition['accuracy']:.4f} exact={recognition['exact']}/{recognition['matched']} "
        f"edit={recognition['mean_edit_distance']:.4f} "
        f"NED={recognition['mean_normalized_edit_distance']:.4f}"
    )
    print(
        "  end-to-end exact: "
        f"P={e2e['precision']:.4f} R={e2e['recall']:.4f} F1={e2e['f1']:.4f}"
    )
    print(f"  wrote: {metrics_path}")
    print(f"  appended: {log_path}")


def build_parser():
    parser = argparse.ArgumentParser(
        description="Evaluate VimTS BovText predictions against COCO-style annotations."
    )
    parser.add_argument("--predictions", required=True, help="Path to predictions.json.")
    parser.add_argument("--annotations", required=True, help="Path to BovText test.json.")
    parser.add_argument("--charset", required=True, help="Path to charset.json.")
    parser.add_argument("--output-dir", default="eavaluate_result/bovtext_eval")
    parser.add_argument("--image-root", default=None, help="Optional image root used to recover relative file names.")
    parser.add_argument("--score-threshold", type=float, default=0.4)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--case-sensitive", action="store_true")
    parser.add_argument("--strip-spaces", action="store_true")
    parser.add_argument("--keep-null", action="store_true", help=f"Keep {NULL_CHAR!r} padding/null characters.")
    parser.add_argument("--save-matches", action="store_true")
    parser.add_argument("--save-per-image", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    charset = load_character_dict(args.charset)
    gts_by_file = load_annotations(args.annotations, charset, args)
    preds_by_file = load_predictions(args.predictions, args)
    matches, false_positives, per_image = match_predictions(gts_by_file, preds_by_file, args)
    metrics = compute_metrics(gts_by_file, preds_by_file, matches, false_positives, args)
    metrics_path, log_path = write_outputs(metrics, matches, false_positives, per_image, args)
    print_summary(metrics, metrics_path, log_path)


if __name__ == "__main__":
    main()
