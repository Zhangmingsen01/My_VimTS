#!/usr/bin/env python3
import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.charset import DEFAULT_CHARSET, build_char_to_id, encode_text as encode_text_with_charset, save_character_dict

CTLABELS = DEFAULT_CHARSET
CHAR_TO_ID = build_char_to_id(CTLABELS)
NULL_ID = len(CTLABELS)


def encode_text(text, length=25):
    return encode_text_with_charset(text, CHAR_TO_ID, NULL_ID, length)


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    area = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        area += x1 * y2 - x2 * y1
    return abs(area) / 2.0


def clamp_points(points, width, height):
    out = []
    for x, y in points:
        out.append([float(min(max(x, 0), width - 1)), float(min(max(y, 0), height - 1))])
    return out


def bbox_from_points(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    return [float(x0), float(y0), float(max(1.0, x1 - x0)), float(max(1.0, y1 - y0))]


def rect_bezier_from_bbox(bbox):
    x, y, w, h = bbox
    x0, y0, x1, y1 = x, y, x + w, y + h
    return [
        x0, y0,
        x0 + w / 3.0, y0,
        x0 + 2.0 * w / 3.0, y0,
        x1, y0,
        x0, y1,
        x0 + w / 3.0, y1,
        x0 + 2.0 * w / 3.0, y1,
        x1, y1,
    ]


def order_quad_points(points):
    if len(points) != 4:
        raise ValueError(f"Expected 4 points, got {len(points)}")

    sums = [point[0] + point[1] for point in points]
    diffs = [point[1] - point[0] for point in points]
    indices = [
        min(range(4), key=lambda idx: sums[idx]),   # top-left
        min(range(4), key=lambda idx: diffs[idx]),  # top-right
        max(range(4), key=lambda idx: sums[idx]),   # bottom-right
        max(range(4), key=lambda idx: diffs[idx]),  # bottom-left
    ]
    if len(set(indices)) == 4:
        return [points[idx] for idx in indices]

    center_x = sum(point[0] for point in points) / 4.0
    center_y = sum(point[1] for point in points) / 4.0
    ordered = sorted(points, key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x))
    start = min(range(4), key=lambda idx: (ordered[idx][1] + ordered[idx][0], ordered[idx][1], ordered[idx][0]))
    ordered = ordered[start:] + ordered[:start]
    if ordered[1][0] < ordered[-1][0]:
        ordered = [ordered[0], ordered[-1], ordered[-2], ordered[1]]
    return ordered


def quad_bezier_from_points(points, bbox):
    if len(points) != 4:
        return rect_bezier_from_bbox(bbox)
    p0, p1, p2, p3 = order_quad_points(points)

    def interp(a, b, ratio):
        return [a[0] + (b[0] - a[0]) * ratio, a[1] + (b[1] - a[1]) * ratio]

    top = [p0, interp(p0, p1, 1.0 / 3.0), interp(p0, p1, 2.0 / 3.0), p1]
    bottom = [p3, interp(p3, p2, 1.0 / 3.0), interp(p3, p2, 2.0 / 3.0), p2]
    return [coord for point in top + bottom for coord in point]


def coco_template():
    return {
        "licenses": [],
        "info": {"description": "VimTS local reproduction data"},
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "text", "supercategory": "text"}],
    }


def ensure_symlink(link_path, target_path):
    link_path = Path(link_path)
    target_path = Path(target_path)
    if link_path.exists() or link_path.is_symlink():
        return
    link_path.symlink_to(os.path.relpath(target_path, link_path.parent))


def parse_ctw_label(label_path, width, height):
    instances = []
    for raw in Path(label_path).read_text().splitlines():
        raw = raw.strip().replace("\ufeff", "")
        if not raw:
            continue
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        try:
            nums = [float(p) for p in parts[:32]]
        except ValueError:
            continue
        if len(nums) < 32:
            continue
        x0, y0 = nums[0], nums[1]
        rel = nums[4:32]
        points = [[x0 + rel[i], y0 + rel[i + 1]] for i in range(0, len(rel), 2)]
        points = clamp_points(points, width, height)
        bbox = bbox_from_points(points)
        if bbox[2] <= 1 or bbox[3] <= 1:
            continue
        instances.append((points, bbox))
    return instances


def prepare_ctw(root):
    ctw_root = root / "ctw1500"
    ensure_symlink(ctw_root / "train_images", ctw_root / "train" / "text_image")
    ensure_symlink(ctw_root / "test_images", ctw_root / "test" / "text_image")
    ann_dir = ctw_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)

    outputs = []
    for split, image_dir, label_dir, ann_name in [
        ("train", ctw_root / "train_images", ctw_root / "train" / "text_label_curve", "train_96voc.json"),
        ("test", ctw_root / "test_images", ctw_root / "test" / "text_label_circum", "test.json"),
    ]:
        coco = coco_template()
        ann_id = 1
        for image_path in sorted(image_dir.glob("*.jpg")):
            stem = image_path.stem
            image_id = int(stem) if stem.isdigit() else len(coco["images"]) + 1
            width, height = Image.open(image_path).size
            coco["images"].append({
                "id": image_id,
                "file_name": image_path.name,
                "width": width,
                "height": height,
            })
            label_path = label_dir / f"{stem}.txt"
            if not label_path.exists():
                continue
            for points, bbox in parse_ctw_label(label_path, width, height):
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": max(polygon_area(points), bbox[2] * bbox[3]),
                    "iscrowd": 0,
                    "segmentation": [[v for pt in points for v in pt]],
                    "bezier_pts": rect_bezier_from_bbox(bbox),
                    "rec": [NULL_ID] * 25,
                })
                ann_id += 1
        out_path = ann_dir / ann_name
        out_path.write_text(json.dumps(coco))
        outputs.append((split, out_path, len(coco["images"]), len(coco["annotations"])))
    return outputs


def prepare_vtd(root):
    vtd_root = root / "VTD-368K"
    ann_dir = vtd_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    coco = coco_template()
    image_id = 1
    ann_id = 1

    for video_dir in sorted(p for p in vtd_root.iterdir() if p.is_dir() and p.name != "annotations"):
        ann_path = video_dir / "ann.json"
        if not ann_path.exists():
            continue
        frames = json.loads(ann_path.read_text())
        for frame_idx, frame_ann in enumerate(frames):
            image_path = video_dir / f"{frame_idx:06d}.jpg"
            if not image_path.exists():
                continue
            width, height = Image.open(image_path).size
            coco["images"].append({
                "id": image_id,
                "file_name": f"{video_dir.name}/{image_path.name}",
                "width": width,
                "height": height,
            })
            for inst in frame_ann.get("instances", {}).values():
                coords = inst.get("coords", [])
                if len(coords) < 3:
                    continue
                points = clamp_points(coords, width, height)
                bbox = bbox_from_points(points)
                if bbox[2] <= 1 or bbox[3] <= 1:
                    continue
                coco["annotations"].append({
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": bbox,
                    "area": max(polygon_area(points), bbox[2] * bbox[3]),
                    "iscrowd": 0,
                    "segmentation": [[v for pt in points for v in pt]],
                    "bezier_pts": rect_bezier_from_bbox(bbox),
                    "rec": encode_text(inst.get("text", "")),
                })
                ann_id += 1
            image_id += 1

    out_path = ann_dir / "train.json"
    out_path.write_text(json.dumps(coco))
    return [("train", out_path, len(coco["images"]), len(coco["annotations"]))]


def resolve_bovtext_split_root(bov_root, split):
    split_candidates = {
        "train": ["train", "Train"],
        "test": ["test", "Test"],
    }
    if split not in split_candidates:
        raise ValueError(f"Unsupported BovText split: {split}")
    for name in split_candidates[split]:
        candidate = bov_root / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not find BovText split {split!r} under {bov_root}")


def iter_bovtext_annotation_files(bov_root, split):
    split_root = resolve_bovtext_split_root(bov_root, split)
    ann_root = split_root / "Annotation"
    if not ann_root.exists():
        raise FileNotFoundError(f"Missing BovText annotations directory: {ann_root}")
    return split_root, ann_root, sorted(ann_root.glob("*/*.json"))


def build_bovtext_charset_from_texts(text_groups):
    chars = list(DEFAULT_CHARSET)
    seen = set(chars)
    for texts in text_groups:
        for text in texts:
            for char in text:
                if char not in seen:
                    seen.add(char)
                    chars.append(char)
    return chars


def normalize_bovtext_text(text):
    return " ".join(text.strip().lower().split())


def analyze_bovtext_frame(raw_instances):
    valid_items = []
    valid_texts = []
    unique_chars = set()
    unique_texts = set()
    ignored = 0
    invalid = 0

    for obj in raw_instances:
        text = obj.get("transcription", "")
        if text == "###":
            ignored += 1
            continue
        raw_points = obj.get("points", [])
        if len(raw_points) < 6 or len(raw_points) % 2:
            invalid += 1
            continue
        try:
            [float(value) for value in raw_points]
        except (TypeError, ValueError):
            invalid += 1
            continue
        valid_items.append(obj)
        valid_texts.append(text)
        unique_texts.add(text)
        unique_chars.update(text)

    if not valid_items:
        return None, ignored, invalid

    signature = tuple(sorted({
        normalized for normalized in (normalize_bovtext_text(text) for text in unique_texts)
        if normalized
    }))
    score = 2 * len(valid_items) + len(unique_chars) + len(unique_texts)
    return {
        "raw_instances": valid_items,
        "texts": sorted(unique_texts),
        "signature": signature,
        "score": score,
    }, ignored, invalid


def select_bovtext_bucket_candidate(bucket, selected_signatures):
    center = (bucket[0]["frame_id"] + bucket[-1]["frame_id"]) / 2.0

    def rank(item):
        is_duplicate = 1 if item["signature"] and item["signature"] in selected_signatures else 0
        return (is_duplicate, -item["score"], abs(item["frame_id"] - center), item["frame_id"])

    return min(bucket, key=rank)


def select_bovtext_frames(candidates, quota):
    candidates = sorted(candidates, key=lambda item: item["frame_id"])
    if quota <= 0 or not candidates:
        return []
    if len(candidates) <= quota:
        return candidates
    if quota == 1:
        return [select_bovtext_bucket_candidate(candidates, set())]

    selected = [candidates[0]]
    if candidates[-1]["frame_id"] != candidates[0]["frame_id"]:
        selected.append(candidates[-1])
    selected_ids = {item["frame_id"] for item in selected}
    selected_signatures = {item["signature"] for item in selected if item["signature"]}

    remaining = [item for item in candidates if item["frame_id"] not in selected_ids]
    remaining_slots = min(quota - len(selected), len(remaining))
    if remaining_slots <= 0:
        return sorted(selected, key=lambda item: item["frame_id"])

    if len(remaining) <= remaining_slots:
        selected.extend(remaining)
        return sorted(selected, key=lambda item: item["frame_id"])

    buckets = [[] for _ in range(remaining_slots)]
    for idx, item in enumerate(remaining):
        bucket_idx = min(remaining_slots - 1, idx * remaining_slots // len(remaining))
        buckets[bucket_idx].append(item)

    for bucket in buckets:
        if not bucket:
            continue
        best = select_bovtext_bucket_candidate(bucket, selected_signatures)
        selected.append(best)
        if best["signature"]:
            selected_signatures.add(best["signature"])

    return sorted(selected, key=lambda item: item["frame_id"])


def parse_bovtext_instances(raw_instances, width, height, char_to_id, null_id):
    instances = []
    ignored = 0
    invalid = 0
    for obj in raw_instances:
        text = obj.get("transcription", "")
        if text == "###":
            ignored += 1
            continue
        raw_points = obj.get("points", [])
        if len(raw_points) < 6 or len(raw_points) % 2:
            invalid += 1
            continue
        try:
            points = [[float(raw_points[i]), float(raw_points[i + 1])] for i in range(0, len(raw_points), 2)]
        except (TypeError, ValueError):
            invalid += 1
            continue
        points = clamp_points(points, width, height)
        bbox = bbox_from_points(points)
        if bbox[2] <= 1 or bbox[3] <= 1:
            invalid += 1
            continue
        instances.append({
            "bbox": bbox,
            "area": max(polygon_area(points), bbox[2] * bbox[3]),
            "segmentation": [[coord for point in points for coord in point]],
            "bezier_pts": quad_bezier_from_points(points, bbox),
            "rec": encode_text_with_charset(text, char_to_id, null_id),
        })
    return instances, ignored, invalid


def prepare_bovtext(
    root,
    bov_src=None,
    bov_out=None,
    force_frames=False,
    train_frames_per_video=12,
    test_frames_per_video=4,
):
    import cv2

    split_limits = {"train": train_frames_per_video, "test": test_frames_per_video}
    bov_src_root = Path(bov_src) if bov_src is not None else root / "bovtext2"
    bov_out_root = Path(bov_out) if bov_out is not None else bov_src_root
    ann_dir = bov_out_root / "annotations"
    frames_root = bov_out_root / "frames"
    ann_dir.mkdir(parents=True, exist_ok=True)
    frames_root.mkdir(parents=True, exist_ok=True)

    summaries = []
    for split in ["train", "test"]:
        split_summary = {
            "split": split,
            "frames_per_video_limit": split_limits[split],
            "videos": 0,
            "video_frames": 0,
            "annotation_frame_keys": 0,
            "effective_frame_keys": 0,
            "written_images": 0,
            "written_annotations": 0,
            "selected_images": 0,
            "selected_annotations": 0,
            "ignored_transcriptions": 0,
            "invalid_annotations": 0,
            "skipped_empty_frames": 0,
            "skipped_empty_videos": 0,
            "missing_video_frames": 0,
            "selected_unique_chars": [],
            "selected_unique_char_count": 0,
            "selected_videos": 0,
            "selected_frames_per_video": {},
            "failed_videos": [],
        }
        split_records = []

        split_src_root, ann_root, ann_paths = iter_bovtext_annotation_files(bov_src_root, split)
        for ann_path in ann_paths:
            rel_ann = ann_path.relative_to(ann_root)
            video_path = split_src_root / "Video" / rel_ann.with_suffix(".mp4")
            split_summary["videos"] += 1
            if not video_path.exists():
                split_summary["failed_videos"].append(str(video_path))
                continue

            data = json.loads(ann_path.read_text(encoding="utf-8"))
            frame_items = {int(frame_id): data[frame_id] for frame_id in data}
            split_summary["annotation_frame_keys"] += len(frame_items)
            candidates = []
            for frame_id in sorted(frame_items):
                frame_meta, ignored, invalid = analyze_bovtext_frame(frame_items[frame_id])
                split_summary["ignored_transcriptions"] += ignored
                split_summary["invalid_annotations"] += invalid
                if frame_meta is None:
                    split_summary["skipped_empty_frames"] += 1
                    continue
                split_summary["effective_frame_keys"] += 1
                candidates.append({
                    "frame_id": frame_id,
                    "raw_instances": frame_meta["raw_instances"],
                    "texts": frame_meta["texts"],
                    "signature": frame_meta["signature"],
                    "score": frame_meta["score"],
                })

            selected = select_bovtext_frames(candidates, split_limits[split])
            if not selected:
                split_summary["skipped_empty_videos"] += 1
                continue

            split_summary["selected_videos"] += 1
            selected_name = str(rel_ann.with_suffix(""))
            split_summary["selected_frames_per_video"][selected_name] = len(selected)
            split_records.append({
                "rel_ann": rel_ann,
                "video_path": video_path,
                "selected": selected,
            })

        split_summary["selected_unique_chars"] = sorted({
            char
            for record in split_records
            for frame in record["selected"]
            for text in frame["texts"]
            for char in text
        })
        split_summary["selected_unique_char_count"] = len(split_summary["selected_unique_chars"])
        split_summary["selected_images"] = sum(len(record["selected"]) for record in split_records)
        summaries.append({"summary": split_summary, "records": split_records})

    chars = build_bovtext_charset_from_texts(
        frame["texts"]
        for split_data in summaries
        for record in split_data["records"]
        for frame in record["selected"]
    )
    char_to_id = build_char_to_id(chars)
    null_id = len(chars)
    charset_path = ann_dir / "charset.json"
    save_character_dict(charset_path, chars)

    outputs = []
    final_summaries = []
    for split_data in summaries:
        split_summary = split_data["summary"]
        split_records = split_data["records"]
        split = split_summary["split"]
        split_frame_root = frames_root / split
        if split_frame_root.exists():
            shutil.rmtree(split_frame_root)
        split_frame_root.mkdir(parents=True, exist_ok=True)

        coco = coco_template()
        image_id = 1
        ann_id = 1
        for record in split_records:
            cap = cv2.VideoCapture(str(record["video_path"]))
            if not cap.isOpened():
                split_summary["failed_videos"].append(str(record["video_path"]))
                continue
            meta_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            meta_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            split_summary["video_frames"] += frame_count

            out_video_dir = split_frame_root / record["rel_ann"].parent / record["rel_ann"].stem
            out_video_dir.mkdir(parents=True, exist_ok=True)
            for frame_meta in record["selected"]:
                frame_id = frame_meta["frame_id"]
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id - 1)
                ok, frame = cap.read()
                if not ok:
                    split_summary["missing_video_frames"] += 1
                    continue

                height, width = frame.shape[:2]
                width = width or meta_width
                height = height or meta_height
                instances, _, _ = parse_bovtext_instances(
                    frame_meta["raw_instances"], width, height, char_to_id, null_id
                )
                if not instances:
                    split_summary["missing_video_frames"] += 1
                    continue

                out_name = f"{frame_id:06d}.jpg"
                out_path = out_video_dir / out_name
                if force_frames or not out_path.exists():
                    cv2.imwrite(str(out_path), frame)
                file_name = str(out_path.relative_to(split_frame_root))
                coco["images"].append({
                    "id": image_id,
                    "file_name": file_name,
                    "width": width,
                    "height": height,
                })
                for instance in instances:
                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": image_id,
                        "category_id": 1,
                        "bbox": instance["bbox"],
                        "area": instance["area"],
                        "iscrowd": 0,
                        "segmentation": instance["segmentation"],
                        "bezier_pts": instance["bezier_pts"],
                        "rec": instance["rec"],
                    })
                    ann_id += 1
                image_id += 1
            cap.release()

        out_path = ann_dir / f"{split}.json"
        out_path.write_text(json.dumps(coco, ensure_ascii=False))
        split_summary["written_images"] = len(coco["images"])
        split_summary["written_annotations"] = len(coco["annotations"])
        split_summary["selected_images"] = len(coco["images"])
        split_summary["selected_annotations"] = len(coco["annotations"])
        final_summaries.append(split_summary)
        outputs.append((split, out_path, len(coco["images"]), len(coco["annotations"])))

    summary_path = ann_dir / "prepare_bovtext_summary.json"
    summary_path.write_text(json.dumps({
        "source_root": str(bov_src_root),
        "output_root": str(bov_out_root),
        "charset_path": str(charset_path),
        "charset_size": len(chars),
        "null_id": null_id,
        "train_frames_per_video": train_frames_per_video,
        "test_frames_per_video": test_frames_per_video,
        "splits": final_summaries,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return outputs, charset_path, summary_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data", type=Path)
    parser.add_argument("--skip-ctw", action="store_true")
    parser.add_argument("--skip-vtd", action="store_true")
    parser.add_argument("--skip-bovtext", action="store_true")
    parser.add_argument("--only-bovtext", action="store_true")
    parser.add_argument(
        "--bovtext-src",
        default=None,
        type=Path,
        help="Raw BovText source root. Defaults to <data-root>/bovtext2.",
    )
    parser.add_argument(
        "--bovtext-out",
        default=None,
        type=Path,
        help="Prepared BovText output root. Defaults to the BovText source root.",
    )
    parser.add_argument("--force-bovtext-frames", action="store_true")
    parser.add_argument("--bovtext-train-frames-per-video", type=int, default=12)
    parser.add_argument("--bovtext-test-frames-per-video", type=int, default=4)
    args = parser.parse_args()

    if not args.only_bovtext and not args.skip_ctw:
        for split, path, image_count, ann_count in prepare_ctw(args.data_root):
            print(f"ctw1500 {split}: {image_count} images, {ann_count} annotations -> {path}")
    if not args.only_bovtext and not args.skip_vtd:
        for split, path, image_count, ann_count in prepare_vtd(args.data_root):
            print(f"vtd368k {split}: {image_count} images, {ann_count} annotations -> {path}")
    if not args.skip_bovtext:
        outputs, charset_path, summary_path = prepare_bovtext(
            args.data_root,
            bov_src=args.bovtext_src,
            bov_out=args.bovtext_out,
            force_frames=args.force_bovtext_frames,
            train_frames_per_video=args.bovtext_train_frames_per_video,
            test_frames_per_video=args.bovtext_test_frames_per_video,
        )
        bov_label = str(args.bovtext_out or args.bovtext_src or args.data_root / "bovtext2")
        for split, path, image_count, ann_count in outputs:
            print(f"bovtext {split}: {image_count} images, {ann_count} annotations -> {path}")
        print(f"bovtext root -> {bov_label}")
        print(f"bovtext charset -> {charset_path}")
        print(f"bovtext summary -> {summary_path}")


if __name__ == "__main__":
    main()
