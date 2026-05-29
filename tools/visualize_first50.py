#!/usr/bin/env python3
import argparse
import html
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTCollection, TTFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import datasets.transforms as T
from main import (
    adapt_state_dict_to_model,
    build_model_main,
    configure_character_dictionary,
    get_args_parser,
    get_model_state_from_checkpoint,
)
from util.slconfig import SLConfig
from util.charset import DEFAULT_CHARSET, load_character_dict
import util.misc as utils

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/opentype/noto/NotoSansSC-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/opentype/adobe-source-han-sans/SourceHanSansCN-Regular.otf",
    "/usr/share/fonts/opentype/source-han-sans/SourceHanSansSC-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "/usr/share/fonts/truetype/arphic/ukai.ttc",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/simsun.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]
CJK_FONT_SAMPLE = "中文测试汉字"


def decode_recognition(rec, labels):
    chars = []
    for c in rec.tolist():
        c = int(c)
        if 0 <= c < len(labels):
            chars.append(labels[c])
    return "".join(chars).strip()


def build_args(cli_args):
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    argv = [
            "-c",
            cli_args.config,
            "--coco_path",
            "data",
            "--output_dir",
            str(cli_args.output_dir),
            "--train_dataset",
            "totaltext_train",
            "--val_dataset",
            "totaltext_val",
            "--resume",
            str(cli_args.checkpoint),
            "--device",
            cli_args.device,
            "--num_workers",
            "0",
    ]
    if cli_args.character_dict_path:
        argv.extend(["--character_dict_path", cli_args.character_dict_path])
    args = parser.parse_args(argv)
    cfg = SLConfig.fromfile(args.config_file)
    cfg_dict = cfg._cfg_dict.to_dict()
    for key, value in cfg_dict.items():
        if hasattr(args, key):
            raise ValueError(f"Config key conflicts with parser arg: {key}")
        setattr(args, key, value)
    configure_character_dictionary(args)
    args.use_ema = getattr(args, "use_ema", False)
    args.debug = False
    return args


def load_model(args):
    device = torch.device(args.device)
    model, _, postprocessors = build_model_main(args)
    checkpoint = torch.load(args.resume, map_location="cpu")
    state_dict = utils.clean_state_dict(get_model_state_from_checkpoint(checkpoint))
    state_dict, _ = adapt_state_dict_to_model(state_dict, model)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, postprocessors, device


def make_transform(args):
    return T.Compose(
        [
            T.RandomResize([args.min_size_test], max_size=args.max_size_test),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )


@lru_cache(maxsize=64)
def font_supports_text(font_path, text):
    codepoints = {ord(ch) for ch in text if not ch.isspace()}
    if not codepoints:
        return True

    def has_codepoints(font):
        cmap = set()
        for table in font["cmap"].tables:
            if table.isUnicode():
                cmap.update(table.cmap.keys())
        return codepoints.issubset(cmap)

    font_path = Path(font_path)
    try:
        if font_path.suffix.lower() in {".ttc", ".otc"}:
            collection = TTCollection(str(font_path), lazy=True)
            try:
                return any(has_codepoints(font) for font in collection.fonts)
            finally:
                for font in collection.fonts:
                    font.close()
        font = TTFont(str(font_path), lazy=True)
        try:
            return has_codepoints(font)
        finally:
            font.close()
    except Exception:
        return False


@lru_cache(maxsize=16)
def load_truetype_font(font_path, size):
    return ImageFont.truetype(str(font_path), size=size)


def iter_font_candidates(font_path=None):
    seen = set()
    for candidate in [font_path, os.environ.get("VIMTS_FONT_PATH"), *FONT_CANDIDATES]:
        if not candidate:
            continue
        candidate_path = Path(candidate)
        key = str(candidate_path)
        if key in seen:
            continue
        seen.add(key)
        yield candidate_path


def load_annotation_font(size=16, font_path=None, required_text=None):
    checked = []
    if font_path:
        font_path = Path(font_path)
        if not font_path.exists():
            raise FileNotFoundError(f"Font file not found: {font_path}")

    for candidate_path in iter_font_candidates(font_path):
        if candidate_path.exists():
            if required_text and not font_supports_text(candidate_path, required_text):
                checked.append(str(candidate_path))
                continue
            try:
                return load_truetype_font(candidate_path, size)
            except OSError:
                checked.append(str(candidate_path))
                continue
    if required_text:
        checked_text = "\n  ".join(checked) if checked else "none"
        raise RuntimeError(
            "No font with Chinese glyph coverage was found. Install or pass a CJK font "
            "with --font-path, or set VIMTS_FONT_PATH. Checked:\n  "
            f"{checked_text}"
        )
    return ImageFont.load_default()


def ensure_renderable_label(font, text):
    try:
        font.getbbox(text)
        return text
    except Exception:
        return text.encode("latin-1", "replace").decode("latin-1")


def draw_instances(image, instances, font_path=None, required_font_text=None):
    canvas = image.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = load_annotation_font(font_path=font_path, required_text=required_font_text)

    colors = [
        (239, 68, 68, 75),
        (34, 197, 94, 75),
        (59, 130, 246, 75),
        (245, 158, 11, 75),
        (168, 85, 247, 75),
    ]
    outline_colors = [(c[0], c[1], c[2], 230) for c in colors]

    for idx, inst in enumerate(instances):
        polygon = [(float(x), float(y)) for x, y in inst["polygon"]]
        if len(polygon) < 3:
            continue
        fill = colors[idx % len(colors)]
        outline = outline_colors[idx % len(outline_colors)]
        draw.polygon(polygon, fill=fill, outline=outline)
        draw.line(polygon + [polygon[0]], fill=outline, width=3)

        label = inst["text"] or "text"
        label = ensure_renderable_label(font, f"{label} {inst['score']:.2f}")
        x = max(0, min(p[0] for p in polygon))
        y = max(0, min(p[1] for p in polygon) - 14)
        text_bbox = draw.textbbox((x, y), label, font=font)
        pad = 2
        bg = (
            text_bbox[0] - pad,
            text_bbox[1] - pad,
            text_bbox[2] + pad,
            text_bbox[3] + pad,
        )
        draw.rectangle(bg, fill=(0, 0, 0, 180))
        draw.text((x, y), label, fill=(255, 255, 255, 255), font=font)

    return Image.alpha_composite(canvas, overlay).convert("RGB")


@torch.no_grad()
def infer_image(model, postprocessors, transform, device, image_path, threshold, character_labels):
    original = Image.open(image_path).convert("RGB")
    width, height = original.size
    image_tensor, _ = transform(original, None)
    outputs = model(image_tensor[None].to(device))
    target_sizes = torch.as_tensor([[height, width]], dtype=torch.float32, device=device)
    result = postprocessors["bbox"](outputs, target_sizes)[0]

    scores = result["scores"].detach().cpu()
    det_labels = result["labels"].detach().cpu()
    boxes = result["boxes"].detach().cpu()
    beziers = result["beziers"].detach().cpu()
    rec = result["rec"].detach().cpu()

    instances = []
    for score, label, box, bezier, rec_item in zip(scores, det_labels, boxes, beziers, rec):
        score_value = float(score)
        if score_value < threshold:
            continue
        polygon_arr = bezier.reshape(-1, 2).numpy()
        polygon_arr[:, 0] = np.clip(polygon_arr[:, 0], 0, width - 1)
        polygon_arr[:, 1] = np.clip(polygon_arr[:, 1], 0, height - 1)
        instances.append(
            {
                "score": score_value,
                "label": int(label),
                "text": decode_recognition(rec_item, character_labels),
                "box": [float(v) for v in box.tolist()],
                "polygon": [[float(x), float(y)] for x, y in polygon_arr.tolist()],
            }
        )
    instances.sort(key=lambda item: item["score"], reverse=True)
    return original, instances


def write_index(output_dir, all_results):
    rows = []
    for dataset_name, results in all_results.items():
        rows.append(f"<h2>{html.escape(dataset_name)}</h2>")
        rows.append('<div class="grid">')
        for item in results:
            rel = Path(item["visualization"]).relative_to(output_dir)
            rows.append(
                '<figure>'
                f'<a href="{html.escape(str(rel))}"><img src="{html.escape(str(rel))}" /></a>'
                f'<figcaption>{html.escape(item["image_rel_path"])} - {len(item["instances"])} detections</figcaption>'
                '</figure>'
            )
        rows.append("</div>")

    page_template = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>VimTS first-50 visualization</title>
  <style>
    body {{ font-family: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei", Arial, sans-serif; margin: 24px; background: #f7f7f7; color: #111; }}
    h1, h2 {{ margin: 0 0 16px; }}
    h2 {{ margin-top: 28px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }}
    figure {{ margin: 0; padding: 8px; background: white; border: 1px solid #ddd; }}
    img {{ width: 100%; height: 180px; object-fit: contain; background: #222; display: block; }}
    figcaption {{ font-size: 12px; margin-top: 6px; word-break: break-all; }}
  </style>
</head>
<body>
  <h1>VimTS first-50 visualization</h1>
  {content}
</body>
</html>
"""
    page = page_template.format(content="\n".join(rows))
    (output_dir / "index.html").write_text(page)


def run_dataset(
    dataset_name,
    image_dir,
    output_dir,
    limit,
    model,
    postprocessors,
    transform,
    device,
    threshold,
    labels,
    font_path=None,
    required_font_text=None,
):
    images = sorted(Path(image_dir).rglob("*.jpg"))[:limit]
    vis_dir = output_dir / dataset_name
    vis_dir.mkdir(parents=True, exist_ok=True)
    image_dir = Path(image_dir)

    results = []
    for idx, image_path in enumerate(images, 1):
        original, instances = infer_image(model, postprocessors, transform, device, image_path, threshold, labels)
        visualization = draw_instances(
            original,
            instances,
            font_path=font_path,
            required_font_text=required_font_text,
        )
        rel_image_path = image_path.relative_to(image_dir)
        out_path = (vis_dir / rel_image_path).with_suffix(".png")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        visualization.save(out_path)
        results.append(
            {
                "image_name": image_path.name,
                "image_rel_path": str(rel_image_path),
                "image_path": str(image_path),
                "visualization": str(out_path),
                "instances": instances,
            }
        )
        print(f"[{dataset_name}] {idx:03d}/{len(images):03d} {image_path.name}: {len(instances)} detections")
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/VimTS/VimTS_multi_finetune.py")
    parser.add_argument("--checkpoint", default="logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth")
    parser.add_argument("--ctw-dir", default="data/ctw1500/test_images")
    parser.add_argument("--totaltext-dir", default="data/totaltext/test_images")
    parser.add_argument("--bovtext-dir", default=None)
    parser.add_argument("--output-dir", default="logs/visualize_latest_first50")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--score-threshold", type=float, default=0.4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--character-dict-path", default=None)
    parser.add_argument("--font-path", default=None)
    cli_args = parser.parse_args()

    output_dir = Path(cli_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    args = build_args(cli_args)
    model, postprocessors, device = load_model(args)
    transform = make_transform(args)
    labels = load_character_dict(cli_args.character_dict_path) if cli_args.character_dict_path else list(DEFAULT_CHARSET)

    all_results = {
        "ctw1500_first50": run_dataset(
            "ctw1500_first50",
            cli_args.ctw_dir,
            output_dir,
            cli_args.limit,
            model,
            postprocessors,
            transform,
            device,
            cli_args.score_threshold,
            labels,
            font_path=cli_args.font_path,
        ),
        "totaltext_first50": run_dataset(
            "totaltext_first50",
            cli_args.totaltext_dir,
            output_dir,
            cli_args.limit,
            model,
            postprocessors,
            transform,
            device,
            cli_args.score_threshold,
            labels,
            font_path=cli_args.font_path,
        ),
    }
    if cli_args.bovtext_dir:
        all_results["my_bovtext_first50"] = run_dataset(
            "my_bovtext_first50",
            cli_args.bovtext_dir,
            output_dir,
            cli_args.limit,
            model,
            postprocessors,
            transform,
            device,
            cli_args.score_threshold,
            labels,
            font_path=cli_args.font_path,
        )

    with (output_dir / "predictions.json").open("w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    write_index(output_dir, all_results)
    print(f"Saved visualizations to {output_dir}")
    print(f"Open {output_dir / 'index.html'} to browse results")


if __name__ == "__main__":
    main()
