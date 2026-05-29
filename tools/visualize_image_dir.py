#!/usr/bin/env python3
import argparse
import html
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from util.charset import DEFAULT_CHARSET, load_character_dict
from visualize_first50 import CJK_FONT_SAMPLE, build_args, load_model, make_transform, run_dataset


def count_images(image_dir):
    return len(sorted(Path(image_dir).rglob("*.jpg")))


def write_index(output_dir, dataset_name, results, meta):
    output_dir = Path(output_dir)
    rows = []
    for item in results:
        rel = Path(item["visualization"]).relative_to(output_dir)
        rows.append(
            "<figure>"
            f'<a href="{html.escape(str(rel))}"><img src="{html.escape(str(rel))}" /></a>'
            f'<figcaption>{html.escape(item["image_rel_path"])} - '
            f'{len(item["instances"])} detections</figcaption>'
            "</figure>"
        )

    page_template = """<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>{title}</title>
  <style>
    body {{ font-family: "Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei", "SimHei", Arial, sans-serif; margin: 24px; background: #f7f7f7; color: #111; }}
    h1 {{ margin: 0 0 10px; }}
    .meta {{ margin: 0 0 18px; color: #444; font-size: 13px; line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); gap: 14px; }}
    figure {{ margin: 0; padding: 8px; background: white; border: 1px solid #ddd; }}
    img {{ width: 100%; height: 180px; object-fit: contain; background: #222; display: block; }}
    figcaption {{ font-size: 12px; margin-top: 6px; word-break: break-all; }}
  </style>
</head>
<body>
  <h1>{title}</h1>
  <div class="meta">
    Checkpoint: {checkpoint}<br />
    Image dir: {image_dir}<br />
    Images: {image_count}, score threshold: {threshold}
  </div>
  <div class="grid">
    {content}
  </div>
</body>
</html>
"""
    page = page_template.format(
        title=html.escape(dataset_name),
        checkpoint=html.escape(str(meta["checkpoint"])),
        image_dir=html.escape(str(meta["image_dir"])),
        image_count=meta["image_count"],
        threshold=meta["score_threshold"],
        content="\n".join(rows),
    )
    (output_dir / "index.html").write_text(page)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/VimTS/VimTS_multi_finetune.py")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--dataset-name", default="bovtext_full2_test")
    parser.add_argument("--limit", type=int, default=0, help="0 means all jpg images")
    parser.add_argument("--score-threshold", type=float, default=0.4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--character-dict-path", default=None)
    parser.add_argument("--font-path", default=None)
    parser.add_argument("--allow-missing-cjk-font", action="store_true")
    cli_args = parser.parse_args()

    if cli_args.limit < 0:
        raise ValueError("--limit must be non-negative")

    image_dir = Path(cli_args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")

    output_dir = Path(cli_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    args = build_args(cli_args)
    model, postprocessors, device = load_model(args)
    transform = make_transform(args)
    labels = (
        load_character_dict(cli_args.character_dict_path)
        if cli_args.character_dict_path
        else list(DEFAULT_CHARSET)
    )

    total = count_images(image_dir)
    limit = total if cli_args.limit == 0 else min(cli_args.limit, total)
    results = run_dataset(
        cli_args.dataset_name,
        image_dir,
        output_dir,
        limit,
        model,
        postprocessors,
        transform,
        device,
        cli_args.score_threshold,
        labels,
        font_path=cli_args.font_path,
        required_font_text=None if cli_args.allow_missing_cjk_font else CJK_FONT_SAMPLE,
    )

    meta = {
        "checkpoint": str(cli_args.checkpoint),
        "image_dir": str(image_dir),
        "image_count": len(results),
        "available_images": total,
        "score_threshold": cli_args.score_threshold,
        "character_dict_path": cli_args.character_dict_path,
        "font_path": cli_args.font_path,
    }
    with (output_dir / "predictions.json").open("w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=2, ensure_ascii=False)
    write_index(output_dir, cli_args.dataset_name, results, meta)

    print(f"Saved {len(results)} visualizations to {output_dir}")
    print(f"Open {output_dir / 'index.html'} to browse results")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
