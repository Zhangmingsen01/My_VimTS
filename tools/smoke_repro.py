#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datasets import build_dataset
from main import (
    adapt_state_dict_to_model,
    build_model_main,
    configure_character_dictionary,
    get_args_parser,
    get_model_state_from_checkpoint,
)
from util.misc import collate_fn
from util.slconfig import SLConfig
import util.misc as utils


def build_args(cli_args):
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    argv = [
            "-c",
            cli_args.config,
            "--coco_path",
            cli_args.coco_path,
            "--output_dir",
            cli_args.output_dir,
            "--train_dataset",
            cli_args.train_dataset,
            "--val_dataset",
            cli_args.dataset,
            "--resume",
            cli_args.checkpoint,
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
    args.debug = True
    return args


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/VimTS/VimTS_multi_finetune.py")
    parser.add_argument("--coco-path", default="data")
    parser.add_argument("--checkpoint", default="multi_checkpoint.pth")
    parser.add_argument("--dataset", default="totaltext_val")
    parser.add_argument("--train-dataset", default="totaltext_train")
    parser.add_argument("--output-dir", default="logs/repro_smoke")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--character-dict-path", default=None)
    cli_args = parser.parse_args()

    args = build_args(cli_args)
    device = torch.device(args.device)
    model, _, postprocessors = build_model_main(args)
    checkpoint = torch.load(args.resume, map_location="cpu")
    state_dict = utils.clean_state_dict(get_model_state_from_checkpoint(checkpoint))
    state_dict, report = adapt_state_dict_to_model(state_dict, model)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    dataset = build_dataset("val", args)
    sample, target = dataset[0]
    samples, targets = collate_fn([(sample, target)])
    samples = samples.to(device)
    targets = [
        {key: value.to(device) if hasattr(value, "to") else value for key, value in target.items()}
        for target in targets
    ]

    outputs = model(samples, targets) if args.use_dn else model(samples)
    orig_target_sizes = torch.stack([target["orig_size"] for target in targets], dim=0)
    results = postprocessors["bbox"](outputs, orig_target_sizes)
    result = results[0]
    print(
        f"smoke ok dataset={cli_args.dataset} "
        f"logits={tuple(outputs['pred_logits'].shape)} "
        f"boxes={tuple(outputs['pred_boxes'].shape)} "
        f"rec={tuple(outputs['pred_rec'].shape)} "
        f"post_boxes={tuple(result['boxes'].shape)} "
        f"adapted={len(report['adapted_shapes'])}"
    )


if __name__ == "__main__":
    main()
