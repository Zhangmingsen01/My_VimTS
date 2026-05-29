# VimTS Local Ops Guide

## 项目来源与复现说明

本仓库基于原始 VimTS 项目进行论文复现与 BovText 数据训练流程适配。VimTS 原始论文、核心方法、模型设计和基础代码归原作者所有。

- 原始项目：<https://github.com/Yuliang-Liu/VimTS>
- 原始论文：[VimTS: A Unified Video and Image Text Spotter for Enhancing the Cross-domain Generalization](https://arxiv.org/abs/2404.19652)
- 原始作者：Yuliang Liu, Mingxin Huang, Hao Yan, Linger Deng, Weijia Wu, Hao Lu, Chunhua Shen, Lianwen Jin, Xiang Bai
- 本仓库维护者：Zhangmingsen01，用于复现、实验整理和 BovText 数据适配

本仓库相对于原始 VimTS 主要补充和整理了以下内容：

- 中文字符集扩展
- BovText 数据适配与训练入口整理
- 视频帧抽取流程
- Bezier 文本框标注转换为训练所需格式
- 本地数据准备、训练、继续训练、监控与停止命令整理

本仓库不上传训练数据集、模型权重、训练日志和实验结果目录。如需引用 VimTS 方法或论文结果，请优先引用原始论文和原始项目。

原始项目介绍、论文信息和通用安装说明见 [readme.md](readme.md)。

这个文件只整理当前这套本地数据准备、训练、继续训练、监控与停止命令。

## Environment

```bash
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
```

## Current Script Defaults

当前脚本已经改成以下默认行为：

- `scripts/prepare_bovtext_full.sh`
  - 默认源目录：`data/bovtext2`
  - 默认输出目录：`data/bovtext_full2`
  - 默认抽帧上限：`Train=12`、`Test=4`
- `scripts/train_bovtext_full.sh`
  - 默认数据根：`data/bovtext_full2`
  - 默认训练轮数：`5`
  - 默认每个 epoch 保存一次：`SAVE_CHECKPOINT_INTERVAL=1`
  - 默认 `TRAIN_DATASET_REPEAT_FACTORS=1:1:1`
- `scripts/train_bovtext_full_multinode.sh`
  - 与单卡脚本同样默认使用 `data/bovtext_full2`
  - 默认 `TRAIN_DATASET_REPEAT_FACTORS=1:1:1`

## Dataset Preparation

### 1. 默认生成 `bovtext_full2`

```bash
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
./scripts/prepare_bovtext_full.sh
```

### 2. 从 `bovtext3` 生成 `bovtext_full3`

这套命令使用较保守的抽帧预算，适合把输出控制在约 `5G` 内。

```bash
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
TRAIN_FRAMES_PER_VIDEO=7 TEST_FRAMES_PER_VIDEO=3 \
./scripts/prepare_bovtext_full.sh \
  /mnt/ShareDB_6TB/zhangmingsen2025/VimTS/data/bovtext3 \
  /mnt/ShareDB_6TB/zhangmingsen2025/VimTS/data/bovtext_full3
```

### 3. 从 `bovtext3` 生成 `bovtext_full`

这套命令使用你要求的抽帧预算：`Train=12`、`Test=4`。

```bash
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
TRAIN_FRAMES_PER_VIDEO=12 TEST_FRAMES_PER_VIDEO=4 \
./scripts/prepare_bovtext_full.sh \
  /mnt/ShareDB_6TB/zhangmingsen2025/VimTS/data/bovtext3 \
  /mnt/ShareDB_6TB/zhangmingsen2025/VimTS/data/bovtext_full
```

### 4. 检查生成结果

```bash
du -sh data/bovtext_full2 data/bovtext_full3 data/bovtext_full
```

```bash
python - <<'PY'
import json
from pathlib import Path
for name in ["bovtext_full2", "bovtext_full3", "bovtext_full"]:
    root = Path("data") / name / "annotations"
    if not root.exists():
        print(name, "missing")
        continue
    print("\nDATASET", name)
    for split in ["train", "test"]:
        data = json.loads((root / f"{split}.json").read_text())
        print(split, "images", len(data["images"]), "annotations", len(data["annotations"]))
    summary = json.loads((root / "prepare_bovtext_summary.json").read_text())
    for split in summary["splits"]:
        print("summary", split["split"], "written_images", split["written_images"], "failed_videos", len(split.get("failed_videos", [])))
PY
```

## Training

### 1. 单卡训练 `bovtext_full2`

```bash
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
CUDA_VISIBLE_DEVICES=0 EPOCHS=5 SAVE_CHECKPOINT_INTERVAL=1 \
./scripts/train_bovtext_full.sh \
  logs/train_bovtext_full_1gpu_bovtext_full2_5epoch \
  logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth \
  data/bovtext_full2/annotations/charset.json
```

如果想临时改数据集重复权重，例如改回 `1:1:2`：

```bash
TRAIN_DATASET_REPEAT_FACTORS=1:1:2 CUDA_VISIBLE_DEVICES=0 EPOCHS=5 SAVE_CHECKPOINT_INTERVAL=1 \
./scripts/train_bovtext_full.sh \
  logs/train_bovtext_full_1gpu_bovtext_full2_5epoch_r112 \
  logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth \
  data/bovtext_full2/annotations/charset.json
```

### 2. 双卡训练 `bovtext_full2`

两张卡对应的 SSH 入口：

- `ssh -p 30967 root@172.18.129.65`
- `ssh -p 29396 root@172.18.129.65`

推荐开两个终端分别运行。

#### Terminal A: rank 1

```bash
ssh -p 29396 root@172.18.129.65
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
export NODE_RANK=1
export WORLD_SIZE=2
export MASTER_ADDR=172.18.129.65
export MASTER_PORT=29567
export CUDA_VISIBLE_DEVICES=0
export EPOCHS=5
export SAVE_CHECKPOINT_INTERVAL=1
export BOVTEXT_ROOT=data/bovtext_full2
export TRAIN_DATASET_REPEAT_FACTORS=1:1:1
./scripts/train_bovtext_full_multinode.sh \
  logs/train_bovtext_full_2gpu_bovtext_full2_5epoch \
  logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth \
  data/bovtext_full2/annotations/charset.json
```

#### Terminal B: rank 0

```bash
ssh -p 30967 root@172.18.129.65
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
export NODE_RANK=0
export WORLD_SIZE=2
export MASTER_ADDR=172.18.129.65
export MASTER_PORT=29567
export CUDA_VISIBLE_DEVICES=0
export EPOCHS=5
export SAVE_CHECKPOINT_INTERVAL=1
export BOVTEXT_ROOT=data/bovtext_full2
export TRAIN_DATASET_REPEAT_FACTORS=1:1:1
./scripts/train_bovtext_full_multinode.sh \
  logs/train_bovtext_full_2gpu_bovtext_full2_5epoch \
  logs/train_existing_totaltext_ctw1500_1gpu_20260428/checkpoint.pth \
  data/bovtext_full2/annotations/charset.json
```

### 3. 从 `bovtext_full2` 继续在 `bovtext_full3` 上训练

说明：

- 这是“加载旧 checkpoint 作为初始权重继续训练”
- 不是严格的 optimizer 状态断点续训
- 原因是 `bovtext_full3` 的字符表大小和 `bovtext_full2` 不同

当前使用的继续训练入口：

```bash
ssh -p 29396 root@172.18.129.65
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
export NODE_RANK=1
export WORLD_SIZE=2
export MASTER_ADDR=172.18.129.65
export MASTER_PORT=29571
export CUDA_VISIBLE_DEVICES=0
export EPOCHS=5
export SAVE_CHECKPOINT_INTERVAL=1
export BOVTEXT_ROOT=data/bovtext_full3
export TRAIN_DATASET_REPEAT_FACTORS=1:1:1
./scripts/train_bovtext_full_multinode.sh \
  logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111 \
  logs/train_bovtext_full_2gpu_bovtext_full2_5epoch/checkpoint0004.pth \
  data/bovtext_full3/annotations/charset.json
```

```bash
ssh -p 30967 root@172.18.129.65
cd /mnt/ShareDB_6TB/zhangmingsen2025/VimTS
source /mnt/ShareDB_6TB/zms/miniconda3/bin/activate VimTS
export NODE_RANK=0
export WORLD_SIZE=2
export MASTER_ADDR=172.18.129.65
export MASTER_PORT=29571
export CUDA_VISIBLE_DEVICES=0
export EPOCHS=5
export SAVE_CHECKPOINT_INTERVAL=1
export BOVTEXT_ROOT=data/bovtext_full3
export TRAIN_DATASET_REPEAT_FACTORS=1:1:1
./scripts/train_bovtext_full_multinode.sh \
  logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111 \
  logs/train_bovtext_full_2gpu_bovtext_full2_5epoch/checkpoint0004.pth \
  data/bovtext_full3/annotations/charset.json
```

## Monitoring

### 1. 看训练进度

```bash
grep -n 'Epoch:' logs/train_bovtext_full_2gpu_bovtext_full2_5epoch/node0.out | tail -n 10
grep -n 'Epoch:' logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111/node0.out | tail -n 10
```

```bash
tail -f logs/train_bovtext_full_2gpu_bovtext_full2_5epoch/node0.out
tail -f logs/train_bovtext_full_2gpu_bovtext_full2_5epoch/node1.out
```

```bash
tail -f logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111/node0.out
tail -f logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111/node1.out
```

### 2. 看 checkpoint 是否保存

```bash
ls -lah logs/train_bovtext_full_2gpu_bovtext_full2_5epoch | grep checkpoint
ls -lah logs/train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111 | grep checkpoint
```

### 3. 看当前时间

```bash
date -u '+%Y-%m-%d %H:%M:%S UTC'
```

## Stop Commands

### 1. 停止 `bovtext3 -> bovtext_full` 转换

```bash
pkill -f '/mnt/ShareDB_6TB/zhangmingsen2025/VimTS/data/bovtext3.*bovtext_full'
```

### 2. 停止 `bovtext_full2` 双卡训练

```bash
ssh -p 30967 root@172.18.129.65 "pkill -f 'train_bovtext_full_2gpu_bovtext_full2_5epoch' || true"
ssh -p 29396 root@172.18.129.65 "pkill -f 'train_bovtext_full_2gpu_bovtext_full2_5epoch' || true"
```

### 3. 停止 `bovtext_full3` 双卡训练

```bash
ssh -p 30967 root@172.18.129.65 "pkill -f 'train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111' || true"
ssh -p 29396 root@172.18.129.65 "pkill -f 'train_bovtext_full_2gpu_bovtext_full3_from_ckpt0004_5epoch_r111' || true"
```

## Notes

- `bovtext_full2` 当前是精简版训练集，`train=1116` 张、`test=384` 张。
- `bovtext_full3` 当前是较大版训练集，`train=10722` 张、`test=1436` 张。
- 数据转换主要吃 CPU 和磁盘 I/O，不吃 GPU，但和训练同时跑时会增加共享存储压力。
- 双卡训练中只要任意一个 rank 挂掉，整次训练通常都会失败。
- 如果服务器 SSH 断开，但训练是后台进程或已经在远端会话里独立运行，通常不会影响训练继续执行。
