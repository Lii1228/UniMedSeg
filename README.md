# UniMedSeg

[![arXiv:2607.12896](https://img.shields.io/badge/arXiv-2607.12896-b31b1b.svg)](https://arxiv.org/pdf/2607.12896)

This repository contains the official code for [our UniMedSeg paper](https://arxiv.org/pdf/2607.12896).

UniMedSeg supports visual in-context learning (ICL), interactive segmentation, and text-guided segmentation of medical images. UniMedSeg-S and UniMedSeg-L share the same training and evaluation scripts.

## Setup

Use Linux, Python 3.8, and PyTorch 2.0.1 with CUDA. Install the dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
```

Download a checkpoint and place it in `UniMedSeg/checkpoints/`. [UniMedSeg-S weights](https://github.com/Lii1228/UniMedSeg/releases/download/s-l-weights-v1/UniMedSeg-S.ckpt) · [UniMedSeg-L weights](https://github.com/Lii1228/UniMedSeg/releases/download/s-l-weights-v1/UniMedSeg-L.ckpt)

The sample text prompts use BiomedBERT embeddings cached in the repository. [Download BiomedBERT files](https://drive.google.com/drive/folders/1uvEDbAupGgjnFBCjHBD6Fgs1oXtvM2vJ)

## Evaluation

Choose the script for your segmentation task and run it from the repository root.

| Segmentation task | Evaluation script |
| --- | --- |
| Visual in-context learning on 3D volumes | `eval_script/eval_ICL.py` |
| Visual in-context learning on 2D slices | `eval_script/eval_ICL_2D.py` |
| Interactive segmentation with point or box prompts | `eval_script/eval_interactive.py` |
| Text-guided segmentation with anatomical names | `eval_script/eval_text.py` |

For the paper’s ICL benchmark, cohort selection and 3D support sampling used seed `20261017`. The 2D slice schedule used `20261018`. [Fixed evaluation splits and draws](https://github.com/Lii1228/UniMedSeg/blob/main/splits/icl_draws.json.gz)

For example, run the 3D ICL sample with UniMedSeg-S.

```bash
python eval_script/eval_ICL.py --checkpoint_path UniMedSeg/checkpoints/UniMedSeg-S.ckpt
```

## Training

Run a short training and validation pass on one GPU using the bundled liver cases.

```bash
bash run_training.sh --variant S --init UniMedSeg/checkpoints/UniMedSeg-S.ckpt \
    --data_dir . --task_config Liver/Liver.json --context_size 1 \
    --train_gpus 0 --workers 0 --grad_checkpointing_base 1 \
    --max_epochs 1 --limit_train_batches 1 --limit_val_batches 1
```

### Full training on your data

Prepare aligned 128 × 128 × 128 images and masks in nnU-Net v2 format. Set `DATA_ROOT` to the directory containing your datasets and list the training tasks in `train_script/train.json`. [Dataset format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md) · [Example task configuration](https://github.com/Lii1228/UniMedSeg/blob/main/train_script/train.json)

The following command trains UniMedSeg-S on eight GPUs using 3D visual prompts and the released S weights. The training seed defaults to `0`. For UniMedSeg-L, set `--variant L` and point `BASE_WEIGHTS` to `UniMedSeg-L.ckpt`.

```bash
DATA_ROOT=/path/to/nnunet_datasets
BASE_WEIGHTS=UniMedSeg/checkpoints/UniMedSeg-S.ckpt

python -m train_script.train \
    --variant S --init "${BASE_WEIGHTS}" \
    --data_dir "${DATA_ROOT}" --task_config train_script/train.json \
    --train_gpus '(0,1,2,3,4,5,6,7)' --seed 0 --max_epochs 1000 \
    --precision 32 --validation_first 0 --workers 8 --loss_seg dice_sigmoid \
    --lr 0.001 --lr_decline_patience 120 --skip_resize True --len_divid 50 \
    --context_size 3 --gin_prob 0.05 --grad_checkpointing_base 0 \
    --grad_checkpointing 1 --batch_size 1 --prob_2d 0.35 --num_slices 1 \
    --prob_a 1 --prob_c 0 --prob_ac 0 --prob_text 0 --prob_at 0 \
    --prob_ct 0 --prob_act 0 --flip_prob 0 --sobel_prob 0
```

To train S from scratch with the same settings, use the launcher defaults and the same `DATA_ROOT`.

```bash
python -m train_script.train --variant S --data_dir "${DATA_ROOT}" \
    --task_config train_script/train.json --train_gpus '(0,1,2,3,4,5,6,7)' \
    --seed 0 --max_epochs 1000
```

To resume an interrupted run, use its `last.ckpt` from `runs/UniMedSeg-S/version_*/checkpoints/`. Keep the original training settings. `--max_epochs` sets the total epoch count across both runs.

```bash
python -m train_script.train --variant S --data_dir "${DATA_ROOT}" \
    --task_config train_script/train.json --train_gpus '(0,1,2,3,4,5,6,7)' \
    --seed 0 --max_epochs 1000 --resume /path/to/last.ckpt
```

## Sample data credits

The liver examples come from Jun Ma’s FLARE22 release (CC BY 4.0). The Medical Segmentation Decathlon CT images are shared under CC BY-SA 4.0. FLARE22 specifies research use for the AbdomenCT-1K liver annotations. The images and masks were resampled and renamed. [FLARE22](https://doi.org/10.5281/zenodo.7860267) · [Source CT data](https://arxiv.org/abs/1902.09063) · [Organ annotations](https://ieeexplore.ieee.org/document/9497733) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
