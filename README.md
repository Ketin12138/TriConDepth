# Leveraging Unlabeled Data via Semi-Supervised Contrastive Learning for Enhanced Monocular Depth Estimation

This repository contains the code implementation for the paper **"Leveraging Unlabeled Data via Semi-Supervised Contrastive Learning for Enhanced Monocular Depth Estimation".**

📄 **[Read the paper (Pattern Recognition, 2027 · Available online September 2026)](https://www.sciencedirect.com/science/article/pii/S0031320326019485)**

![Workflow of Our Methods](./Overview.jpg)

## Installation

```bash
conda create -n TCDepth python=3.10 -y
conda activate TCDepth
pip install -r requirements.txt
```

## Dataset Preparation

This project uses the **KITTI Eigen split** and **NYU Depth V2** datasets. Please download the datasets from the links below and organize them under the `dataset/` directory following the specified structure.

## KITTI Eigen Split

Download:

- [KITTI Raw Data](https://www.cvlibs.net/datasets/kitti/raw_data.php)
- [KITTI Annotated Depth Maps](https://www.cvlibs.net/datasets/kitti/eval_depth_all.php)
- [Required KITTI Raw archives for the Eigen split](https://github.com/cleinc/bts/blob/master/utils/kitti_archives_to_download.txt)

The expected directory structure is:

```text
dataset/
└── kitti_dataset/
    ├── 2011_09_26/
    │   ├── calib_cam_to_cam.txt
    │   ├── calib_imu_to_velo.txt
    │   ├── calib_velo_to_cam.txt
    │   ├── 2011_09_26_drive_0001_sync/
    │   │   ├── image_02/
    │   │   │   └── data/
    │   │   └── image_03/
    │   │       └── data/
    │   └── ...
    ├── 2011_09_28/
    ├── 2011_09_29/
    ├── 2011_09_30/
    ├── 2011_10_03/
    ├── 2011_09_26_drive_0001_sync/
    │   └── proj_depth/
    │       └── groundtruth/
    │           ├── image_02/
    │           └── image_03/
    └── ...
```

## NYU Depth V2

Download:

- [Preprocessed NYU Depth V2 (`sync.zip`)](https://drive.google.com/file/d/1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP/view?usp=sharing)
- [Official NYU Depth V2 website](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html)

> **Note:** This project uses the synchronized preprocessed subset rather than the single-file `nyu_depth_v2_labeled.mat` release.

The expected directory structure is:

```text
dataset/
└── nyu_depth_v2/
    ├── bathroom/
    │   ├── rgb_00045.jpg
    │   ├── sync_depth_00045.png
    │   └── ...
    ├── bedroom_0001/
    │   ├── rgb_00000.jpg
    │   ├── sync_depth_00000.png
    │   └── ...
    ├── kitchen_0001/
    ├── living_room_0001/
    ├── office_0001/
    └── ...
```

## Dataset Layout

After preparation, the project should follow the structure below:

```text
TriConDepth/
├── configs/
├── data_splits/
├── dataset/
│   ├── kitti_dataset/
│   └── nyu_depth_v2/
├── dataloaders/
├── models/
├── networks/
├── train.py
└── test.py
```


### Select the Labeled Data Ratio

Before training, select the desired proportion of labeled data by modifying the split-file paths in:

```text
./dataloaders/eigen_datamodule.py
```

The corresponding split files for different labeled-data ratios are provided under `./data_splits/`.

For example, to train on **KITTI with 5% labeled data (1/20 labels)**, set the corresponding split files in `setup()` to the 5% configuration:

```python
def setup(self, stage: str) -> None:
        if stage == 'fit' or stage is None:
            if self.phase == 1:
                self.args.filenames_file = 'data_splits/phase1/eigen/yuhua_train_files_with_gt_5%_phase1.txt'
                self.kitti_train = DataLoadPreprocess(self.args, 'train', transform=preprocessing_transforms('train'))

            elif self.phase == 2:
                self.args.filenames_file = 'data_splits/phase2/eigen/yuhua_train_files_with_gt_5%_phase2.txt'
                self.kitti_train = DataLoadPreprocess(self.args, 'train', transform=preprocessing_transforms('train'))

            elif self.phase == 3:
                self.args.filenames_file = 'data_splits/phase2/eigen/yuhua_train_files_with_gt_5%_phase2.txt'
                self.kitti_train = DataLoadPreprocess(self.args, 'train', transform=preprocessing_transforms('train'))

            elif self.phase == 4:
                args_labeled = EasyDict(self.args.copy())
                args_unlabeled = EasyDict(self.args.copy())

                args_labeled.filenames_file = 'data_splits/phase2/eigen/yuhua_train_files_with_gt_5%_phase2.txt'
                args_labeled.phase = 2
                self.dataset_labeled = DataLoadPreprocess(args_labeled, 'train', transform=preprocessing_transforms('train'))

                args_unlabeled.filenames_file = 'data_splits/phase1/eigen/yuhua_train_files_with_gt_5%_phase1.txt'
                args_unlabeled.phase = 1
                self.dataset_unlabeled = DataLoadPreprocess(args_unlabeled, 'train', transform=preprocessing_transforms('train'))

            if self.phase >= 3:
                self.kitti_val = DataLoadPreprocess(self.args, 'online_eval', transform=preprocessing_transforms('online_eval'))

        if stage == 'test' or stage is None:
            self.kitti_test = DataLoadPreprocess(self.args, 'online_eval', transform=preprocessing_transforms('online_eval'))
```

For other labeled-data ratios, replace `5%` with the corresponding split files provided in `./data_splits/`.

## Training

TriConDepth uses a **ResNet-101** encoder for the KITTI experiments below. The paper describes three stages. The code separates supervised warm-up (Phase 3) from semi-supervised training (Phase 4), giving four training phases.

We provide [KITTI checkpoints for all four phases on Google Drive](https://drive.google.com/drive/folders/1PryppcLcOsZ0JMio_9q3W0jskmQvHTQM?dmr=1&ec=wgc-drive-globalnav-goto) for **5%, 20%, and 50%** labeled data. You can train all four phases in order or start at a later phase using the previous phase's checkpoint for the same label ratio.

### Training a specific phase

1. [Select the labeled data ratio](#select-the-labeled-data-ratio) in `dataloaders/eigen_datamodule.py`. For Phase 4, check both split paths. The current defaults use 5% for the labeled set and 50% for the unlabeled set. Set both to the same ratio.
2. If you are starting from a released checkpoint, download the file listed below and preserve the Google Drive folder structure under the repository root. The example paths use `checkpoints_KITTI_5%/`. For 20% or 50%, change the ratio in the folder name and in `training.work_dir`.
3. Open the corresponding YAML file in `configs/` and set the indicated field to the checkpoint's local path. The released filenames use `stage`, while the default YAML paths use `phase`. For Phases 3 and 4, also change the top-level setting from `mode: test` to `mode: train` so the model loads the previous checkpoint.

| Phase to train | Configuration name | Field under `model` | Checkpoint relative to `checkpoints_KITTI_5%/` |
| :---: | :--- | :--- | :--- |
| 1 | `tcd_eigen_pff_phase1` | — | None |
| 2 | `tcd_eigen_pff_phase2` | `pretrained_encoder_path` | `checkpoints_phase1/checkpoints_KITTI_stage1.pth` |
| 3 | `tcd_eigen_pff_phase3` | `pretrained_model_path` | `checkpoints_phase2/checkpoints_KITTI_stage2.pth` |
| 4 | `tcd_eigen_pff_phase4` | `pretrained_model_path` | `checkpoints_phase3/checkpoints_KITTI_stage3.ckpt` |

Run the following command from the repository root. Replace `CONFIG_NAME` with a name from the table and `NUMBER_OF_GPUS` with the number of GPUs to use.

```bash
python train.py CONFIG_NAME --gpus NUMBER_OF_GPUS
```

For example, to train **Phase 4 with 5% labeled data** on three GPUs, update these entries in [`configs/tcd_eigen_pff_phase4.yaml`](configs/tcd_eigen_pff_phase4.yaml) and keep the other settings unchanged.

```yaml
mode: train
model:
  pretrained_model_path: './checkpoints_KITTI_5%/checkpoints_phase3/checkpoints_KITTI_stage3.ckpt'
```

```bash
python train.py tcd_eigen_pff_phase4 --gpus 3
```

If you train each phase yourself, use the checkpoint saved under `<training.work_dir>/<CONFIG_NAME>/` as the input to the next phase. Use the actual filename generated by training.

### Supervised baseline

For comparison, train the supervised baseline on the same labeled split. The baseline uses the Phase 3 split in `dataloaders/eigen_datamodule.py`.

```bash
python train.py tcd_eigen_pff_baseline --gpus NUMBER_OF_GPUS
```

## Testing

To evaluate a released model on the **KITTI Eigen split**, download a Phase 4 checkpoint from the [results table](#kitti-results) and set `mode: test` in [`configs/tcd_eigen_pff_phase4.yaml`](configs/tcd_eigen_pff_phase4.yaml). Only the final checkpoint is required for testing.

```bash
python test.py CONFIG_NAME CHECKPOINT_PATH --vis
```

Use `tcd_eigen_pff_phase4` for TriConDepth or `tcd_eigen_pff_baseline` for a trained baseline. Replace `CHECKPOINT_PATH` with the path to the corresponding `.ckpt` file. This example evaluates the **5%** model and saves visualizations.

```bash
python test.py tcd_eigen_pff_phase4 "checkpoints_KITTI_5%/checkpoints_phase4/checkpoints_KITTI_stage4.ckpt" --vis
```

The script prints the average metrics and saves `result_avg.csv` and `result.csv` under `<training.work_dir>/<CONFIG_NAME>/`. The optional `--vis` flag also saves RGB images, predicted depth maps, and ground-truth depth maps in the `vis/` subfolder. Use a separate `training.work_dir` for each ratio to avoid overwriting results.

### KITTI results

We report the KITTI Eigen results from Table 1 of our paper. The label ratio is the fraction of training images with depth annotations. Lower errors (↓) and higher accuracies (↑) indicate better performance.

| Label ratio | Abs Rel ↓ | Sq Rel ↓ | RMSE ↓ | δ₁ ↑ | δ₂ ↑ | Stage 4 checkpoint |
| :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 5% (1/20) | 0.096 | 0.470 | 3.434 | 0.891 | 0.976 | [Google Drive](https://drive.google.com/file/d/1AB94kNiXTqvLEaJ_1kFPu5gwh068uy_N/view?usp=sharing) |
| 20% (1/5) | 0.079 | 0.344 | 2.998 | 0.924 | 0.984 | [Google Drive](https://drive.google.com/file/d/1IA2xSFOfBRhkteRfkNjnNBdaGKanj9pf/view?usp=sharing) |
| 50% (1/2) | 0.072 | 0.320 | 2.810 | 0.937 | 0.986 | [Google Drive](https://drive.google.com/file/d/1QjAn1Y9LOiN7eMBIHJ6Wun1l-rihzRFY/view?usp=sharing) |

## Citation

If you find our work useful in your research, please consider citing our paper:

```bibtex
@article{zhong2027leveraging,
  title   = {Leveraging unlabeled data via semi-supervised contrastive learning for enhanced monocular depth estimation},
  author  = {Zhong, Yuhua and Hao, You and Wu, Xiaofeng and Liao, Tianli and Wang, Ce},
  journal = {Pattern Recognition},
  volume  = {183},
  pages   = {114984},
  year    = {2027},
  doi     = {10.1016/j.patcog.2026.114984}
}
```
