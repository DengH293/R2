<h1 align="center">
  <a href="https://dengh293.github.io/r2-project-page/" title="R²: Geometric Regressors Are Effective Point Cloud Registration Learners">R²: Geometric Regressors Are&nbsp;Effective<br> Point Cloud Registration&nbsp;Learners</a>
</h1>

<p align="center">
  <strong>English</strong> &nbsp;·&nbsp; <a href="./README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://dengh293.github.io/r2-project-page/"><img src="docs/assets/project-page.svg" height="22" alt="Project Page"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.37025"><img src="docs/assets/arxiv.svg" height="22" alt="arXiv:2612.37025"></a>&nbsp;
  <a href="https://openreview.net/forum?id=M2NMBKMStD"><img src="docs/assets/openreview.svg" height="22" alt="OpenReview"></a>&nbsp;
  <a href="https://huggingface.co/Dh293/R2"><img src="docs/assets/huggingface.svg" height="22" alt="Hugging Face"></a>
</p>

<p align="center">
  <strong>Hao Deng</strong><sup>1</sup>, Xiangtai Yang<sup>1</sup>, Runzhao Yao<sup>2</sup>, Hao Hu<sup>1</sup>,
  Zhiqiang Tian<sup>1</sup>, Lin Wang<sup>3,*</sup>, Shaoyi Du<sup>1,*</sup><br>
  <sup>1</sup>Xi'an Jiaotong University &nbsp;·&nbsp; <sup>2</sup>Nankai University &nbsp;·&nbsp; <sup>3</sup>Northwest University &nbsp;·&nbsp; <sup>*</sup>Corresponding authors<br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://dengh293.github.io/r2-project-page/">
    <img src="docs/assets/registration.png" width="100%" alt="Two scans of a hotel room, their predicted coordinates in a shared frame, and the rigid alignment recovered from mutual nearest neighbors using SVD.">
  </a>
  <br>
  <em>3DLoMatch · Hotel 1 · 27.38% overlap</em> &nbsp;·&nbsp; <a href="https://dengh293.github.io/r2-project-page/">Explore in 3D →</a>
</p>

**R²** is a feed-forward model for pairwise point cloud registration. It predicts coordinates for both scans in a shared 3D frame.
We match mutual nearest neighbors in that frame, then use SVD on the original point pairs to recover the rigid transform without RANSAC.

[Download pretrained weights](https://huggingface.co/Dh293/R2) and [run the evaluation](#evaluation).
Each indoor checkpoint works on both 3DMatch and its low-overlap counterpart, 3DLoMatch. KITTI Odometry uses a separate checkpoint.

<details>
<summary><strong>How R² learns the shared frame</strong></summary>

A shared encoder combines point features with the positions of sampled anchors. An alternating transformer exchanges information within and across the two views.
During training, we supervise anchor coordinates and the angles formed by points from both scans.
Pairwise poses provide the supervision without pointwise correspondence labels.

In the example above, blue and orange distinguish the two scans. The center panel colors points by their predicted positions in the shared frame.
This 3DLoMatch example uses all points retained after voxelization, as in the **All** setting in Figure 7(c) of the paper.

![R² architecture, anchor encoder, coordinate regression and cross-view geometric coupling.](docs/assets/pipeline.png)

</details>

<p align="center">
  <a href="#installation">Installation</a> &nbsp;·&nbsp;
  <a href="#datasets">Datasets</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

<a name="installation"></a>

## 🔧 Installation

Use Linux, an NVIDIA GPU, and the CUDA 12.4 toolkit. Run the following commands from the repository root.
See the [installation guide](docs/INSTALL.md) for compiler requirements and a CUDA import check.

```bash
conda create -n r2 python=3.10 -y
conda activate r2

python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install "setuptools>=68" wheel packaging ninja psutil numpy==1.26.4 scipy==1.15.2 tqdm==4.67.1
python -m pip install spconv-cu120==2.3.6 cumm-cu120==0.4.11
python -m pip install torch-cluster==1.6.3 torch-scatter==2.1.2 \
    --only-binary=:all: -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
python -m pip install --no-build-isolation flash-attn==2.7.3
python -m pip install --no-build-isolation ./third_party/pointops
python -m pip install --no-deps -e .
```

<a name="datasets"></a>

## 💾 Datasets

Download the preprocessed point clouds from [PARE-Net](https://github.com/yaorz97/PARENet) and the pair lists from [GeoTransformer](https://github.com/qinzheng93/GeoTransformer).
One 3DMatch download covers both indoor benchmarks.

| Dataset | Point clouds · Google Drive | Pair lists and ground truth | R² dataset root |
| :--- | :--- | :--- | :--- |
| 3DMatch / 3DLoMatch | [3DMatch.rar](https://drive.google.com/file/d/1_6tW-DREQdpGi4idLin8yITHuS_qXXnw/view?usp=drive_link) | [3DMatch metadata](https://github.com/qinzheng93/GeoTransformer/tree/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/3DMatch/metadata) | `data/3dmatch` |
| KITTI Odometry | [KITTI.rar](https://drive.google.com/file/d/11OtJHWtX5y5dko2SiI3jCmw9zX305rJz/view?usp=drive_link) | [KITTI metadata](https://github.com/qinzheng93/GeoTransformer/tree/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/Kitti/metadata) | `data/kitti` |

PARE-Net also hosts both archives on [Baidu Netdisk](https://pan.baidu.com/s/1mgqaelsAaV5Jx8o8nAseWQ) (code `qyhn`).

> [!NOTE]
> You can reuse your preprocessed 3DMatch point clouds. Training uses per-pair overlap masks for random cropping. If the masks are missing, generate them once before training. Evaluation does not require them.

<details>
<summary>Directory layout and setup</summary>

```bash
# Fetch metadata from GeoTransformer
git clone --no-checkout https://github.com/qinzheng93/GeoTransformer.git data/GeoTransformer
git -C data/GeoTransformer checkout e7a135af4c318ff3b8d7f6c963df094d7e4ea540 -- data/3DMatch/metadata data/Kitti/metadata

# Link extracted 3DMatch folder (containing train/ and test/)
mkdir -p data/3dmatch
ln -sT /path/to/3DMatch data/3dmatch/data
ln -sT ../GeoTransformer/data/3DMatch/metadata data/3dmatch/metadata

# Link extracted KITTI folder (containing downsampled/)
mkdir -p data/kitti
ln -sT /path/to/KITTI data/kitti/KITTI
ln -sT ../GeoTransformer/data/Kitti/metadata data/kitti/metadata
```

Alternatively, set `R2_DATA_ROOT` to your dataset root. For 3DMatch training, this directory should contain `metadata/train.pkl` and `data/train/`.

</details>

<details>
<summary>Generating 3DMatch overlap masks (optional)</summary>

Skip this step if your 3DMatch root already contains matching masks in `data/train_pair_overlap_masks/`. Otherwise, set up the point clouds and metadata, then run this command from the repository root.

```bash
python scripts/prepare_masks.py
```

The [script](scripts/prepare_masks.py) runs on CPU and defaults to `data/3dmatch`. Set `R2_DATA_ROOT` or pass `--data-root /path/to/3dmatch` to use another directory.

Both indoor configurations share the same masks. Rerun the command to fill in missing masks after an interruption. Use `--overwrite` if you change the point coordinates, point order, ground-truth poses or overlap radius.

</details>

<a name="evaluation"></a>

## ⛳ Evaluation

**Indoor registration recall (%)** with and without test-time augmentation (TTA).
Each model uses a single checkpoint for both benchmarks.

| Benchmark | [Original](configs/r2_3dmatch_original.py) | [Retrained](configs/r2_3dmatch_retrained.py) |
| :--- | ---: | ---: |
| 3DMatch | 95.28 | **96.96** |
| 3DLoMatch | 81.63 | **83.89** |
| 3DMatch + TTA | 96.41 | **97.34** |
| 3DLoMatch + TTA | 85.32 | **86.84** |

**Original** uses the checkpoint from the paper. **Retrained** is a from-scratch release trained for 200 epochs with [configs/r2_3dmatch_retrained.py](configs/r2_3dmatch_retrained.py).

Download the pretrained weights from [Hugging Face](https://huggingface.co/Dh293/R2) into `checkpoints/` ([r2_3dmatch_original.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_3dmatch_original.pth?download=true) · [r2_3dmatch_retrained.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_3dmatch_retrained.pth?download=true) · [r2_kitti.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_kitti.pth?download=true)):

```bash
hf download Dh293/R2 --include "*.pth" --local-dir checkpoints
```

Each command below evaluates both indoor benchmarks with and without TTA.

```bash
# Original model
R2_CONFIG=configs/r2_3dmatch_original.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_original.pth \
R2_SAVE_DIR=outputs/original bash scripts/eval_3dmatch_tta.sh

# Retrained model
R2_CONFIG=configs/r2_3dmatch_retrained.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_retrained.pth \
R2_SAVE_DIR=outputs/retrained bash scripts/eval_3dmatch_tta.sh
```

<details>
<summary>Single-pass evaluation and KITTI Odometry</summary>

```bash
# Indoor single pass with the retrained model
R2_CONFIG=configs/r2_3dmatch_retrained.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_retrained.pth \
R2_SAVE_DIR=outputs/single_pass bash scripts/eval_3dmatch.sh

# KITTI Odometry
R2_CHECKPOINT=checkpoints/r2_kitti.pth R2_SAVE_DIR=outputs/eval_kitti bash scripts/eval_kitti.sh
```

On KITTI, the paper reports **99.8%** transformation recall (554 of 555 pairs), with mean errors of **0.24°** and **7.7 cm** on successful pairs.
Results are written to `R2_SAVE_DIR` (`3dmatch_summary.json` / `3dlomatch_summary.json` for TTA, `eval_summary.csv` for single pass, and `summary.json` for KITTI).

</details>

<a name="training"></a>

## 🚅 Training

The 200-epoch **Retrained** run on 3DMatch took about 33 hours and 10 minutes on two RTX 4090 GPUs, including validation and checkpointing.

```bash
# Original indoor model · 2 GPUs × 8 pairs · 200 epochs
sh scripts/train.sh -g 2 -d 3dmatch -c r2_3dmatch_original -n r2_original

# Retrained indoor model · 2 GPUs × 8 pairs · 200 epochs
sh scripts/train.sh -g 2 -d 3dmatch -c r2_3dmatch_retrained -n r2_retrained

# KITTI Odometry · 4 GPUs × 4 pairs · 400 epochs
sh scripts/train.sh -g 4 -d kitti -c r2_kitti -n r2_kitti
```

`-g` sets the GPU count, `-d` the dataset, `-c` the [configuration](configs) and `-n` the run name.
After each epoch, training saves `latest.pth` and updates `best_val.pth` only if validation recall improves.
Find both files under `outputs/<dataset>/<run_name>/<experiment>/<timestamp>/checkpoints/`.
When launching `train.py` with `torchrun`, pass `--resume path/to/latest.pth` to continue a run or `--weight path/to/model.pth` to initialize weights.

<details>
<summary>Four-GPU indoor training</summary>

```bash
sh scripts/train.sh -g 4 -d 3dmatch -c r2_3dmatch_retrained -b 4 -n r2_4gpu
```

`-b 4` sets four pairs per GPU, keeping the global batch size at 16 with the same [retrained configuration](configs/r2_3dmatch_retrained.py).

</details>

## 💡 Outlook

While correspondence-centric pipelines have benefited from years of refinement, direct geometric regression is still in its early days—with plenty of room for new architectures, training objectives, and stronger generalization. We welcome the community to explore this direction with fresh ideas.

*Hopefully, 3DMatch won't run out of headroom before we run out of ideas.* 🌱

<a name="citation"></a>

## 📖 Citation

If you find R² useful in your research, please consider citing our work.

```bibtex
@inproceedings{deng2027r2,
  title={R$^2$: Geometric Regressors Are Effective Point Cloud Registration Learners},
  author={Deng, Hao and Yang, Xiangtai and Yao, Runzhao and Hu, Hao and Tian, Zhiqiang and Wang, Lin and Du, Shaoyi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## Acknowledgements

We thank [PARE-Net](https://github.com/yaorz97/PARENet) for the preprocessed data,
[GeoTransformer](https://github.com/qinzheng93/GeoTransformer) for the benchmark metadata and
[Pointcept](https://github.com/Pointcept/Pointcept) for the [pointops CUDA operators](third_party/pointops).
We also thank the ICLR 2027 Area Chair and reviewers for their constructive feedback.

## License

The R² source code is licensed under the [MIT License](LICENSE).
The bundled pointops operators retain [Pointcept's original MIT license](third_party/pointops/LICENSE).
