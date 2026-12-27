<h1 align="center">
  <a href="https://dengh293.github.io/r2-project-page/zh/" title="R²: Geometric Regressors Are Effective Point Cloud Registration Learners">R²：用几何回归学习点云配准</a>
</h1>

<p align="center">
  <a href="./README.md">English</a> &nbsp;·&nbsp; <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://dengh293.github.io/r2-project-page/zh/"><img src="docs/assets/project-page.svg" height="22" alt="项目主页"></a>&nbsp;
  <a href="https://arxiv.org/abs/2612.37025"><img src="docs/assets/arxiv.svg" height="22" alt="arXiv:2612.37025"></a>&nbsp;
  <a href="https://openreview.net/forum?id=M2NMBKMStD"><img src="docs/assets/openreview.svg" height="22" alt="OpenReview"></a>&nbsp;
  <a href="https://huggingface.co/Dh293/R2"><img src="docs/assets/huggingface.svg" height="22" alt="Hugging Face"></a>
</p>

<p align="center">
  <strong>Hao Deng</strong><sup>1</sup>, Xiangtai Yang<sup>1</sup>, Runzhao Yao<sup>2</sup>, Hao Hu<sup>1</sup>,
  Zhiqiang Tian<sup>1</sup>, Lin Wang<sup>3,*</sup>, Shaoyi Du<sup>1,*</sup><br>
  <sup>1</sup>西安交通大学 &nbsp;·&nbsp; <sup>2</sup>南开大学 &nbsp;·&nbsp; <sup>3</sup>西北大学 &nbsp;·&nbsp; <sup>*</sup>通讯作者<br>
  <strong>ICLR 2027</strong>
</p>

<p align="center">
  <a href="https://dengh293.github.io/r2-project-page/zh/">
    <img src="docs/assets/registration.png" width="100%" alt="从左到右依次为酒店客房的两片输入点云、共享坐标系下的预测结果，以及通过互近邻匹配和 SVD 得到的配准结果。">
  </a>
  <br>
  <em>3DLoMatch · Hotel 1 · 重叠率 27.38%</em> &nbsp;·&nbsp; <a href="https://dengh293.github.io/r2-project-page/zh/">三维演示&nbsp;→</a>
</p>

**R²** 是一个前馈式点云配准模型。给定两片点云，R² 只需一次前向推理，就能预测采样点在共享三维坐标系中的位置。
我们在这个坐标系中寻找互为最近邻的点对，再根据这些点在原始点云中的坐标，用奇异值分解（SVD）求解刚体变换，全程无需 RANSAC。

[下载预训练权重](https://huggingface.co/Dh293/R2) 后即可[运行评测](#evaluation)。
每份室内权重都可用于 3DMatch 和低重叠点云配准基准 3DLoMatch。KITTI Odometry 使用单独的权重。

<details>
<summary><strong>R² 如何学习共享坐标系？</strong></summary>

共享编码器将点特征与采样锚点的位置信息融合。随后，Transformer 交替使用视角内注意力和跨视角注意力，让两个视角交换信息。
训练时，我们同时监督锚点在共享坐标系中的坐标，以及来自不同视角的点所构成的夹角。
这些监督信号都可以从两片点云的相对位姿得到，无需逐点标注对应关系。

上图中，蓝色和橙色分别表示两片输入点云。中图根据每个点在共享坐标系中的预测位置着色。
这个 3DLoMatch 示例使用体素下采样后保留的全部点，对应论文图 7(c) 中的 **All** 设置。

![R² 网络结构，包括锚点编码器、坐标回归和跨视角几何耦合。](docs/assets/pipeline.png)

</details>

<p align="center">
  <a href="#installation">安装</a> &nbsp;·&nbsp;
  <a href="#datasets">数据准备</a> &nbsp;·&nbsp;
  <a href="#evaluation">评测</a> &nbsp;·&nbsp;
  <a href="#training">训练</a> &nbsp;·&nbsp;
  <a href="#citation">引用</a>
</p>

<a name="installation"></a>

## 🔧 安装

请在配备 NVIDIA GPU 和 CUDA 12.4 工具链的 Linux 环境中，从仓库根目录执行以下命令。
编译器要求和 CUDA 算子导入检查见[安装指南（英文）](docs/INSTALL.md)。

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

## 💾 数据准备

从 [PARE-Net](https://github.com/yaorz97/PARENet) 下载预处理好的点云，从 [GeoTransformer](https://github.com/qinzheng93/GeoTransformer) 下载点云对列表和真值。
3DMatch 和 3DLoMatch 共用一份数据，下载一次 3DMatch 即可。

| 数据集 | 点云（Google Drive） | 点云对列表与真值 | 数据集根目录 |
| :--- | :--- | :--- | :--- |
| 3DMatch / 3DLoMatch | [3DMatch.rar](https://drive.google.com/file/d/1_6tW-DREQdpGi4idLin8yITHuS_qXXnw/view?usp=drive_link) | [3DMatch 元数据](https://github.com/qinzheng93/GeoTransformer/tree/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/3DMatch/metadata) | `data/3dmatch` |
| KITTI Odometry | [KITTI.rar](https://drive.google.com/file/d/11OtJHWtX5y5dko2SiI3jCmw9zX305rJz/view?usp=drive_link) | [KITTI 元数据](https://github.com/qinzheng93/GeoTransformer/tree/e7a135af4c318ff3b8d7f6c963df094d7e4ea540/data/Kitti/metadata) | `data/kitti` |

也可以从 PARE-Net 提供的[百度网盘](https://pan.baidu.com/s/1mgqaelsAaV5Jx8o8nAseWQ)下载这两个压缩包，提取码为 `qyhn`。

> [!NOTE]
> 如果已有预处理好的 3DMatch 点云，可以直接复用。训练时随机裁剪需要每对点云的重叠区域掩码。若缺少掩码，请在首次训练前按下方说明生成。仅做评测时无需准备掩码。

<details>
<summary>目录结构与配置</summary>

```bash
# 从 GeoTransformer 获取元数据
git clone --no-checkout https://github.com/qinzheng93/GeoTransformer.git data/GeoTransformer
git -C data/GeoTransformer checkout e7a135af4c318ff3b8d7f6c963df094d7e4ea540 -- data/3DMatch/metadata data/Kitti/metadata

# 链接解压后的 3DMatch 目录，其中应包含 train/ 和 test/
mkdir -p data/3dmatch
ln -sT /path/to/3DMatch data/3dmatch/data
ln -sT ../GeoTransformer/data/3DMatch/metadata data/3dmatch/metadata

# 链接解压后的 KITTI 目录，其中应包含 downsampled/
mkdir -p data/kitti
ln -sT /path/to/KITTI data/kitti/KITTI
ln -sT ../GeoTransformer/data/Kitti/metadata data/kitti/metadata
```

也可以用 `R2_DATA_ROOT` 指定单个数据集的根目录。例如，训练 3DMatch 时，该目录下应有 `metadata/train.pkl` 和 `data/train/`。

</details>

<details>
<summary>生成 3DMatch 重叠区域掩码（已有掩码可跳过）</summary>

如果 3DMatch 根目录下的 `data/train_pair_overlap_masks/` 中已有与当前点云匹配的掩码，可以跳过这一步。否则，请先准备好点云和元数据，再从仓库根目录运行以下命令。

```bash
python scripts/prepare_masks.py
```

[掩码生成脚本](scripts/prepare_masks.py) 在 CPU 上运行，默认从 `data/3dmatch` 读取数据。若使用其他目录，可设置环境变量 `R2_DATA_ROOT`，或传入 `--data-root /path/to/3dmatch`。

两套室内训练配置共用同一份掩码。运行中断后，重新执行命令即可补齐缺失的掩码。如果改动了点坐标、点的排列顺序、真值位姿或重叠半径，请加上 `--overwrite` 重新生成。

</details>

<a name="evaluation"></a>

## ⛳ 评测

下表列出两个室内基准上的**配准召回率（%）**，分别报告单次推理和启用测试时增强（TTA）的结果。
每列在两个基准上使用同一份权重。

| 评测基准 | [Original](configs/r2_3dmatch_original.py) | [Retrained](configs/r2_3dmatch_retrained.py) |
| :--- | ---: | ---: |
| 3DMatch | 95.28 | **96.96** |
| 3DLoMatch | 81.63 | **83.89** |
| 3DMatch + TTA | 96.41 | **97.34** |
| 3DLoMatch + TTA | 85.32 | **86.84** |

**Original** 为论文所用的权重。**Retrained** 为使用 [configs/r2_3dmatch_retrained.py](configs/r2_3dmatch_retrained.py) 从头训练 200 轮得到的权重。

从 [Hugging Face](https://huggingface.co/Dh293/R2) 下载所需的权重，放入 `checkpoints/` 目录。可直接点击文件名下载，也可使用下方的 Hugging Face CLI 命令一次性下载全部权重。

[r2_3dmatch_original.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_3dmatch_original.pth?download=true) · [r2_3dmatch_retrained.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_3dmatch_retrained.pth?download=true) · [r2_kitti.pth](https://huggingface.co/Dh293/R2/resolve/main/r2_kitti.pth?download=true)

```bash
hf download Dh293/R2 --include "*.pth" --local-dir checkpoints
```

以下两组命令任选一组，即可用对应权重评测 3DMatch 和 3DLoMatch，同时得到单次推理和启用 TTA 的结果。

```bash
# 论文权重（Original）
R2_CONFIG=configs/r2_3dmatch_original.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_original.pth \
R2_SAVE_DIR=outputs/original bash scripts/eval_3dmatch_tta.sh

# 重新训练的权重（Retrained）
R2_CONFIG=configs/r2_3dmatch_retrained.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_retrained.pth \
R2_SAVE_DIR=outputs/retrained bash scripts/eval_3dmatch_tta.sh
```

<details>
<summary>室内单次推理评测与 KITTI Odometry 评测</summary>

```bash
# 使用 Retrained 权重进行室内单次推理评测
R2_CONFIG=configs/r2_3dmatch_retrained.py \
R2_CHECKPOINT=checkpoints/r2_3dmatch_retrained.pth \
R2_SAVE_DIR=outputs/single_pass bash scripts/eval_3dmatch.sh

# KITTI Odometry
R2_CHECKPOINT=checkpoints/r2_kitti.pth R2_SAVE_DIR=outputs/eval_kitti bash scripts/eval_kitti.sh
```

论文在 KITTI 上报告的变换召回率为 **99.8%**，即 555 对点云中有 554 对配准成功。在这些成功配准的点云对上，平均旋转误差为 **0.24°**，平均平移误差为 **7.7 cm**。

评测结果保存在 `R2_SAVE_DIR` 下。室内 TTA 评测生成 `3dmatch_summary.json` 和 `3dlomatch_summary.json`，单次推理评测生成 `eval_summary.csv`，KITTI 评测生成 `summary.json`。

</details>

<a name="training"></a>

## 🚅 训练

使用两张 RTX 4090 在 3DMatch 上从头训练 **Retrained** 模型 200 轮，耗时约 33 小时 10 分钟，包含验证和保存检查点的时间。

```bash
# 3DMatch 原始配置（Original）· 2 张 GPU，每卡 8 对点云，训练 200 轮
sh scripts/train.sh -g 2 -d 3dmatch -c r2_3dmatch_original -n r2_original

# 3DMatch 重新训练（Retrained）· 2 张 GPU，每卡 8 对点云，训练 200 轮
sh scripts/train.sh -g 2 -d 3dmatch -c r2_3dmatch_retrained -n r2_retrained

# KITTI Odometry · 4 张 GPU，每卡 4 对点云，训练 400 轮
sh scripts/train.sh -g 4 -d kitti -c r2_kitti -n r2_kitti
```

`-g` 指定 GPU 数量，`-d` 指定数据集，`-c` 指定[配置名](configs)（不含目录），`-n` 指定本次训练的名称。

每轮结束时都会保存 `latest.pth`。仅当验证集召回率提高时，才会更新 `best_val.pth`。
这两个文件保存在 `outputs/<dataset>/<run_name>/<experiment>/<timestamp>/checkpoints/`。

使用 `torchrun` 启动 `train.py` 时，可传入 `--resume path/to/latest.pth` 恢复训练，或传入 `--weight path/to/model.pth` 加载初始权重。

<details>
<summary>使用四张 GPU 训练室内模型</summary>

```bash
sh scripts/train.sh -g 4 -d 3dmatch -c r2_3dmatch_retrained -b 4 -n r2_4gpu
```

沿用 [Retrained 配置](configs/r2_3dmatch_retrained.py)，`-b 4` 表示每张 GPU 处理 4 对点云，四张卡的全局批量大小仍为 16。

</details>

## 💡 展望

以点对应关系为核心的配准方法已经过多年的打磨，直接回归几何坐标的研究才刚刚起步。从网络结构、训练目标到跨场景泛化，还有许多值得探索的问题。欢迎大家沿着这个方向尝试新的想法。

*希望在我们的点子用完之前，3DMatch 还能留点提升空间。* 🌱

<a name="citation"></a>

## 📖 引用

如果 R² 对你的研究有所帮助，欢迎引用我们的论文。

```bibtex
@inproceedings{deng2027r2,
  title={R$^2$: Geometric Regressors Are Effective Point Cloud Registration Learners},
  author={Deng, Hao and Yang, Xiangtai and Yao, Runzhao and Hu, Hao and Tian, Zhiqiang and Wang, Lin and Du, Shaoyi},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## 致谢

感谢 [PARE-Net](https://github.com/yaorz97/PARENet) 提供预处理数据，[GeoTransformer](https://github.com/qinzheng93/GeoTransformer) 提供评测元数据，
以及 [Pointcept](https://github.com/Pointcept/Pointcept) 提供 [pointops CUDA 算子](third_party/pointops)。

感谢 ICLR 2027 的领域主席和审稿人提出的建设性意见。

## 许可证

R² 源代码采用 [MIT 许可证](LICENSE)。
随仓库分发的 pointops 算子保留 [Pointcept 原有的 MIT 许可证](third_party/pointops/LICENSE)。
