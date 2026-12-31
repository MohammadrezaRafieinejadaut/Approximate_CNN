# Improve Accuracy in CNNs While Using Approximate Computing Methods

Approximate computing (AC) can cut the energy and computation cost of convolutional neural networks, but approximate operations usually cost accuracy. This repository contains the code for a master's-thesis project that tries to **prevent that accuracy loss**: the first convolution of a CNN is replaced by a K-means-based approximate convolution, an existing L1-norm filter-pruning method is then applied to **all layers**, and the pruned network is fine-tuned.

> **Background:** This is the code of the master's thesis *"Using Approximate Computing Methods in Convolutional Neural Networks to Improve Accuracy and Efficiency"* (Kharazmi University, supervised by Dr. Mohammadreza Binesh Marvasti and Dr. Seyyed Amir Asghari; defence grade **19.60/20**). The work was published in Springer’s *The Journal of Supercomputing* (2025):
>
> **Rafieinejad, M., Marvasti, M.B., Asghari, S.A., Shahbakhti, K. “Improve accuracy in CNNs while using approximate computing methods.” *The Journal of Supercomputing* 81:399 (2025).** DOI: [10.1007/s11227-024-06901-4](https://doi.org/10.1007/s11227-024-06901-4)

## Project Content

```text
.
├── Dataset/
│   └── README.md                  # Download links and setup instructions (datasets)
├── Notebook/
│   ├── 01 VGG16_Custom_Model(with_all_layer_pruning__based_article).ipynb
│   ├── 02 VGG16_Custom_Model(without_convapprox).ipynb
│   └── 03 VGG16_Custom_Model(Convapprox+Pruning).ipynb
│   └── 04 Resnet101_Custom_Model(with_Firstlayer_based_article).ipynb
│   └── 05 Resnet101_Custom_Model(Convapprox).ipynb
│   └── 06 Resnet101_Custom_Model(Convapprox+Pruning).ipynb

├── README.md                      # Project overview and documentation (this file)
└── requirements.txt               # Python dependencies
```

- **`Dataset/`** contains only download/setup instructions. The datasets themselves are **not** included in this repository.
- **`Notebook/`** contains the three runnable experiments (CIFAR-10, VGG16) described below.
- **`requirements.txt`** lists the Python packages needed to run the notebooks.

> GitHub's notebook preview may not display every cell or output. Download the notebook and open it in Jupyter Notebook or JupyterLab to view the complete file.

## Idea in one minute

1. **K-means labelling of pixels (first layer only).** All training *and* test images are clustered once with K-means. For each image, every convolution window position in the first layer is labelled either *approximate* or *normal*, based on its cluster. In an approximate position the kernel weights are replaced by their cluster mean `M`, so a `k × k` window needs **only one multiplication instead of `k²`**:

   $$O_{approximate} = M \times \sum_{k} w_k$$

   Normal positions use the standard convolution. This is the `ConvApprox` layer implemented in the notebooks.
2. **L1-norm filter pruning (all layers).** Using the pruning method of Li et al., the L1 norm of every filter in every (convolutional / batch-normalisation) layer is computed, filters are sorted globally, and the `m` filters with the smallest L1 norm are removed in one shot.
3. **Fine-tuning.** The pruned network — with `ConvApprox` in its first layer — is fine-tuned on the clustered data. The hypothesis of the thesis/paper: pre-clustering the inputs makes the first layer robust to approximation, so pruning can then remove a large fraction of filters/filters’ FLOPs **without** the usual accuracy drop — in several settings accuracy even *increases* over the baseline.

## Notebooks in this repository

| # | Notebook | What it does | Best test accuracy in the saved outputs |
|---|---|---|---|
| 01 | `01_VGG16_Baseline_CIFAR10.ipynb` | Custom VGG16 on CIFAR-10, standard first convolution (no approximate layer) | 77.51 % |
| 02 | `02_VGG16_ConvApprox_plus_Pruning_CIFAR10.ipynb` | `ConvApprox` first layer + global unstructured pruning (`torch.nn.utils.prune`, 90 % of `Conv2d` weights) | 76.70 % |
| 03 | `03_VGG16_ConvApprox_AllLayer_Pruning_Based_on_Article.ipynb` | `ConvApprox` + the all-layer L1 filter-pruning plan used in the paper (imports the local `prune` / `dataset` helper modules) | 78.42 % |

These three accuracies are transcribed from the outputs saved inside the notebook files; they are single exploratory runs (15 epochs, `SGD`), **not** a controlled ablation — batch size and pruning variant differ between notebooks, so do not read the ranking 03 > 01 > 02 as “pruning improves accuracy”. The controlled comparison is the paper’s (next section).

Training settings used in the notebooks: SGD with momentum 0.9, learning rate 0.01, 15 epochs, cross-entropy loss; batch size 64 in notebooks 01/03 and 32 in notebook 02.

## Results from the published paper

The paper evaluates the method on **4 networks** (VGG16, ResNet50, ResNet101, DenseNet121) × **4 datasets** (CIFAR-10, SVHN, RAF-DB, Compound RAF-DB), comparing against the unmodified baseline and against the pruning method of Chung & Won [35]. Only the first-layer-approximation results (Tables 1–3 of the paper) are summarised here:

| Network | Dataset | Baseline | [35] pruning | **Proposed** |
|---|---|---:|---:|---:|
| ResNet50 | CIFAR-10 | 81.46 | 79.95 | **83.76** |
| ResNet50 | SVHN | 96.88 | 93.72 | 95.03 |
| ResNet50 | RAF-DB | 74.80 | 73.20 | **75.78** |
| ResNet50 | Compound RAF-DB | 48.23 | 56.78 | **63.89** |
| ResNet101 | CIFAR-10 | 81.71 | 78.42 | **82.33** |
| ResNet101 | SVHN | 95.55 | 93.33 | 95.09 |
| ResNet101 | RAF-DB | 75.84 | 75.97 | **77.89** |
| ResNet101 | Compound RAF-DB | 65.29 | 71.58 | **73.26** |
| DenseNet121 | CIFAR-10 | 84.78 | 81.18 | 83.38 |
| DenseNet121 | SVHN | 94.78 | 94.67 | **95.47** |
| DenseNet121 | RAF-DB | 74.73 | 69.88 | **75.26** |
| DenseNet121 | Compound RAF-DB | 64.37 | 73.94 | **74.86** |

(Test accuracy in %.)

Headline claim of the paper: with the approximate first layer **plus 80 % pruning of all layers**, DenseNet121 on CIFAR-10 improves accuracy by **≈17 %** and performance (FLOPs) by **≈10 %** over the baseline network. Pruning rates of 40–90 % are reported throughout the paper; on SVHN the method stays ahead of baseline and [35] even at 90 % pruning.

> ⚠️ The notebooks in this repository cover only the **VGG16, Resnet101 / CIFAR-10** part of that study. The ResNet50 and DenseNet121 experiments and the SVHN / RAF-DB / Compound RAF-DB results exist only in the thesis/paper, not as notebooks here.

## Dataset

The notebooks use **CIFAR-10** (50,000 train / 10,000 test, 32×32 colour images, 10 classes), downloaded automatically by `torchvision` into `./CIFAR10/` on first run — see [`Dataset/README.md`](Dataset/README.md) for details and for the other datasets used in the paper. Nothing dataset-related is committed to this repository.

## Running

```bash
git clone <this-repo-url> && cd <repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook Notebook/
```

Then run the cells of a notebook top to bottom. Notes:

- Notebook 01 and 03 download CIFAR-10 automatically (`download=True`); notebook 02 expects the data via its custom clustered dataset classes (see `Dataset/README.md`).
- Notebook 03 imports two local helper modules of the original thesis code base — `prune.py` (`from prune import *`, the L1 pruning plan) and `dataset.py` (`dataset.loader(...)`). They are **not** part of this repository yet: either add the originals next to the notebook, or use notebook 02, which is self-contained (it uses `torch.nn.utils.prune` directly).
- Several notebooks contain Google-Colab cells (`google.colab`, Drive mounting). On a local machine those cells can simply be skipped; point the `CIFAR10(...)` root argument at your local copy instead.
- A GPU is strongly recommended; 15 epochs of VGG16 on CIFAR-10 take a long time on CPU.

## Limitations and next steps

- The three notebooks are thesis-era exploratory runs with different batch sizes/pruning variants; a clean, controlled re-run (same seed/settings, only the approximate layer toggled) is still TODO.
- `ConvApprox` is a software-level simulation of approximate convolution — no approximate multiplier hardware is implemented here, so energy numbers are estimated from multiplication/FLOP counts, not measured on silicon.
- Exact K-means configuration (number of clusters) lives inside the notebooks’ `ConvApprox`/dataset code; check the cells before changing it, as cluster count trades accuracy against the number of saved multiplications.

## Citation

```bibtex
@article{rafieinejad2025improve,
  title   = {Improve accuracy in CNNs while using approximate computing methods},
  author  = {Rafieinejad, Mohammadreza and Marvasti, Mohammadreza Binesh and
             Asghari, Seyyed Amir and Shahbakhti, Kimiya},
  journal = {The Journal of Supercomputing},
  volume  = {81},
  number  = {399},
  year    = {2025},
  doi     = {10.1007/s11227-024-06901-4}
}
```

## Acknowledgements

Master’s thesis, Department of Electrical and Computer Engineering, Kharazmi University (Tehran): “Using Approximate Computing Methods in Convolutional Neural Networks to Improve Accuracy and Efficiency” (2022; supervisors: Dr. Mohammadreza Binesh Marvasti, Dr. Seyyed Amir Asghari). Defence grade: **19.60/20**.

[35] Chung, G. S., & Won, C. S. (2020). Filter pruning by image channel reduction in pre-trained convolutional neural networks. Multimedia Tools and Applications.
DOI: 10.1007/s11042-020-09373-9
