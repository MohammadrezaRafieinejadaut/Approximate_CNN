# Dataset

The datasets themselves are **not stored in this repository** (they are large and redistributing them is not allowed/permitted by their licences). This folder only tells you where to get them and where the notebooks expect them.

## CIFAR-10 — used by all three notebooks

- **What:** 60,000 colour images, 32×32, 10 classes — 50,000 for training, 10,000 for testing.
- **Download:** https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
- **Expected location:** `./CIFAR10/` next to the notebook (notebooks 01 and 03 pass `download=True`, so `torchvision` downloads and extracts it automatically on first run — no manual step needed if you are online).
- **Notebook 02 note:** it uses custom clustered dataset classes (`CustomDataset` / `TestCustomDataset`) built on top of the CIFAR-10 tensors, because the K-means cluster labels have to travel with each image. Keep the CIFAR-10 files in `./CIFAR10/` as above.

## Datasets used in the thesis / paper (not in these notebooks)

| Dataset | Content | Where to get it |
|---|---|---|
| SVHN | 99,289 real house-number images, 10 digit classes (73,257 train / 26,032 test) | http://ufldl.stanford.edu/housenumbers/ |
| RAF-DB | 12,271 train / 3,068 test face images, 7 basic expressions | http://www.whdeng.cn/raf/model1.html (research use; request access from the authors) |
| Compound RAF-DB | 3,162 train / 792 test faces, 12 compound expressions | http://www.whdeng.cn/raf/model1.html (same as above) |

In the paper, RAF-DB images are resized to 256×256, centre-cropped to 224×224 and normalised, with data augmentation.

## Rules for this folder

- Do **not** commit dataset files (images, `.tar.gz`, extracted folders) to git — they are covered by `.gitignore`.
- If you move the data, update the `root='./CIFAR10'` argument in the notebooks instead of renaming folders.
