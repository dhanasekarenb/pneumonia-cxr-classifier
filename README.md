# Pneumonia detection from chest X-rays

A binary classifier (normal vs pneumonia) built by fine-tuning an ImageNet-pretrained DenseNet-121 in PyTorch, with a Streamlit app to try it on an uploaded X-ray.

## Data

[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) on Kaggle: 5,856 images, with about three pneumonia images for every normal one. Download it and unzip it into `chest_xray_dataset/` so it has `train/`, `val/` and `test/` folders.

The original validation split has only 16 images, so `train.py` merges train and val and makes a stratified 80/20 split. The test split is kept for the final evaluation.

## Training (`train.py`)

- DenseNet-121 with a new single-logit head (dropout 0.2)
- Class imbalance handled with `pos_weight` in `BCEWithLogitsLoss`
- AdamW with a lower learning rate for the backbone (1e-4) than the head (1e-3), cosine schedule, 12 epochs
- Light augmentation: flips, ±10° rotation, small brightness and contrast changes
- Keeps the epoch with the best validation ROC-AUC, then reports test ROC-AUC, a classification report and a confusion matrix

```bash
python train.py
```

This writes `best_densenet121.pth`.

## Results

One run of `train.py` on an RTX 3050 laptop GPU (4 GB), with the script's fixed seed. The only change was batch size 16 instead of 32, because 32 runs out of memory on 4 GB. The script splits train+val into 4,185 training and 1,047 validation images; the 624 test images are never used for training or model selection.

| Metric (624 test images) | Value |
| :--- | :--- |
| ROC-AUC | 0.968 |
| Accuracy at threshold 0.5 | 85% |
| Pneumonia recall (sensitivity) | 389 / 390 (99.7%) |
| Normal recall (specificity) | 143 / 234 (61%) |

Confusion matrix at threshold 0.5 (rows are the true class):

| | Predicted normal | Predicted pneumonia |
| :--- | ---: | ---: |
| Normal | 143 | 91 |
| Pneumonia | 1 | 389 |

The model ranks images well, but at 0.5 it over-calls pneumonia: it misses almost no pneumonia cases and flags 39% of normal X-rays. Validation ROC-AUC was 0.999, much higher than test, because the validation images come from the same pool as the training images while the test folder was collected separately. The app's threshold slider exists for this reason; a better threshold should be chosen on validation data, not on the test set. Weights are not committed (`*.pth` is in `.gitignore`).

## App (`app.py`)

```bash
streamlit run app.py
```

Upload an X-ray to get the pneumonia probability. A slider sets the decision threshold.

This is a learning project, not a medical tool.
