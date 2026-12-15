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

## App (`app.py`)

```bash
streamlit run app.py
```

Upload an X-ray to get the pneumonia probability. A slider sets the decision threshold.

This is a learning project, not a medical tool.
