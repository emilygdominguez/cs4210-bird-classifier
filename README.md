# Bird Species Classifier

## Overview

This project is an applied machine-learning system that classifies photographs of birds into one of 10 bird species. It uses a convolutional neural network (CNN) built with PyTorch.

The project compares two models:

1. An original-image baseline model.
2. A model that uses bird bounding-box crops and data augmentation.

The goal is to determine whether focusing the model on the bird and introducing controlled image variations improves classification performance.

## Requirements

- Python 3.10 or newer
- PyTorch
- torchvision
- NumPy
- Pillow
- Matplotlib
- scikit-learn

## Dataset Setup

This project uses the [CUB-200-2011 dataset](https://github.com/caltechvisionlab/caltechvisionlab.github.io/blob/master/_pages/datasets/cub_200_2011.md).

After downloading the dataset, place the compressed file in:

```text
data/raw/CUB_200_2011.tgz
```

From the project’s main folder, extract the dataset:

```bash
mkdir -p data/raw
tar -xzf data/raw/CUB_200_2011.tgz -C data/raw
```

The extracted dataset should be located at:

```text
data/raw/CUB_200_2011/
```

## Running the Code

Run the following commands from the project’s main folder.

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required packages:

```bash
python -m pip install -r requirements.txt
```

To verify the dataset and bounding-box cropping:

```bash
python src/dataset.py
```

To train the cropped-and-augmented CNN:

```bash
python src/train.py
```

To train the original-image baseline:

```bash
python src/train_baseline.py
```

To run the prediction prototype using a held-out CUB image:

```bash
python src/predict.py
```

To classify a specific image:

```bash
python src/predict.py "/path/to/bird_photo.jpg"
```

The prediction prototype returns the top-three predicted species and their confidence scores.

## Main Files

- `src/dataset.py` loads the CUB metadata, creates the dataset splits, and handles image preprocessing and bounding-box cropping.
- `src/model.py` defines the PyTorch CNN architecture.
- `src/train.py` trains and evaluates the cropped-and-augmented CNN.
- `src/train_baseline.py` trains and evaluates the original-image baseline model.
- `src/predict.py` runs inference and returns the top-three species predictions.
- `requirements.txt` lists the required Python packages.

## Result Files
- `results/classification_report_cropped.txt` contains precision, recall, F1-score, and support for the cropped-and-augmented model.
- `results/classification_report_baseline.txt` contains the same metrics for the original-image baseline.
- `results/confusion_matrix.png` is the cropped-and-augmented model’s confusion matrix.
- `results/confusion_matrix_baseline.png` is the original-image baseline confusion matrix.
- `results/bird_cnn_cropped_augmented.pth` is the saved cropped-and-augmented model.
- `results/bird_cnn_baseline.pth` is the saved baseline model.
