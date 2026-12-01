# Bird Species Classifier

This project is a PyTorch image-classification system for 10 bird species from the CUB-200-2011 dataset. It compares an original-image CNN baseline with a model that uses bird bounding-box crops and training-time data augmentation.

## Project structure

```text
bird_classifier/
├── src/
│   ├── dataset.py          # CUB metadata loader and BirdDataset
│   ├── model.py            # CNN architecture
│   ├── train.py            # Cropped + augmented model training
│   ├── train_baseline.py   # Original-image baseline training
│   └── predict.py          # Top-three prediction prototype
├── data/                   # Downloaded dataset; not included in Git
├── results/                # Saved model weights and evaluation outputs
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10 or newer
- PyTorch and torchvision
- NumPy
- Pillow
- Matplotlib
- scikit-learn

Create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Dataset setup

Download the CUB-200-2011 dataset from the official [Caltech dataset page](https://github.com/caltechvisionlab/caltechvisionlab.github.io/blob/master/_pages/datasets/cub_200_2011.md). Place the downloaded archive at:

```text
data/raw/CUB_200_2011.tgz
```

Extract it from the project root:

```bash
mkdir -p data/raw
tar -xzf data/raw/CUB_200_2011.tgz -C data/raw
```

The extracted directory should be:

```text
data/raw/CUB_200_2011/
```

The code selects 10 species, creates a stratified 70/15/15 train-validation-test split, and uses the CUB bounding-box annotations for the cropped model.

## Running the code

Run all commands from the project root, with the virtual environment activated.

To inspect the dataset metadata and verify a bounding-box crop:

```bash
python src/dataset.py
```

To train the cropped-and-augmented CNN:

```bash
python src/train.py
```

This trains for 30 epochs, evaluates the held-out test set, saves the model to `results/bird_cnn_cropped_augmented.pth`, and saves a confusion matrix.

To train the original-image baseline:

```bash
python src/train_baseline.py
```

This saves the baseline model to `results/bird_cnn_baseline.pth` and saves a separate baseline confusion matrix.

To run the prediction prototype using a held-out CUB example:

```bash
python src/predict.py
```

To classify a specific image:

```bash
python src/predict.py "/path/to/bird_photo.jpg"
```

The prototype reports the top-three species predictions and their confidence scores.

## Main results

The original-image baseline achieved 48.8% test accuracy. The cropped-and-augmented CNN achieved 57.0% test accuracy, an improvement of 8.2 percentage points on the held-out test set.

