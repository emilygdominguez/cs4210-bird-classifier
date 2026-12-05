"""
Training and evaluation script for the original-image baseline CNN.

This script trains the PyTorch CNN using the original bird images
with no bounding-box cropping or training augmentation. It evaluates
the baseline using accuracy, classification metrics, and a confusion matrix.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from dataset import load_metadata, BirdDataset
from model import BirdCNN
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


DATA_DIR = "data/raw/CUB_200_2011"


def main():
    torch.manual_seed(42)

    samples = load_metadata()

    # Select the same 10 species used in dataset.py
    selected_labels = set(range(10, 20))

    label_to_index = {
        original_label: new_index
        for new_index, original_label in enumerate(sorted(selected_labels))
    }

    selected_samples = [
        sample for sample in samples
        if sample["label"] in selected_labels
    ]

    train_samples, temporary_samples = train_test_split(
        selected_samples,
        test_size=0.30,
        random_state=42,
        stratify=[sample["label"] for sample in selected_samples],
    )

    validation_samples, test_samples = train_test_split(
        temporary_samples,
        test_size=0.50,
        random_state=42,
        stratify=[sample["label"] for sample in temporary_samples],
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ]
    )

    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ]
    )

    train_dataset = BirdDataset(
        train_samples,
        transform=train_transform,
        crop_bird=False,
        label_to_index=label_to_index,
    )

    validation_dataset = BirdDataset(
        validation_samples,
        transform=evaluation_transform,
        crop_bird=False,
        label_to_index=label_to_index,
    )

    test_dataset = BirdDataset(
        test_samples,
        transform=evaluation_transform,
        crop_bird=False,
        label_to_index=label_to_index,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=32,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
    )

    # Use Apple's GPU acceleration when available
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Using device:", device)

    model = BirdCNN(num_classes=10).to(device)

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
    )

    number_of_epochs = 30

    for epoch in range(number_of_epochs):
        model.train()

        total_training_loss = 0.0
        correct_training_predictions = 0
        total_training_predictions = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(images)
            loss = loss_function(predictions, labels)

            loss.backward()
            optimizer.step()

            total_training_loss += loss.item()

            predicted_labels = predictions.argmax(dim=1)

            correct_training_predictions += (
                predicted_labels == labels
            ).sum().item()

            total_training_predictions += labels.size(0)

        training_accuracy = (
            correct_training_predictions
            / total_training_predictions
        )

        average_training_loss = (
            total_training_loss / len(train_loader)
        )

        model.eval()

        correct_validation_predictions = 0
        total_validation_predictions = 0

        with torch.no_grad():
            for images, labels in validation_loader:
                images = images.to(device)
                labels = labels.to(device)

                predictions = model(images)
                predicted_labels = predictions.argmax(dim=1)

                correct_validation_predictions += (
                    predicted_labels == labels
                ).sum().item()

                total_validation_predictions += labels.size(0)

        validation_accuracy = (
            correct_validation_predictions
            / total_validation_predictions
        )

        print(
            f"Epoch {epoch + 1}/{number_of_epochs} | "
            f"Training loss: {average_training_loss:.4f} | "
            f"Training accuracy: {training_accuracy:.3f} | "
            f"Validation accuracy: {validation_accuracy:.3f}"
        )

    torch.save(
        model.state_dict(),
        "results/bird_cnn_baseline.pth",
    )

    print("Model saved to results/bird_cnn_baseline.pth")

    correct_test_predictions = 0
    total_test_predictions = 0

    all_test_labels = []
    all_test_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            predicted_labels = predictions.argmax(dim=1)

            correct_test_predictions += (
                predicted_labels == labels
            ).sum().item()

            total_test_predictions += labels.size(0)

            all_test_labels.extend(labels.cpu().tolist())
            all_test_predictions.extend(
                predicted_labels.cpu().tolist()
            )

    test_accuracy = (
        correct_test_predictions
        / total_test_predictions
    )

    print(f"Test accuracy: {test_accuracy:.3f}")

    class_names_by_label = {
        sample["label"]: sample["class_name"]
        for sample in selected_samples
    }

    ordered_class_names = [
        class_names_by_label[label]
        for label in sorted(selected_labels)
    ]

    report = classification_report(
        all_test_labels,
        all_test_predictions,
        labels=list(range(len(ordered_class_names))),
        target_names=ordered_class_names,
        zero_division=0,
    )

    print("\nClassification Report:")
    print(report)

    with open(
        "results/classification_report_baseline.txt",
        "w",
    ) as report_file:
        report_file.write(report)

    matrix = confusion_matrix(
        all_test_labels,
        all_test_predictions,
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=ordered_class_names,
    )

    figure, axis = plt.subplots(figsize=(12, 10))

    display.plot(
        ax=axis,
        xticks_rotation=45,
        cmap="Blues",
        colorbar=False,
    )

    axis.set_title("Confusion Matrix: Original Image Baseline")
    figure.tight_layout()

    figure.savefig(
        "results/confusion_matrix_baseline.png",
        dpi=200,
    )

    plt.close(figure)

    print("Saved confusion matrix to results/confusion_matrix_baseline.png")  

if __name__ == "__main__":
    main()