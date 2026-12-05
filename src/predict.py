"""
Command-line inference script for the bird species classifier.

Loads the trained baseline model, accepts an image path, and 
returns the top-three predicted bird species with confidence scores.
"""

import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from dataset import load_metadata
from model import BirdCNN

from sklearn.model_selection import train_test_split


MODEL_PATH = "results/bird_cnn_baseline.pth"
DATA_DIR = Path("data/raw/CUB_200_2011")


def main():
    
    samples = load_metadata()

    selected_labels = set(range(10, 20))

    selected_samples = [
        sample for sample in samples
        if sample["label"] in selected_labels
    ]

    # Recreate the same split used during training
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

    class_names_by_label = {
        sample["label"]: sample["class_name"]
        for sample in selected_samples
    }

    ordered_labels = sorted(selected_labels)

    true_species = None

    # Use a command-line image if one was provided.
    # Otherwise, use the first held-out test image.
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        example_sample = test_samples[0]
        image_path = DATA_DIR / "images" / example_sample["path"]
        true_species = example_sample["class_name"]

    if not image_path.exists():
        print(f"Could not find image: {image_path}")
        return

    evaluation_transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ]
    )

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    model = BirdCNN(num_classes=10).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
        )
    )

    model.eval()

    image = Image.open(image_path).convert("RGB")
    image_tensor = evaluation_transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=3,
        dim=1,
    )

    print("Image:", image_path)

    if true_species is not None:
        print("Actual species:", true_species)

    print("Top three predictions:")

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0],
    ):
        original_label = ordered_labels[index.item()]
        species_name = class_names_by_label[original_label]
        confidence = probability.item() * 100

        print(f"{species_name}: {confidence:.2f}%")


if __name__ == "__main__":
    main()