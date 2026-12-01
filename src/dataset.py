from pathlib import Path
from PIL import Image
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

# Location of the extracted CUB dataset
DATA_DIR = Path("data/raw/CUB_200_2011")


def load_metadata():
    """Read the CUB image paths, labels, species names, and bounding boxes."""

    # Load species names
    class_names = {}

    with open(DATA_DIR / "classes.txt", "r") as file:
        for line in file:
            class_id, class_name = line.strip().split(" ", 1)
            class_name = class_name.split(".", 1)[1]
            class_names[int(class_id)] = class_name.replace("_", " ")

    # Load image paths
    image_paths = {}

    with open(DATA_DIR / "images.txt", "r") as file:
        for line in file:
            image_id, image_path = line.strip().split(" ", 1)
            image_paths[int(image_id)] = image_path

    # Load species labels
    image_labels = {}

    with open(DATA_DIR / "image_class_labels.txt", "r") as file:
        for line in file:
            image_id, class_id = line.strip().split()
            image_labels[int(image_id)] = int(class_id)

    # Load bounding boxes
    bounding_boxes = {}

    with open(DATA_DIR / "bounding_boxes.txt", "r") as file:
        for line in file:
            values = line.strip().split()
            image_id = int(values[0])
            x, y, width, height = map(float, values[1:])
            bounding_boxes[image_id] = (x, y, width, height)

    # Combine the information for each image
    samples = []

    for image_id in image_paths:
        samples.append(
            {
                "image_id": image_id,
                "path": image_paths[image_id],
                "label": image_labels[image_id],
                "class_name": class_names[image_labels[image_id]],
                "bounding_box": bounding_boxes[image_id],
            }
        )

    return samples

class BirdDataset(Dataset):
    def __init__(self, samples, transform=None, crop_bird=False, label_to_index=None):
        self.samples = samples
        self.transform = transform
        self.crop_bird = crop_bird
        self.label_to_index = label_to_index

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]

        image_path = DATA_DIR / "images" / sample["path"]
        image = Image.open(image_path).convert("RGB")

        if self.crop_bird:
            x, y, width, height = sample["bounding_box"]
            crop_box = (x, y, x + width, y + height)
            image = image.crop(crop_box)

        if self.transform is not None:
            image = self.transform(image)

        label = self.label_to_index[sample["label"]]

        return image, label


def main():
    samples = load_metadata()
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

    print("Training images:", len(train_samples))
    print("Validation images:", len(validation_samples))
    print("Test images:", len(test_samples))

    print("Selected images:", len(selected_samples))

    label_counts = Counter(
        sample["class_name"] for sample in selected_samples
    )

    print("Images per selected species:")
    for species, count in sorted(label_counts.items()):
        print(f"{species}: {count}")

    print("Number of images:", len(samples))
    print("First sample:")
    print(samples[0])

    train_transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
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
        crop_bird=True,
        label_to_index=label_to_index,
    )

    validation_dataset = BirdDataset(
        validation_samples,
        transform=evaluation_transform,
        crop_bird=True,
        label_to_index=label_to_index,
    )

    test_dataset = BirdDataset(
        test_samples,
        transform=evaluation_transform,
        crop_bird=True,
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

    images, labels = next(iter(train_loader))

    print("Batch image shape:", images.shape)
    print("Batch label shape:", labels.shape)

    print("Training dataset size:", len(train_dataset))
    print("Validation dataset size:", len(validation_dataset))
    print("Test dataset size:", len(test_dataset))

    image_tensor, label = train_dataset[0]

    print("Training image tensor shape:", image_tensor.shape)
    print("Training image label:", label)

    # Open the first image
    first_sample = samples[0]
    image_path = DATA_DIR / "images" / first_sample["path"]
    image = Image.open(image_path).convert("RGB")

    # Convert the bounding box into crop coordinates
    x, y, width, height = first_sample["bounding_box"]
    crop_box = (x, y, x + width, y + height)

    cropped_image = image.crop(crop_box)

    # Save the cropped image for inspection
    output_path = Path("results/first_crop.jpg")
    output_path.parent.mkdir(exist_ok=True)
    cropped_image.save(output_path)

    print("Original image size:", image.size)
    print("Saved cropped image to:", output_path)


if __name__ == "__main__":
    main()