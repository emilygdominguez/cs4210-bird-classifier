import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

from model import BirdCNN


MODEL_PATH = "results/bird_cnn_baseline.pth"

SPECIES_NAMES = [
    "Red winged Blackbird",
    "Rusty Blackbird",
    "Yellow headed Blackbird",
    "Bobolink",
    "Indigo Bunting",
    "Lazuli Bunting",
    "Painted Bunting",
    "Cardinal",
    "Spotted Catbird",
    "Gray Catbird",
]


@st.cache_resource
def load_model():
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

    return model, device


st.title("Bird Species Classifier")

st.write(
    "Upload a bird photograph to receive the model's "
    "top-three species predictions."
)

uploaded_file = st.file_uploader(
    "Choose a bird image",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image")

    model, device = load_model()

    transform = transforms.Compose(
        [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
        ]
    )

    image_tensor = transform(image)
    image_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)

    top_probabilities, top_indices = torch.topk(
        probabilities,
        k=3,
        dim=1,
    )

    st.subheader("Top three predictions")

    for probability, index in zip(
        top_probabilities[0],
        top_indices[0],
    ):
        species_name = SPECIES_NAMES[index.item()]
        confidence = probability.item() * 100

        st.write(f"{species_name}: {confidence:.2f}%")