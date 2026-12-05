"""
Streamlit interface for the bird species classifier.

This app accepts an uploaded bird photograph, applies the same
preprocessing used by the baseline model, and displays the model's
top-three species predictions with confidence scores.
"""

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


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700&display=swap');

    .stApp {
        background-color: #DCEEFF;
        font-family: 'Fraunces', Georgia, serif;
    }

    .stApp p,
    .stApp label,
    .stApp input,
    .stApp h1,
    .stApp h2,
    .stApp h3 {
        font-family: 'Fraunces', Georgia, serif !important;
    }

    .app-title {
        color: #17324D !important;
        -webkit-text-fill-color: #17324D;
        font-family: 'Fraunces', Georgia, serif;
        font-size: 3rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }

    .results-title,
    .prediction {
        color: #17324D !important;
        font-family: 'Fraunces', Georgia, serif;
    }

    .results-title {
        font-size: 1.6rem;
        font-weight: 700;
        margin-top: 1rem;
        white-space: nowrap;
    }

    .prediction {
        font-size: 1.2rem;
        font-weight: 600;
        margin: 1rem 0;
    }

    .confidence-track {
        background-color: #F3D6DF;
        border-radius: 999px;
        height: 12px;
        margin: -0.5rem 0 1.5rem;
        overflow: hidden;
        width: 100%;
    }

    .confidence-fill {
        background-color: #A83D62;
        border-radius: 999px;
        height: 100%;
    }

    [data-testid="stFileUploader"] section {
        background-color: #F3D6DF;
        border: 1px solid #D59AAF;
        color: #17324D !important;
    }

    [data-testid="stFileUploader"] button {
        background-color: #F3D6DF;
        color: #17324D !important;
        border: 1px solid #D59AAF;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #17324D !important;
    }

    h2, h3, p, label {
        color: #17324D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


st.markdown(
    '<h1 class="app-title">Bird Species Classifier</h1>',
    unsafe_allow_html=True,
)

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

    image_column, results_column = st.columns([1.2, 1])

    with image_column:
        st.image(image, caption="Uploaded image")

    with results_column:
        st.markdown(
            '<div class="results-title">Top three predictions</div>',
            unsafe_allow_html=True,
        )

        for probability, index in zip(
            top_probabilities[0],
            top_indices[0],
        ):
            species_name = SPECIES_NAMES[index.item()]
            confidence = probability.item() * 100

            st.markdown(
                f'<div class="prediction">'
                f'{species_name}: {confidence:.2f}%'
                f'</div>',
                unsafe_allow_html=True,
            )

            st.markdown(
                f'<div class="confidence-track">'
                f'<div class="confidence-fill" '
                f'style="width: {confidence:.2f}%;"></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
