import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
from PIL import Image
import streamlit as st


class SimpleCNN(nn.Module):
    """Two-layer convolutional neural network for 10-class herbal leaf classification."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu1 = nn.ReLU()
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu2 = nn.ReLU()
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(in_features=32 * 56 * 56, out_features=128)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool1(self.relu1(self.conv1(x)))
        x = self.maxpool2(self.relu2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu3(self.fc1(x))
        return self.fc2(x)


CLASS_INDEX_TO_NAME = {
    0: "Belimbing Wuluh",
    1: "Jambu Biji",
    2: "Jeruk Nipis",
    3: "Kemangi",
    4: "Lidah Buaya",
    5: "Nangka",
    6: "Pandan",
    7: "Pepaya",
    8: "Seledri",
    9: "Sirih",
}

TRANSFORM = Compose([
    Resize((224, 224)),
    ToTensor(),
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_cnn_model(weights_path: str) -> SimpleCNN:
    """Load pre-trained PyTorch SimpleCNN weights once and cache the model."""
    model = SimpleCNN(num_classes=len(CLASS_INDEX_TO_NAME))
    state_dict = torch.load(weights_path, map_location=torch.device("cpu"))
    model.load_state_dict(state_dict)
    model.eval()
    return model


def main() -> None:
    st.set_page_config(page_title="Herbal Leaf Classification", layout="centered")
    st.title("Herbal Leaf Classification (PyTorch CNN)")
    st.write("Upload a leaf image to classify it across 10 Indonesian herbal leaf classes.")

    weights_path = os.path.join("models", "leaf_cnn_weights.pth")
    if not os.path.exists(weights_path):
        st.error(f"Model weights not found at `{weights_path}`.")
        return

    uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is None:
        return

    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Leaf Image", use_container_width=True)

    model = load_cnn_model(weights_path)
    input_batch = TRANSFORM(image).unsqueeze(0)

    start_time = time.time()
    with torch.no_grad():
        logits = model(input_batch)
        probabilities = F.softmax(logits[0], dim=0)
    execution_time = time.time() - start_time

    top_prob, top_idx = torch.max(probabilities, dim=0)
    predicted_label = CLASS_INDEX_TO_NAME.get(top_idx.item(), f"Unknown Class {top_idx.item()}")

    st.success(f"**Prediction:** {predicted_label}")
    st.write(f"**Confidence:** {top_prob.item() * 100:.2f}%")
    st.write(f"**Inference Time:** {execution_time:.4f} seconds")

    top3_probs, top3_indices = torch.topk(probabilities, k=3)
    st.subheader("Top-3 Class Probabilities")
    for prob, idx in zip(top3_probs, top3_indices):
        name = CLASS_INDEX_TO_NAME.get(idx.item(), f"Class {idx.item()}")
        st.write(f"- {name}: {prob.item() * 100:.2f}%")


if __name__ == "__main__":
    main()
