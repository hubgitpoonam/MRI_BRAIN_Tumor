import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np

# --- 1. Re-define the Architecture (Must match your training code) ---
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.cnn_model = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=6, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=5),
            nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5),
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=5))

        self.fc_model = nn.Sequential(
            nn.Linear(in_features=256, out_features=120),
            nn.Tanh(),
            nn.Linear(in_features=120, out_features=80),
            nn.Tanh(),
            nn.Linear(in_features=80, out_features=1))

    def forward(self, x):
        x = self.cnn_model(x)
        x = x.view(x.size(0), -1)
        x = self.fc_model(x)
        return torch.sigmoid(x)


# --- 2. Load the Model ---
import os

device = torch.device("cpu")  # Use CPU for UI deployment
model = SimpleCNN()

# Check if model file exists
model_path = "mri_model.pth"
if not os.path.exists(model_path):
    st.error(f"Model file '{model_path}' not found. Please train the model first and ensure the .pth file is in the project directory.")
    st.stop()

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# --- 3. Streamlit UI Elements ---
st.title(" MRI Brain Tumor Detector")
st.write("Upload an MRI scan to check for the presence of a tumor.")

uploaded_file = st.file_uploader("Choose an MRI image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display the uploaded image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded MRI Scan', use_column_width=True)

    # Preprocess the image to match training (128x128)
    preprocess = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        # Add normalization if you used it during training
    ])

    img_tensor = preprocess(image).unsqueeze(0)  # Add batch dimension

    # Make Prediction
    with torch.no_grad():
        prediction = model(img_tensor).item()

    # Display Results
    st.subheader("Result:")
    if prediction > 0.5:
        st.error(f"Prediction: TUMOR DETECTED (Confidence: {prediction:.2%})")
    else:
        st.success(f"Prediction: HEALTHY / NO TUMOR (Confidence: {(1 - prediction):.2%})")