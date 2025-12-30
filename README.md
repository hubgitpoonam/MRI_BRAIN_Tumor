# Brain MRI Tumor Detection

A deep learning-based web application for detecting brain tumors in MRI scans using a Convolutional Neural Network (CNN) built with PyTorch and Streamlit.

## Overview

This project uses a custom CNN model to classify MRI brain scans as either containing a tumor or being healthy. The model is deployed through an interactive Streamlit web interface that allows users to upload MRI images and receive real-time predictions.

## Features

- **Deep Learning Model**: Custom SimpleCNN architecture built with PyTorch
- **Interactive Web Interface**: User-friendly Streamlit app for easy image upload and prediction
- **Real-time Predictions**: Instant tumor detection with confidence scores
- **Visual Feedback**: Displays uploaded images alongside prediction results

## Project Structure

```
Brain_MRI_Tumor_detection/
├── app.py                          # Streamlit web application
├── mri_model.pth                   # Trained model weights
├── requirements.txt                # Python dependencies
├── data/
│   └── brain_tumor_dataset/       # Training dataset
└── Brain_MRI_Tumor_Detection/
    └── Class-MRI-Brain-Tumor-Detector.ipynb  # Model training notebook
```

## Model Architecture

The SimpleCNN model consists of:

**Convolutional Layers:**
- Conv2D (3 -> 6 channels, kernel size: 5)
- Tanh activation
- AvgPool2D (kernel size: 2, stride: 5)
- Conv2D (6 -> 16 channels, kernel size: 5)
- Tanh activation
- AvgPool2D (kernel size: 2, stride: 5)

**Fully Connected Layers:**
- Linear (256 -> 120)
- Tanh activation
- Linear (120 -> 80)
- Tanh activation
- Linear (80 -> 1)
- Sigmoid activation (output)

**Input:** 128x128 RGB images
**Output:** Binary classification (Tumor/No Tumor)

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Brain_MRI_Tumor_detection
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Web Application

1. Make sure you're in the project directory and your virtual environment is activated

2. Start the Streamlit app:
```bash
streamlit run app.py
```

3. Open your web browser and navigate to the displayed URL (typically `http://localhost:8501`)

4. Upload an MRI brain scan image (JPG, JPEG, or PNG format)

5. View the prediction results with confidence score

### Training the Model

To train the model from scratch:

1. Prepare your dataset in the `data/brain_tumor_dataset/` directory

2. Open and run the Jupyter notebook:
```bash
jupyter notebook Brain_MRI_Tumor_Detection/Class-MRI-Brain-Tumor-Detector.ipynb
```

3. The trained model will be saved as `mri_model.pth`

## Dependencies

Key dependencies include:
- **PyTorch**: Deep learning framework
- **Streamlit**: Web application framework
- **Pillow**: Image processing
- **torchvision**: Computer vision utilities
- **NumPy**: Numerical computations

See [requirements.txt](requirements.txt) for the complete list of dependencies.

## How It Works

1. **Image Upload**: User uploads an MRI scan through the Streamlit interface
2. **Preprocessing**: Image is resized to 128x128 and converted to tensor format
3. **Prediction**: Model processes the image and outputs a probability score
4. **Result Display**:
   - Score > 0.5: Tumor detected
   - Score ≤ 0.5: Healthy/No tumor

## Model Performance

The model uses sigmoid activation for binary classification with a threshold of 0.5. Confidence scores are displayed as percentages to help users understand the model's certainty.

## Notes

- This application is for educational and research purposes only
- Always consult with medical professionals for actual diagnosis
- The model requires the `mri_model.pth` file to be present in the project directory

## Future Improvements

- Add support for multi-class tumor classification
- Implement data augmentation for better generalization
- Add model interpretability features (e.g., Grad-CAM visualizations)
- Improve UI/UX with additional features
- Deploy to cloud platform for wider accessibility

## License

This project is available for educational purposes.

## Acknowledgments

- Dataset: Brain MRI Tumor Detection Dataset
- Framework: PyTorch and Streamlit communities
