# Malaria RBC Classification and Explainability

## Project Overview

This project builds a deep learning pipeline to classify red blood cell (RBC) images into:

- Parasitized (malaria-infected)
- Uninfected (healthy)

The system combines a CNN-based classifier with Grad-CAM visual explanations so medical reviewers can inspect which image regions influenced model predictions.

The work is organized into:

- A training and evaluation notebook
- A production-style Streamlit app for interactive inference
- A model-loading verification script for compatibility checks

## Problem Statement

Microscopic malaria diagnosis is labor-intensive and depends on expert visual inspection. This project assists diagnosis by automating RBC image classification and providing interpretable output that can be validated by clinicians.

## Objectives

- Train a robust CNN for binary malaria classification
- Evaluate performance using standard metrics (accuracy, confusion matrix, ROC-AUC)
- Provide image-level prediction with confidence scores
- Add Grad-CAM explainability for transparent model behavior
- Package workflow so it is easy to run and demo

## Current Folder Structure

```
malaria_rbc_classifier/
	README.md
	streamlit_app.py
	verify_model_load.py
	malaria_cnn_training_and_explainability.ipynb
	malaria_cnn_final.h5
```

## File Guide

- `streamlit_app.py`: Interactive dashboard for notebook parsing, model inference, and Grad-CAM visualization.
- `verify_model_load.py`: Utility script to test loading `malaria_cnn_final.h5` (with fallback custom objects).
- `malaria_cnn_training_and_explainability.ipynb`: End-to-end notebook for dataset loading, preprocessing, training, evaluation, Grad-CAM, and model export.
- `malaria_cnn_final.h5`: Trained CNN model artifact used for inference.

## Model and Training Summary

### CNN Architecture

The notebook defines a multi-block CNN with:

- Convolution + BatchNorm layers
- MaxPooling for spatial downsampling
- Dropout for regularization
- Dense classifier with sigmoid output for binary prediction

### Data Pipeline

- Dataset source: Kaggle malaria cell images (NIH derived)
- Train/validation/test split: 80/10/10
- On-the-fly augmentation with rotation, shift, shear, zoom, flips
- Normalization to `[0, 1]`

### Training Utilities

- EarlyStopping
- ModelCheckpoint
- ReduceLROnPlateau

### Evaluation

- Batch-level accuracy
- Confusion matrix
- Classification report
- ROC curve and AUC

### Explainability

- Grad-CAM heatmaps generated from final convolutional layers
- Overlay visualization on original images for expert review

## Environment Setup

Recommended Python version: 3.9 to 3.11

Install dependencies (minimum required for app + notebook execution):

```bash
pip install -r requirements.txt
```

## How to Run

### 1. Verify model can be loaded

```bash
python verify_model_load.py
```

Expected outcome:

- Native model load succeeds, or
- Fallback custom-object load succeeds

### 2. Run interactive Streamlit app

```bash
streamlit run streamlit_app.py
```

In the app:

1. Upload `malaria_cnn_training_and_explainability.ipynb`
2. Go to Live Predictor
3. Use default model path `malaria_cnn_final.h5` or upload model manually
4. Upload a cell image (`png/jpg/jpeg`)
5. Optionally enable image enhancement for noisy samples
6. Review predicted class, confidence, and Grad-CAM output

### 3. Reproduce training from notebook (optional)

Open and run:

- `malaria_cnn_training_and_explainability.ipynb`

Important notes for local (non-Colab) runs:

- Replace/remove Colab-specific cells (`from google.colab import files`, `files.upload()`).
- Ensure Kaggle authentication is configured before dataset download via `kagglehub`.

## Expected Outputs

- Trained model file: `malaria_cnn_final.h5`
- Evaluation visualizations: accuracy/loss plots, confusion matrix, ROC-AUC
- Explainability panels: original image, Grad-CAM heatmap, overlay image

## Limitations and Improvement Roadmap

Current implementation includes augmentation and explainability, but can be improved further for clinical robustness:

- Add explicit class imbalance handling (`class_weight`, focal loss, weighted sampling)
- Add noise-robust preprocessing (for example CLAHE/denoising)
- Add calibration and threshold tuning for deployment safety
- Add external validation and error analysis by parasite stage

## Disclaimer

This project is for research and educational prototyping. It is not a certified medical device and must not be used as the sole basis for clinical diagnosis.
