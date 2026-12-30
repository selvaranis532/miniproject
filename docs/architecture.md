# System Architecture

## 1. Overview

The Rice Plant Disease Detection system follows a multi-stage AI pipeline to identify rice leaf diseases, estimate disease severity, and predict potential disease risks.

The proposed architecture combines computer vision, deep learning, and machine learning techniques.

## 2. Architecture Workflow

```text
Rice Field
    |
Fixed Camera
    |
Image Capture
    |
Image Preprocessing
    |
SAM - Leaf Segmentation
    |
YOLOv10n - Disease Spot Detection
    |
EfficientNet-B0 - Disease Classification
    |
Disease Severity Estimation
    |
Disease Result + Environmental Data
    |
LightGBM - Risk Prediction
    |
SHAP - Model Explanation
    |
Recommendation Engine
    |
Farmer Dashboard
    |
Alerts
```

## 3. Module Description

### Module 1: Image Acquisition

Rice leaf images are collected from the dataset. The proposed deployment uses a fixed camera to capture rice plant images in agricultural fields.

### Module 2: Image Preprocessing

Input images are prepared for model processing through image preprocessing operations.

### Module 3: Leaf Segmentation

The Segment Anything Model (SAM) identifies and segments rice leaf regions from input images.

### Module 4: Disease Spot Detection

YOLOv10n detects disease-affected regions and identifies the locations of disease spots.

### Module 5: Disease Classification

EfficientNet-B0 classifies the input rice leaf image into one of nine categories.

### Module 6: Disease Severity Estimation

Disease severity is estimated and categorised into:

- Healthy
- Very Early
- Moderate
- Severe

### Module 7: Disease Risk Prediction

LightGBM predicts potential disease risk using disease classification results and environmental factors such as temperature and humidity.

### Module 8: Model Explainability

SHAP explains the contribution of input features to the risk prediction.

### Module 9: Farmer Dashboard

The proposed dashboard presents disease classification, severity, risk information, explanations, recommendations, and alerts.

## 4. Technologies Used

| Component | Technology |
|---|---|
| Image Segmentation | SAM |
| Object Detection | YOLOv10n |
| Disease Classification | EfficientNet-B0 |
| Risk Prediction | LightGBM |
| Explainability | SHAP |
| Programming Language | Python |

## 5. Architecture Limitations

- Real-time fixed-camera deployment is a proposed enhancement.
- Real environmental sensor integration requires further development.
- Risk prediction requires validation using real-world agricultural data.
- The complete pipeline requires further field-level testing.