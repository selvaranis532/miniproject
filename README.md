# Rice-Plant-Disease-Detection

**Deep Learning-Based Early Detection and Classification of Rice Plant Diseases**

An AI-based agricultural disease detection system that combines image segmentation, object detection, deep learning classification, disease severity estimation, and machine learning-based risk prediction to support early identification of rice plant diseases.

## Project Overview

Rice is one of the major food crops, but various plant diseases can affect crop health and agricultural productivity. Early identification of these diseases can help farmers take appropriate preventive measures.

This project develops a deep learning-based approach for detecting and classifying rice plant diseases from leaf images.

The proposed pipeline integrates multiple AI techniques:

- **SAM:** Rice leaf segmentation.
- **YOLOv10n:** Disease spot detection.
- **EfficientNet-B0:** Rice disease classification.
- **LightGBM:** Disease risk prediction.
- **SHAP:** Model prediction explanation.

The system also includes disease severity estimation and a farmer-oriented dashboard concept for presenting results and recommendations.

## Project Objectives

1. Detect rice plant diseases using leaf images.
2. Segment leaf regions using the Segment Anything Model.
3. Detect disease spots using YOLOv10n.
4. Classify rice diseases using EfficientNet-B0.
5. Estimate disease severity.
6. Predict potential disease risks using environmental factors.
7. Explain risk predictions using SHAP.
8. Support farmers through recommendations and alerts.

## System Architecture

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
Severity Estimation
    |
Disease Result + Sensor Data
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

## Repository Structure

```text
Rice-Plant-Disease-Detection/
│
├── notebooks/
│   └── Rice_Disease_Full_Pipeline_Final.ipynb
│
├── src/
│   └── README.md
│
├── dataset/
│   └── README.md
│
├── models/
│   └── README.md
│
├── results/
│   └── README.md
│
├── docs/
│   └── README.md
│
├── screenshots/
│
├── tests/
│
├── README.md
├── requirements.txt
└── .gitignore
```

*Note: Some folders are reserved for organising the project files. Their contents will be added as development progresses.*

## Technologies and Tools

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development and model execution |
| PyTorch | Deep learning framework |
| SAM | Leaf segmentation |
| YOLOv10n | Disease spot detection |
| EfficientNet-B0 | Disease classification |
| LightGBM | Risk prediction |
| SHAP | Model explainability |
| OpenCV | Image preprocessing |
| NumPy | Numerical processing |
| Pandas | Data handling |
| Matplotlib | Visualization |
| Gradio | Dashboard interface, where implemented |

## Dataset Information

**Dataset Name:** Rice Leaf Diseases Dataset

**Dataset Source:** Kaggle

**Dataset Identifier:** `yusufmurtaza01/rice-leaf-diseases`

The dataset contains nine rice leaf categories.

| No. | Disease Class |
|---:|---|
| 1 | BacterialLeafBlight |
| 2 | BrownSpot |
| 3 | Healthy |
| 4 | Hispa |
| 5 | LeafBlast |
| 6 | LeafScald |
| 7 | LeafSmut |
| 8 | NarrowBrownLeafSpot |
| 9 | NeckBlast |

**Dataset Distribution**

| Category | Number of Images |
|---|---:|
| Training | 6,935 |
| Validation | 1,730 |
| Total | 8,665 |

The dataset was used for image preprocessing and model development.

## AI Models and Implementation

### 1. Segment Anything Model (SAM)

SAM is used to segment rice leaf regions from input images. This helps isolate the relevant leaf area for further processing.

### 2. YOLOv10n – Disease Spot Detection

YOLOv10n is used to detect disease-affected regions and identify the locations of disease spots in rice leaf images.

### 3. EfficientNet-B0 – Disease Classification

EfficientNet-B0 is used to classify rice leaf images into nine categories, including healthy and diseased classes.

### 4. Disease Severity Estimation

The system estimates disease severity based on detected disease regions.

Severity categories:

- Healthy
- Very Early
- Moderate
- Severe

### 5. LightGBM – Disease Risk Prediction

LightGBM is used to predict potential disease risk by considering disease classification results and environmental factors such as temperature and humidity.

### 6. SHAP – Model Explainability

SHAP is used to explain how different input features contribute to the model's risk prediction.

## Model Evaluation Results

The following results were obtained during model evaluation.

### EfficientNet-B0

| Evaluation Metric | Result |
|---|---:|
| Validation Accuracy | 97.46% |

### YOLOv10n

| Evaluation Metric | Result |
|---|---:|
| Precision | 77.8% |
| Recall | 68.3% |
| mAP@50 | 74.3% |
| mAP@50-95 | 48.2% |

### LightGBM

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 81.8% |

**Evaluation Notes:**

- EfficientNet-B0 accuracy represents validation performance on the prepared dataset.
- YOLOv10n metrics are from the available validation evaluation.
- LightGBM evaluation uses synthetic environmental sensor values. Therefore, its accuracy does not establish real-world field prediction performance.
- These results should be interpreted according to their respective evaluation datasets and conditions.

## Prerequisites

The project was developed using Google Colab.

Requirements:

- Python 3.x
- Google Colab
- Internet connection for dataset and model downloads
- Required Python libraries
- Sufficient runtime resources for deep learning model execution

## Installation and Execution

### Step 1: Open the Notebook

Open the project notebook:

`notebooks/Rice_Disease_Full_Pipeline_Final.ipynb`

The notebook can be opened using Google Colab.

### Step 2: Install Dependencies

Install the Python libraries required by the notebook.

The exact dependencies will be listed in `requirements.txt`.

### Step 3: Load the Dataset

Download and load the rice leaf disease dataset.

### Step 4: Execute the Pipeline

Run the notebook cells in sequence to perform:

1. Dataset loading.
2. Image preprocessing.
3. Leaf segmentation.
4. Disease spot detection.
5. Disease classification.
6. Severity estimation.
7. Disease risk prediction.
8. SHAP-based explanation.
9. Result visualization.

### Step 5: Evaluate the Models

Review the model evaluation metrics and generated outputs.

## Proposed Farmer Dashboard

The proposed farmer dashboard is designed to present:

- Rice leaf image information.
- Predicted disease category.
- Disease severity level.
- Disease risk prediction.
- SHAP-based explanations.
- Disease management recommendations.
- Alerts.

## Current Limitations

- The current implementation is primarily based on dataset images.
- Environmental sensor values used for LightGBM evaluation are synthetic.
- Real-field camera deployment requires hardware integration and field testing.
- Real-world performance needs to be evaluated using actual agricultural field data.
- Disease recommendations require further validation with agricultural expertise.

## Future Enhancements

1. Integrate a fixed camera for continuous rice field monitoring.
2. Connect temperature and humidity sensors.
3. Improve disease severity estimation.
4. Validate risk prediction using real environmental data.
5. Improve the farmer dashboard.
6. Introduce real-time disease alerts.
7. Conduct field-level testing.

## Project Status

**Prototype Development and Evaluation**

The project includes dataset preparation, image preprocessing, model implementation, and evaluation. Further development is planned for real-time monitoring and field-level validation.

## Project Information

| Category | Details |
|---|---|
| Project Title | Deep Learning-Based Early Detection and Classification of Rice Plant Diseases |
| Domain | Artificial Intelligence and Machine Learning |
| Subdomain | Deep Learning |
| Application | Smart Agriculture |
| Programming Language | Python |
| Development Platform | Google Colab |

