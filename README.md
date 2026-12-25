# WindGuard AI – Wind Turbine Defect Detection

An AI-powered wind turbine blade inspection prototype built using **YOLO26s, Python and Streamlit**. WindGuard AI detects potential surface defects in wind turbine blades from images and videos, helping demonstrate how computer vision can support wind turbine inspection workflows.

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.12-blue?logo=python](https://img.shields.io/badge/Python-3.12-blue?logo=python)" />   \<img src="[https://img.shields.io/badge/YOLO-Ultralytics-orange](https://img.shields.io/badge/YOLO-Ultralytics-orange)" />   \<img src="[https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)" />   \<img src="[https://img.shields.io/badge/Status-Prototype-yellow](https://img.shields.io/badge/Status-Prototype-yellow)" /> \</p>

## Project Overview

Wind turbines operate in challenging environmental conditions. Their blades can develop surface defects over time due to environmental exposure, contamination and material degradation.

Traditional inspection methods can require significant manual effort. WindGuard AI explores the use of deep learning and computer vision to automatically identify potential blade defects.

The project uses a custom-trained YOLO26s object detection model and a Streamlit interface that allows users to upload images or videos and visualize detected defects.

## Key Features

- **Image Detection:** Upload turbine images and identify potential defects.
- **Video Detection:** Process uploaded videos frame by frame.
- **Four Defect Categories:** Detects damage, dirt, erosion and pollution.
- **Confidence Threshold Control:** Adjust detection sensitivity.
- **Bounding Box Visualization:** View predicted defect locations.
- **Detection Summary:** Display detected classes and confidence scores.
- **Download Results:** Download annotated images and processed videos.

## Defect Categories

| Class     | Description                         |
| --------- | ----------------------------------- |
| Damage    | Visible surface damage              |
| Dirt      | Dirt accumulation on blade surfaces |
| Erosion   | Surface degradation and erosion     |
| Pollution | Surface contamination and deposits  |

## Model Information

| Property             | Details                    |
| -------------------- | -------------------------- |
| Model                | YOLO26s                    |
| Framework            | Ultralytics                |
| Parameters           | 9,466,728                  |
| GFLOPs               | 20.8                       |
| Number of Classes    | 4                          |
| Training Hardware    | NVIDIA RTX 4050 Laptop GPU |
| Training Environment | Python 3.12, PyTorch       |
| Dataset              | DTU Wind Turbine Dataset   |

### Dataset

The model was trained using the [DTU Wind Turbine Dataset](https://universe.roboflow.com/dtu-4hha9/wind-turbine-mpcbv).

The dataset contains annotated turbine images organized into training, validation and testing subsets.

The four detection classes are:

- Damage
- Dirt
- Erosion
- Pollution

## Model Performance

The following results were obtained during evaluation on the held-out test split.

| Metric         |  Test Result |
| -------------- | -----------: |
| Precision      |       77.31% |
| Recall         |       75.50% |
| mAP\@50        |       77.23% |
| mAP\@50–95     |       49.39% |
| Inference Time | 7.8 ms/image |

### Per-Class mAP\@50

| Defect Category | mAP\@50 |
| --------------- | ------: |
| Damage          |   61.9% |
| Dirt            |  100.0% |
| Erosion         |   62.9% |
| Pollution       |   84.1% |

*Note: The dirt class had only 15 instances in the test split, so its reported score should not be interpreted as evidence of robust generalisation.*

## Application Screenshots

Add your own prediction screenshots below to demonstrate the application.

### Image Detection

\<!-- Replace the image paths with your actual screenshots. -->



### Video Detection



### Detection Results



## Project Structure

```text
WindGuard-AI/
│
├── app.py
├── model.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
├── YOLO26s_V9/
│   ├── weights/
│   │   └── best.pt
│   └── training visuals/
│
└── assets/
    ├── image_prediction.png
    ├── video_prediction.png
    └── detection_results.png
```

The training dataset and temporary training outputs are excluded from the repository to avoid unnecessary storage requirements.

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd WindGuard-AI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your browser.

## Technologies Used

- **Python** – Core programming language.
- **YOLO26s** – Object detection model.
- **Ultralytics** – Model training and inference.
- **PyTorch** – Deep learning framework.
- **Streamlit** – Interactive web application.
- **OpenCV** – Video processing and frame handling.
- **NumPy** – Numerical operations.
- **Pandas** – Detection result organization.
- **Pillow** – Image processing.

## Limitations and Future Improvements

WindGuard AI is currently an experimental prototype and has not been validated for operational wind turbine maintenance.

Some limitations identified during testing include:

- Performance variation on real-world images from different sources.
- Lower detection confidence on images outside the training distribution.
- Occasional false-positive and missed detections.
- Differences in camera angles, lighting and defect appearance.

### Planned Improvements

- Expand the training dataset with diverse real-world RGB inspection images.
- Improve generalisation across different inspection environments.
- Investigate confidence calibration and false-positive reduction.
- Fine-tune the model using additional verified defect annotations.
- Perform more extensive independent real-world evaluation.

## Important Disclaimer

WindGuard AI is a computer vision demonstration project, not a certified industrial inspection system.

Its predictions should not be treated as professional engineering assessments or used as the sole basis for maintenance decisions. Real-world deployment would require extensive validation, expert verification and safety testing.

## Author

**Ashit**

Student | AI/ML & Computer Vision Enthusiast

This project was developed as a practical exploration of deep learning, object detection, model evaluation and application development.

---

*Built with Python, YOLO26s and Streamlit.*
