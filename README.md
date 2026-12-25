# WindGuard AI — Wind Turbine Defect Detection

An AI-powered wind turbine blade defect detection system built using **YOLO26s, Python, and Streamlit**. WindGuard AI detects and identifies four types of blade defects from images and videos using computer vision.

## Live Demo

**Try the application:** [WindGuard AI — Streamlit App](https://windguard-kcahqgjqqzy5dbvsuakqtu.streamlit.app/)

## Project Overview

Wind turbines operate in challenging environmental conditions. Their blades can develop defects such as physical damage, erosion, dirt accumulation, and pollution. Detecting these defects early can help support maintenance planning and reduce the risk of further deterioration.

WindGuard AI uses a custom-trained YOLO26s object detection model to identify and locate these defects in uploaded images and videos.

## Features

- Image-based defect detection
- Video-based defect detection
- Detection of four defect categories
- Bounding boxes and confidence scores
- Adjustable detection confidence threshold
- Class-wise detection counts
- Annotated image and video outputs
- Downloadable detection results
- Interactive Streamlit web interface

## Supported Defect Classes

| Class | Description |
|---|---|
| `damage` | Visible physical damage to the blade |
| `dirt` | Dirt or dust accumulation |
| `erosion` | Surface deterioration or erosion |
| `pollution` | Pollution-related surface contamination |

## Application Screenshots

### Application Interface

![WindGuard AI - Main Interface](assets/UI_1.png)

![WindGuard AI - Detection Interface](assets/UI_2.png)

### Image Detection

![WindGuard AI - Image Detection](assets/image_prediction.png)

### Video Detection

**Note:** The demonstration below uses an AI-generated synthetic video because a suitable real-world video was unavailable. Detection results on synthetic footage may differ from those on real-world turbine footage.

![WindGuard AI - Video Detection Demo](assets/video_prediction.gif)

[Watch or download the full video](assets/video_prediction.mp4)

### Detection Results

Example of the detection interface and its results.

![WindGuard AI - Detection Results](assets/detection_results.png)

## Model Predictions

The following examples show predictions made by the trained YOLO26s model on images from the held-out test dataset.

| Prediction 1 | Prediction 2 |
|---|---|
| ![Prediction 1](assets/test_prediction_1.png) | ![Prediction 2](assets/test_prediction_2.png) |

| Prediction 3 | Prediction 4 |
|---|---|
| ![Prediction 3](assets/test_prediction_3.png) | ![Prediction 4](assets/test_prediction_4.png) |

| Prediction 5 | Prediction 6 |
|---|---|
| ![Prediction 5](assets/test_prediction_5.png) | ![Prediction 6](assets/test_prediction_6.png) |

## Model Performance

The model was evaluated on the held-out test dataset.

| Metric | Result |
|---|---:|
| Precision | 77.31% |
| Recall | 75.50% |
| mAP@50 | 77.23% |
| mAP@50–95 | 49.39% |
| Test inference time | 7.8 ms/image (RTX 4050 GPU) |

### Class-wise mAP@50

| Defect Class | mAP@50 |
|---|---:|
| Damage | 61.9% |
| Dirt | 100.0% |
| Erosion | 62.9% |
| Pollution | 84.1% |

**Note:** The dirt class had only 15 instances in the test set, so its 100% score should be interpreted cautiously. These metrics represent performance on the available test dataset and do not guarantee equivalent real-world performance.

The reported inference time was measured locally using an NVIDIA RTX 4050 GPU. Performance may differ on other hardware, including the CPU-based cloud deployment.

## Training Results

### Confusion Matrix

![Confusion Matrix](assets/confusion_matrix.svg)

### Training Performance

![Training Results](assets/results.svg)

### Precision-Recall Curve

![Precision Recall Curve](assets/BoxPR_curve.svg)

## Model Details

| Property | Details |
|---|---|
| Model | YOLO26s |
| Framework | Ultralytics |
| Task | Object Detection |
| Parameters | 9,466,728 |
| GFLOPs | 20.8 |
| Number of classes | 4 |
| Best checkpoint | `YOLO26s_V9/weights/best.pt` |
| Maximum training epochs | 80 |
| Actual training epochs | 76 (early stopping) |

## Dataset

The project uses the **DTU Wind Turbine dataset** hosted on Roboflow Universe.

- Dataset: [Wind Turbine Dataset — Roboflow Universe](https://universe.roboflow.com/dtu-4hha9/wind-turbine-mpcbv)
- Dataset splits: Training, Validation, and Testing
- Annotation format: YOLO

The dataset contains annotations for the four defect categories supported by the model.

## Tech Stack

- Python
- PyTorch
- Ultralytics YOLO26
- OpenCV
- Streamlit
- NumPy
- Pandas
- Pillow

## Project Structure

```text
WindGuard/
│
├── models/
│
├── YOLO26s_V9/
│   └── weights/
│       └── best.pt
│
├── assets/
│   ├── image_prediction.png
│   ├── video_prediction.gif
│   ├── video_prediction.mp4
│   ├── detection_results.png
│   │
│   ├── UI_1.png
│   ├── UI_2.png
│   │
│   ├── test_prediction_1.png
│   ├── test_prediction_2.png
│   ├── test_prediction_3.png
│   ├── test_prediction_4.png
│   ├── test_prediction_5.png
│   ├── test_prediction_6.png
│   │
│   ├── confusion_matrix.svg
│   ├── results.svg
│   └── BoxPR_curve.svg
│
├── app.py
├── model.ipynb
├── requirements.txt
├── packages.txt
├── .gitignore
└── README.md
```

*The local dataset, environment files, and training outputs may be excluded from the public repository. The trained `best.pt` checkpoint must be available at the specified path for the application to run.*

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/ashit0907/WindGuard.git
cd WindGuard
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux/macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Verify the model checkpoint

Ensure that the trained model file exists at:

```text
YOLO26s_V9/weights/best.pt
```

The application requires this checkpoint to perform inference.

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## Limitations

- Model performance depends on the quality and diversity of the training data.
- Some defect categories may be harder to detect than others.
- The dirt class has limited test-set examples, so its reported score needs further validation.
- Performance on real-world turbine images may differ due to lighting, weather, camera angle, and image quality.
- Synthetic video demonstrations do not establish real-world detection performance.
- This project is an AI-assisted detection tool and should not replace professional turbine inspection.

## Future Improvements

- Expand the dataset with more real-world turbine images.
- Improve detection performance for damage and erosion.
- Evaluate the model on additional independent datasets.
- Explore deployment on edge devices for field inspection.
- Add defect severity estimation and maintenance reporting.

## Author

**Ashit**

GitHub: [@ashit0907](https://github.com/ashit0907)

---

If you find this project interesting, consider giving the repository a star!