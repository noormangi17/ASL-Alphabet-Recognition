<h1 align="center">🤟 ASL Alphabet Recognition</h1>
<p align="center">
  <b>Real-time American Sign Language (A–Z) recognition from a webcam using MediaPipe hand landmarks and classical machine learning.</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="MediaPipe" src="https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-0097A7">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-Classical%20ML-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-GPL--2.0-blue">
</p>

---

## 📖 Overview

Most hearing people do not understand American Sign Language (ASL). This project recognises the **static ASL alphabet (A–Z)** from a live webcam feed and shows the predicted letter with a confidence score.

Instead of training a deep network on raw pixels, we:

1. extract **21 hand landmarks** (42 numeric features: x, y) with **MediaPipe**, and
2. classify them with **classical machine learning** models.

This makes the system lightweight (runs on a normal CPU), independent of background and lighting, and easy to evaluate properly.

This work is a course project for **Machine Learning (BS-V, Fall 2026), Sukkur IBA University**, and follows the approach of
*Viswanath Sarma Ch et al. (2025), "Real-Time Recognition of American Sign Language Using Mediapipe and Machine Learning Techniques"*.

## ✨ Features

- 🖐️ Hand landmark extraction with MediaPipe (`hand_landmarker.task`)
- 🤖 Five models compared: Dummy baseline, Logistic Regression, KNN, SVM (RBF), Random Forest
- 📊 Evaluation beyond accuracy: macro/weighted Precision, Recall, F1, confusion matrix, error analysis
- 🔒 Leakage-aware pipeline: stratified split first, scaler fitted on training data only
- 🎥 Real-time webcam prediction with confidence score
- 💾 Trained models saved with Joblib (`.pkl`)

## 🧭 Pipeline

```mermaid
flowchart LR
    A[Kaggle ASL images] --> B[MediaPipe HandLandmarker<br/>21 landmarks]
    B --> C[landmarks_data/<br/>42 features + label]
    C --> D[Stratified 80/20 split]
    D --> E[Pipeline: Scaler + Classifier]
    E --> F[Evaluation<br/>Acc, P, R, F1, CM]
    E --> G[models/*.pkl]
    G --> H[Real-time webcam app<br/>asl_local.py]
```

## 📁 Project structure

```
.
├── extract_landmarks.py     # images -> MediaPipe landmarks -> CSV
├── train_models.py          # split, train, evaluate, save models
├── asl_local.py             # real-time webcam application
├── hand_landmarker.task     # MediaPipe hand landmark model
├── landmarks_data/          # extracted landmark dataset
├── models/                  # trained models (.pkl)
├── report/
│   └── ASL_Project_Report.pdf
├── requirements.txt
└── README.md
```

## 🚀 Getting started

### 1. Clone the repository

```bash
git clone https://github.com/noormangi17/ASL-Alphabet-Recognition.git
cd ASL-Alphabet-Recognition
```

### 2. Create an environment and install dependencies

```bash
conda create -n asl python=3.10 -y
conda activate asl
pip install -r requirements.txt
```

### 3. (Optional) Rebuild the dataset and models from scratch

Download the [ASL Alphabet dataset from Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) and place the letter folders where `extract_landmarks.py` expects them, then run:

```bash
python extract_landmarks.py   # creates landmarks_data/
python train_models.py        # trains, evaluates and saves models/
```

### 4. Run the real-time recogniser

```bash
python asl_local.py
```

Show a hand sign (A–Z) to the webcam and the predicted letter appears on screen. Press the key shown in the app window (usually `Esc` or `q`) to quit.

## 🧪 Method in brief

| Step | Details |
|------|---------|
| Dataset | ASL Alphabet (Kaggle), 87,000 images, 200×200 px; letters A–Z used |
| Features | 21 MediaPipe landmarks × (x, y) = **42 features** |
| Split | Stratified **80 / 20**, fixed random seed |
| Preprocessing | Scaling inside a scikit-learn `Pipeline`, fitted on training data only |
| Models | Dummy (baseline), Logistic Regression, KNN, SVM (RBF), Random Forest |
| Metrics | Accuracy, macro & weighted Precision / Recall / F1, confusion matrix |

## 📈 Results

Test-set results (20 % hold-out, 6,240 test samples, 240 per letter):

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|:--------:|:---------:|:------:|:--------:|
| **K-Nearest Neighbors** | **98.37 %** | **98.39 %** | **98.37 %** | **98.37 %** |
| Random Forest | 98.30 % | 98.31 % | 98.30 % | 98.30 % |
| Logistic Regression | 98.09 % | 98.13 % | 98.09 % | 98.10 % |
| SVM (RBF) | 98.04 % | 98.08 % | 98.04 % | 98.04 % |
| Decision Tree | 96.25 % | 96.26 % | 96.25 % | 96.25 % |
| Baseline (Most Frequent) | 3.85 % | 0.15 % | 3.85 % | 0.28 % |

KNN performed best, with Random Forest, Logistic Regression and SVM within about 0.3 %. The hardest letters for all models are **M** and **N** (F1 ≈ 0.90–0.92), which look very similar in 2D landmarks.

For reference, the paper this project follows reports 98.83 % accuracy with Random Forest on a 26,000-sample landmark dataset. See [`report/ASL_Project_Report.pdf`](report/ASL_Project_Report.pdf) for the full evaluation, error analysis and leakage audit.
## ⚠️ Limitations

- Recognises **static** letters only (J and Z involve motion in real ASL).
- One hand, 2D coordinates (x, y) only.
- The Kaggle dataset has limited signer diversity, so accuracy on new people and new rooms may be lower than the test score.

## 🔮 Future work

- Wrist-relative / scale-normalised landmarks, z-coordinate and joint-angle features
- Signer-independent evaluation
- Dynamic letters and word-level recognition, text-to-speech output
- Web deployment

## 📚 References

1. Viswanath Sarma Ch et al. (2025). *Real-Time Recognition of American Sign Language Using Mediapipe and Machine Learning Techniques.* Journal of Information Systems Engineering and Management, 10(3).
2. ASL Alphabet Dataset, Kaggle: <https://www.kaggle.com/datasets/grassknoted/asl-alphabet>
3. MediaPipe Hand Landmarker: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker>

## 👥 Team

| Name | Role |
|------|------|
| _Fateh Noor_ | Team Lead |
| _Shabab Zahra_ | Member |


Course instructor: **Dr Zakriya**, Sukkur IBA University.

## 📄 License

The ASL Alphabet dataset is licensed under GPL-2.0. Check the licence of the dataset and of MediaPipe before redistributing data or models.
