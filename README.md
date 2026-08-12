# Classification — Social Network Ads

Classification project predicting ad-purchase behavior on the Social Network Ads dataset, comparing multiple ML models.

## Contents

- `classification_project.py` — Python script for preprocessing and model training
- `classification_project.ipynb` — Jupyter notebook version with outputs
- `social_network_ads.xls` — dataset used in the analysis

## Overview

This project covers:
- Data preprocessing (encoding, scaling, handling class imbalance with oversampling, PCA)
- Model training and comparison across several classifiers:
  - K-Nearest Neighbors
  - Logistic Regression
  - Naive Bayes
  - Random Forest
  - Support Vector Machine (SVM)
  - Decision Tree
  - A Keras/TensorFlow neural network
- Accuracy-based model evaluation

## Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
tensorflow
```

## Usage

Open `classification_project.ipynb` in Jupyter, or run the script directly:

```bash
python classification_project.py
```
