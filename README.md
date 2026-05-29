# 🧠 Interpretable Image Classification with ResNet-18

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Computer Vision](https://img.shields.io/badge/Computer_Vision-Image_Classification-success)

An end-to-end Deep Learning pipeline built from scratch using PyTorch. This project trains a custom ResNet-18 model on the CIFAR-10 dataset, conducts rigorous hyperparameter experiments, applies Explainable AI (XAI) techniques (Grad-CAM) to interpret model decisions, and evaluates multi-class performance.

## 📑 Table of Contents
1. [Project Overview](#-project-overview)
2. [Dataset](#-dataset)
3. [Experimentation Path](#-experimentation-path)
4. [Explainable AI (XAI)](#-explainable-ai-xai)
5. [Evaluation Metrics](#-evaluation-metrics)
6. [Installation & Usage](#-installation--usage)

---

## 🚀 Project Overview

The goal of this project is not just to achieve high accuracy, but to understand **how** the network learns and **why** it makes mistakes. The architecture used is a modified **ResNet-18**, optimized for 32x32 images (replaced the initial 7x7 conv with a 3x3 conv and removed the initial maxpool).

**Key Phases:**
1. **Architecture & Baseline:** Establishing a baseline using SGD with Momentum.
2. **Experimentation:** Testing Optimizers (Adam, RMSProp), LR Schedules (Cosine, Step), and Batch Sizes.
3. **Explainability:** Visualizing kernels, activation maps, and utilizing Grad-CAM to debug misclassifications.
4. **Evaluation:** Deep dive into per-class metrics, Confusion Matrices, and Multi-class ROC AUC.

---

## 🖼️ Dataset
The model is trained on the **CIFAR-10** dataset (60,000 32x32 color images in 10 classes). Data augmentation (`RandomCrop`, `RandomHorizontalFlip`) is applied to prevent overfitting.

![CIFAR-10 Samples](assets/01_cifar10_samples.png)

---

### Overall Architecture
Customized on the existing resnet-18 model

![Model Architecture](assets/architecture_diagram.png)

## 🧪 Experimentation Path

To find the optimal training configuration, several ablation studies were conducted:

### 1. Optimizers (SGD vs. Adam vs. RMSProp)
Comparing the optimization paths. While Adam converges faster initially, SGD with Momentum paired with Cosine Annealing yields better generalization on this specific architecture.
![Optimizers](assets/03_optimizers.png)

### 2. Learning Rate Schedulers
Testing Fixed LR vs. Step Decay vs. Cosine Annealing. Cosine Annealing provided the smoothest convergence.
![LR Schedules](assets/04_lr_schedules.png)

### 3. Champion Models Comparison
Final face-off between the best SGD setup and the best Adam setup over an extended training period.
![Champion Models](assets/06_champion_models.png)

---

## 🔍 Explainable AI (XAI)

A major focus of this project is understanding the "black box" of the CNN.

### Low-Level Feature Extraction (Filter Visualization)
Visualizing the weights of the first Convolutional Layer to see the Gabor-like filters (edges, colors, gradients) the model learned from scratch.
![Filters](assets/07_filters.png)

### Activation Maps
Passing a sample image through Layer 1 to visualize exactly what features the network is highlighting at the beginning of the pipeline.
![Activation Maps](assets/08_activations.png)

### Grad-CAM: Debugging Misclassifications
Using **Gradient-weighted Class Activation Mapping (Grad-CAM)** to see *where* the model is looking. 
Below, the model misclassifies a Cat as a Dog/Frog/Deer. By comparing the heatmap of the misclassified image against heatmaps of correctly classified samples, we can see if the model is focusing on the wrong features (e.g., background grass instead of the animal).
![Grad-CAM](assets/09_gradcam.png)

---

## 📊 Evaluation Metrics

The final "Champion" SGD model was evaluated on the unseen 10,000 image test set.

### Confusion Matrix
Visualizing the exact misclassification overlaps (e.g., Cats vs. Dogs, Trucks vs. Cars).
![Confusion Matrix](assets/10_confusion_matrix.png)

### Per-Class Accuracy & ROC Curves
Some classes (like Cars and Ships) are highly distinct, while biological classes (Cats/Dogs) share similar feature spaces.
<p align="center">
  <img src="assets/11_class_accuracy.png" width="48%" />
  <img src="assets/12_roc_curves.png" width="48%" />
</p>

---

## 💻 Installation & Usage

### Prerequisites
- Python 3.8+
- A CUDA-enabled GPU is highly recommended (the script will automatically detect and use it).

### Setup
1. Clone the repository:
   ```bash
   git clone https://github.com/BSSE23012/
   MNIST_CNN_MODEL.git
   cd MNIST_CNN_MODEL