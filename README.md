# Breast Ultrasound Tumor Segmentation Using Trust-Aware Attention U-Net with QIPSO Optimization

An Attention U-Net-based deep learning approach for breast ultrasound tumor segmentation using the Breast Ultrasound Images (BUSI) dataset, with a simplified Quantum-Inspired Particle Swarm Optimization (QIPSO)-style strategy for learning-rate selection.

## Overview

Breast ultrasound imaging is widely used for examining breast abnormalities. Accurate tumor segmentation can help identify and analyze suspicious regions in ultrasound images.

This project implements an **Attention U-Net** for pixel-level breast tumor segmentation. Additive attention gates are incorporated into the skip connections to help the network focus on relevant image regions. A simplified QIPSO-style optimization procedure is used to search for a suitable learning rate.

The model produces a tumor probability map for each input ultrasound image.

## Key Features

- Attention U-Net architecture with additive attention gates.
- Breast ultrasound tumor segmentation using grayscale images.
- BUSI dataset with benign and malignant cases.
- Image preprocessing and mask preparation at 128 × 128 resolution.
- Data augmentation during training.
- Simplified QIPSO-style learning-rate optimization.
- Pixel-level tumor probability-map generation.
- Dice, IoU, precision, recall, and F1-score evaluation.
- Probability-based confidence analysis.
- Single-image inference-latency measurement.

## Model Architecture

The segmentation network follows an Attention U-Net architecture consisting of:

- **Encoder:** Three convolutional blocks with 32, 64, and 128 filters.
- **Bottleneck:** Convolutional block with 256 filters.
- **Attention gates:** Additive attention gates applied to the three encoder skip connections.
- **Decoder:** Transposed convolutions for upsampling and concatenation with attention-gated skip features.
- **Output layer:** A 1 × 1 convolution with sigmoid activation.

**Input shape:** 128 × 128 × 1  
**Output shape:** 128 × 128 × 1  
**Trainable parameters:** 1,972,932

The output represents the predicted tumor probability at each pixel.

## Dataset

This project uses the **Breast Ultrasound Images (BUSI) dataset**.

The experiments include benign and malignant cases. Normal images are excluded from the segmentation experiments.

| Dataset information | Value |
|---|---:|
| Total image-mask pairs | 647 |
| Benign cases | 437 |
| Malignant cases | 210 |
| Image resolution | 128 × 128 |
| Input channels | 1 (grayscale) |

### Data Splitting

The dataset was divided into training, validation, and testing subsets.

| Subset | Number of images |
|---|---:|
| Training | 465 |
| Validation | 52 |
| Testing | 130 |
| **Total** | **647** |

The split used a fixed random seed of 42. The split was performed at image level, not patient level.

### Preprocessing

- Ultrasound images were resized to 128 × 128.
- Images were converted to grayscale.
- Pixel values were normalized by dividing by 255.
- Segmentation masks were resized using nearest-neighbor interpolation.
- Multiple masks associated with an image were combined into a single binary mask.
- Images and masks were prepared with a single-channel representation.

### Data Augmentation

Augmentation was applied to the training data only:

- Horizontal flipping.
- Vertical flipping.
- Rotation within ±20 degrees.
- Brightness and contrast variation.

## QIPSO-Style Learning-Rate Optimization

A simplified quantum-inspired particle swarm search was implemented to select the learning rate.

The optimization procedure used:

| Parameter | Setting |
|---|---:|
| Search variable | Logarithm of learning rate |
| Search range | 1 × 10⁻⁵ to 1 × 10⁻³ |
| Number of particles | 3 |
| Number of iterations | 2 |
| Epochs per candidate | 3 |
| Fitness function | Mean validation Dice |
| Selected learning rate | 2.486 × 10⁻⁴ |

The selected learning rate was subsequently used for final model training.

**Note:** This is a simplified QIPSO-style implementation and should not be interpreted as an exact reproduction of every published QIPSO algorithm.

## Training Configuration

- Framework: TensorFlow / Keras.
- Model: Attention U-Net.
- Optimizer: Adam.
- Loss function: Binary cross-entropy.
- Output activation: Sigmoid.
- Maximum training epochs: 20.
- Early stopping and model checkpoint callbacks were used.
- ReduceLROnPlateau was used to adjust the learning rate when validation performance plateaued.

The best validation checkpoint was obtained at epoch 19.

## Experimental Results

The model was evaluated on 130 held-out test images.

### Segmentation Performance

| Metric | Result |
|---|---:|
| Mean Dice coefficient | 0.6014 |
| Mean IoU | 0.5112 |
| Pixel accuracy | 0.9466 |
| Precision | 0.8046 |
| Recall | 0.5607 |
| F1-score | 0.6609 |
| Test loss | 0.1509 |

Dice and IoU are reported as averages of per-image values. Precision, recall, and F1-score are pooled pixel-level metrics.

### Additional Test-Set Analysis

| Analysis | Result |
|---|---:|
| Median per-image Dice | 0.7472 |
| Standard deviation of per-image Dice | 0.3501 |
| Minimum per-image Dice | 0.0000 |
| Maximum per-image Dice | 0.9786 |
| Images with Dice below 0.5 | 43 |
| Images with empty predicted masks | 21 |
| Benign test images | 91 |
| Malignant test images | 39 |

### Probability-Based Confidence Analysis

A probability-based confidence indicator was calculated using the mean predicted tumor probability among pixels classified as tumor. Images with empty predicted tumor masks were assigned a score of zero.

The mean confidence score across the test set was **71.58%**.

The association between this indicator and per-image Dice scores was:

- Pearson correlation: 0.8937.
- Spearman rank correlation: 0.9183.

These correlations indicate a positive association but do not establish probability calibration or clinical trustworthiness. The confidence indicator must not be interpreted as the probability that a segmentation is correct.

### Inference Latency

Single-image inference latency was measured after 10 warm-up iterations over 100 repeated forward passes.

| Timing measurement | Result |
|---|---:|
| Mean latency | 68.038 ms |
| Median latency | 66.463 ms |
| Standard deviation | 3.957 ms |

This measurement represents model forward-pass inference time on the runtime and device used for benchmarking, not complete clinical processing time.

## Technologies Used

- Python
- TensorFlow
- Keras
- NumPy
- OpenCV
- Matplotlib
- Scikit-learn
- Google Colab / Jupyter Notebook

## Project Structure

A suggested repository organization is:

```text
breast-ultrasound-tumor-segmentation/
│
├── README.md
├── notebooks/
│   └── breast_ultrasound_segmentation.ipynb
│
├── figures/
│   ├── attention_unet_architecture.png
│   └── probability_map_example.png
│
├── results/
│   └── evaluation_results/
│
├── models/
│   └── [trained_model_checkpoint]
│
└── requirements.txt
```

*Adjust the filenames and folders to match the files actually uploaded to your repository.*

## How to Run

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
cd YOUR_REPOSITORY
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the BUSI dataset from its official source and organize the benign and malignant images and corresponding masks according to the notebook's expected directory structure.

### 4. Run the notebook

Open the notebook using Jupyter Notebook or Google Colab:

```bash
jupyter notebook
```

Run the notebook cells in sequence to perform preprocessing, model construction, learning-rate optimization, training, and evaluation.

**Note:** The trained checkpoint and dataset are not automatically included in this repository. Add them only if you intend to distribute them and have the necessary permissions.

## Limitations

- Only benign and malignant BUSI cases were included; normal images were excluded.
- The dataset split was performed at image level rather than patient level.
- The evaluation used a single random split.
- The QIPSO-style search used a small optimization budget.
- Some test images produced empty predicted tumor masks.
- The probability-based confidence indicator has not undergone formal calibration or clinical reliability validation.
- External dataset validation and expert-based segmentation comparisons were not performed.

## Future Work

Potential improvements include:

- Evaluating the model on independent breast ultrasound datasets.
- Performing patient-level data splitting where patient identifiers are available.
- Testing different optimizers and learning-rate configurations.
- Increasing the QIPSO search budget and repeating optimization across multiple seeds.
- Incorporating overlap-based loss functions.
- Evaluating segmentation boundary quality.
- Conducting probability calibration and reliability analysis.
- Comparing predictions with expert-annotated segmentation masks.

## Research Context

This project was developed as an internship research project on deep learning-based breast ultrasound tumor segmentation.

**Project title:** Breast Ultrasound Tumor Segmentation Using Trust-Aware Attention U-Net with QIPSO Optimization.
