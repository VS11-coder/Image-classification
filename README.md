# Image Classification with CIFAR-10

This project builds a Convolutional Neural Network (CNN) to classify images from the CIFAR-10 dataset into 10 distinct categories.

## Dataset
The CIFAR-10 dataset consists of 60,000 32x32 color images in 10 classes, with 6,000 images per class. There are 50,000 training images and 10,000 test images.

Classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Requirements
Install the required packages using pip:

```bash
pip install -r requirements.txt
```

## Usage
Run the main script to train the model and evaluate it:

```bash
python main.py
```

The script will:
1. Load and preprocess the data.
2. Train a CNN model.
3. Save the trained model to `cifar10_model.h5`.
4. Save training accuracy/loss plots to `training_history.png`.
5. Print the test accuracy.

## Model Architecture
The model uses a standard CNN architecture:
- 3 Convolutional layers with ReLU activation and MaxPooling.
- Flatten layer.
- Dense hidden layer (64 units).
- Output Dense layer (10 units).

## Results
After training for 10 epochs, the model achieves an accuracy of approximately 70% on the test set.
