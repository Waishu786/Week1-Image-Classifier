# Handwritten Digit Classification using Machine Learning

## Project Overview
This project recognizes handwritten digits (0–9) using Machine Learning and the Scikit-learn library.

## Dataset
- Dataset: Scikit-learn Digits Dataset
- Total Images: 1797
- Image Size: 8 × 8 pixels
- Classes: 0–9

## Technologies Used
- Python
- NumPy
- Matplotlib
- Scikit-learn

## Machine Learning Algorithm
K-Nearest Neighbours (KNN)

## Methodology
1. Loaded handwritten digit images.
2. Explored and visualized the dataset.
3. Converted images into numerical features.
4. Split data into training and testing sets.
5. Trained KNN with K = 1, 3, 5, 9.
6. Compared model accuracy.
7. Visualized actual and predicted results.

## Model Performance
Best K Value: [5]

Best Test Accuracy: [98.611111111111 %]

## How to Run
```bash
pip install scikit-learn matplotlib numpy
python digit_classifier.py
```

## Conclusion
Successfully developed a handwritten digit classification model using supervised Machine Learning.