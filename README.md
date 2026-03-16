# Face Recognition with DeepFace + TensorFlow + SVM

## Overview

This project implements a face recognition pipeline that combines deep learning-based facial embeddings with a classical machine learning classifier.

The current workflow uses:

- face detection with DeepFace backends
- feature extraction with the DeepFace `Facenet512` model
- classification with a linear Support Vector Machine (SVM)
- visualization with PCA and t-SNE

This approach is useful for small and medium-sized identity datasets because it avoids training a face embedding model from scratch while still producing strong identity-aware features.

---

## DIO Bootcamp — Exercise Statement

> **Building a facial recognition system from scratch**
>
> The main goal of this project is to work with the libraries and frameworks studied and analyzed in our classes. In this context, the standard proposal involves a face detection and recognition system using the TensorFlow framework together with any libraries the developer deems necessary, without restrictions.
>
> Figure 1 illustrates the expected output of the proposed model, which must be able to detect and recognize more than one face at the same time.
>
> To accomplish this you must:
> - Use a pre-trained detection network to detect faces.
> - Use a classification network to classify the detected face.
>
>![Facial detection and recognition](./docs/figure1.png) <br>
> *Figure 1: Facial detection and recognition*
>
> **References:**
> - Face Detection: https://colab.research.google.com/drive/1QnC7lV7oVFk5OZCm75fqbLAfD9qBy9bw?usp=sharing
> - Object Detection and Classification: https://colab.research.google.com/drive/1xdjyBiY75MAVRSjgmiqI7pbRLn58VrbE?usp=sharing

---

## Notebook

The main notebook for this version of the project is:

- `notebook_deepface_tensorflow.ipynb`

This notebook covers the full workflow:

1. dependency installation
2. dataset loading
3. embedding generation with DeepFace
4. embedding space visualization
5. SVM training
6. evaluation with classification metrics and confusion matrix
7. inference on all images inside `images-test`

---

## Current Pipeline

```mermaid
flowchart TB

A[Input Image] --> B[DeepFace Detector Backend]
B --> C[Detected and Aligned Face]
C --> D[DeepFace Facenet512]
D --> E[Face Embedding]
E --> F[Linear SVM]
F --> G[Predicted Identity]
```

---

## Project Structure

```text
project/
|
|-- dataset/
|   |-- person_1/
|   |-- person_2/
|   |-- ...
|
|-- images-test/
|   |-- test1.jpg
|   |-- test2.jpg
|   |-- ...
|
|-- notebook_deepface_tensorflow.ipynb
|-- README.md
```

Notes:

- Each folder inside `dataset/` represents one identity.
- The notebook evaluates all supported images inside `images-test/`.

---

## Technologies Used

- Python
- TensorFlow / Keras
- tf-keras
- DeepFace
- OpenCV
- scikit-learn
- NumPy
- Matplotlib

---

## Step-by-Step Workflow

### 1. Dependency Installation

The notebook installs the required packages for TensorFlow, DeepFace, and the training pipeline.

Current installation cell:

```python
%pip install --upgrade pip
%pip install "tensorflow>=2.20,<2.22" "keras>=3.0" "tf-keras>=2.20,<2.22" "deepface>=0.0.93" scikit-learn opencv-python matplotlib numpy
```

---

### 2. Dataset Loading

The notebook scans every subfolder inside `dataset/` and interprets each folder name as a class label.

Example:

```text
dataset/
|-- leonard-hofstadter/
|-- sheldon-cooper/
```

---

### 3. Face Embeddings with DeepFace

For each image, the notebook uses DeepFace to generate a facial embedding.

Model currently configured in the notebook:

```python
MODEL_NAME = 'Facenet512'
```

Configured detector backend:

```python
DETECTOR_BACKEND = 'retinaface'
```

The embedding is a compact numeric representation of the face identity and becomes the input to the classifier.

---

### 4. Embedding Space Visualization

The notebook projects the embeddings into 2D using:

- PCA
- t-SNE

These plots help inspect whether different identities form visually separable clusters.

#### PCA / t-SNE Visualization

![Embedding Space Visualization](./docs/embedding-space.png)

---

### 5. Classifier Training

After embedding extraction:

- labels are encoded with `LabelEncoder`
- the dataset is split into training and testing subsets
- a linear SVM is trained on the embeddings

Current classifier:

```python
clf = SVC(kernel='linear', probability=True)
```

---

### 6. Evaluation

The notebook evaluates the classifier using:

- accuracy
- classification report
- confusion matrix

The confusion matrix includes:

- class labels on both axes
- color bar indicating sample count
- per-cell annotation values

#### Metrics Output

![Classification Report](./docs/classification-report.png)
![Confusion Matrix](./docs/confusion-matrix.png)

---

### 7. Inference on Test Images

The final notebook section runs inference on all supported files inside:

```text
images-test/
```

For each image, the notebook:

1. detects faces
2. extracts embeddings
3. predicts the identity
4. draws bounding boxes and confidence scores

#### Prediction Examples

Sample output images below:

![Prediction Example 1](./docs/prediction-1.png)
![Prediction Example 2](./docs/prediction-2.png)

---

## How to Run

1. Open `notebook_deepface_tensorflow.ipynb`.
2. Run the dependency installation cell.
3. Restart the notebook kernel if package installation updates the environment.
4. Run the notebook cells in order.
5. Put labeled training images inside `dataset/`.
6. Put inference images inside `images-test/`.

---

## Expected Inputs

### Training data

Each identity should have its own folder:

```text
dataset/
|-- person_a/
|   |-- image1.jpg
|   |-- image2.jpg
|-- person_b/
	|-- image1.jpg
	|-- image2.jpg
```

### Test data

Inference images should be placed here:

```text
images-test/
|-- test1.jpg
|-- test2.png
|-- test3.jpeg
```

---

## Notes

- This project was created specifically for a bootcamp activity and to practice my knowledge.  
It is part of the [Coding The Future BairesDev - Machine Learning Practitioner bootcamp](https://www.dio.me/bootcamp/coding-the-future-baires-dev-machine-learning-practitioner).
- Performance depends heavily on image quality, number of samples per identity, and dataset balance.
- If the selected DeepFace detector backend causes compatibility issues, switching to another supported backend may be necessary.

---

## Future Improvements

- save trained models to disk for reuse
- add thresholding for unknown faces
- export predictions to a CSV report
- compare multiple DeepFace embedding models
- support webcam or video stream inference
- add anti_spoofing

---

## Further Reading & References

* **[A Gentle Introduction to Face Recognition in Deep Learning](https://sefiks.com/2020/05/01/a-gentle-introduction-to-face-recognition-in-deep-learning/)**
* **[Deep Face Recognition with ArcFace in Keras and Python](https://sefiks.com/2020/12/14/deep-face-recognition-with-arcface-in-keras-and-python/)**
* **[Deep Face Detection with RetinaFace in Python](https://sefiks.com/2021/04/27/deep-face-detection-with-retinaface-in-python/)**
* **[Deep Face Recognition Masterclass - Youtube Playlist](https://www.youtube.com/playlist?list=PLsS_1RYmYQQFdWqxQggXHynP1rqaYXv_E)**
* **[Github repository for the DeepFace library in Python](https://github.com/serengil/deepface)**