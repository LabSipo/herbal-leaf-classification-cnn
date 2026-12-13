# Herbal Leaf Classification (PyTorch CNN + Streamlit)

## Project Overview
An end-to-end computer vision project that classifies **10 Indonesian herbal leaf species** using a custom Convolutional Neural Network (`SimpleCNN`) built in **PyTorch** and deployed via an interactive **Streamlit** web application.

## Background
Traditional herbal plants are widely used in medicine and culinary applications, yet identifying leaf species visually can be difficult for non-experts due to overlapping shapes and textures. Automating leaf recognition with a lightweight CNN and providing a simple upload-based web interface makes classification fast and accessible.

## Objectives
- Preprocess and split a 10-class herbal leaf image dataset into training and validation subsets (`80/20`).
- Design and train a custom 2-layer PyTorch CNN (`SimpleCNN`) for multi-class leaf classification.
- Save the trained model weights (`models/leaf_cnn_weights.pth`) and serve real-time predictions with class probabilities and inference latency in Streamlit.

## Dataset
- **Source:** Herbal leaf image dataset sourced from Mendeley Data (10 classes).
- **Classes (10):**
  1. Belimbing Wuluh (*Averrhoa bilimbi*)
  2. Jambu Biji (*Psidium guajava*)
  3. Jeruk Nipis (*Citrus aurantifolia*)
  4. Kemangi (*Ocimum basilicum*)
  5. Lidah Buaya (*Aloe vera*)
  6. Nangka (*Artocarpus heterophyllus*)
  7. Pandan (*Pandanus amaryllifolius*)
  8. Pepaya (*Carica papaya*)
  9. Seledri (*Apium graveolens*)
  10. Sirih (*Piper betle*)
- *Note: Raw image files are not stored in this repository; place the dataset under `data/leaf/<class_name>/` to re-run training.*

## Tools & Technologies
- **Language:** Python 3
- **Deep Learning:** PyTorch, Torchvision
- **Web Interface:** Streamlit
- **Image Processing & Plotting:** Pillow, NumPy, Matplotlib

## Methodology
1. **Preprocessing:** Resized input images to `224 x 224`, converted to tensors, and normalized using ImageNet channel statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
2. **Dataset Split:** Split the `ImageFolder` dataset into 80% training and 20% validation using `torch.utils.data.random_split`, loaded in batches of `32`.
3. **CNN Architecture (`SimpleCNN`):**
   - `Conv2d(3 -> 16, kernel=3, padding=1)` -> `ReLU` -> `MaxPool2d(2)`
   - `Conv2d(16 -> 32, kernel=3, padding=1)` -> `ReLU` -> `MaxPool2d(2)`
   - `Linear(32 * 56 * 56 -> 128)` -> `ReLU` -> `Linear(128 -> 10)`
4. **Training & Deployment:** Trained with `CrossEntropyLoss` and `Adam(lr=0.001)` for 10 epochs. Saved `state_dict` weights (`51.4 MB`) for CPU inference inside `app.py`, which computes `softmax` confidence scores and top-3 predictions.

## Results & Evaluation
Observed training log across 10 epochs in `notebooks/herbal_leaf_cnn.ipynb`:
- **Epoch 1:** Train Loss `0.0009`, Train Accuracy `100.00%` | Valid Loss `0.7575`, Valid Accuracy **82.57%**
- **Epoch 10:** Train Loss `0.0002`, Train Accuracy `100.00%` | Valid Loss `0.8514`, Valid Accuracy **82.29%**
- **Observation:** Validation accuracy remained around **82.00%–82.57%** while training accuracy stayed at `100.00%` and validation loss increased slightly from `0.7575` to `0.8514`, indicating overfitting on the training split and highlighting regularization/data augmentation as the primary next improvement step.

## Visualization

### Sample Leaf Classes
![Sample Dataset Images](assets/dataset_samples.png)

### Training & Validation Loss
![Training and Validation Loss](assets/training_validation_loss.png)

### Training & Validation Accuracy
![Training and Validation Accuracy](assets/training_validation_accuracy.png)

## Installation & Usage
```bash
git clone https://github.com/LabSipo/herbal-leaf-classification-cnn.git
cd herbal-leaf-classification-cnn
pip install -r requirements.txt
streamlit run app.py
```
To re-run the training notebook:
```bash
jupyter notebook notebooks/herbal_leaf_cnn.ipynb
```

## Conclusion
This project delivers a complete PyTorch image classification workflow—from dataset loading and custom CNN training to an interactive Streamlit application with pre-trained weights (`models/leaf_cnn_weights.pth`). While the model reaches ~82.6% validation accuracy, introducing data augmentation, dropout, and early stopping would help reduce overfitting on unseen leaf samples.
