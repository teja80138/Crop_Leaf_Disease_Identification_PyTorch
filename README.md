# Crop Leaf Disease Identification — PyTorch

A complete end-to-end crop disease classification project built with:

- **PyTorch** and **Torchvision**
- **MobileNetV2 transfer learning**
- **PlantVillage color images**
- **Flask** web application
- **CLI image prediction**

The project automatically discovers all crop-disease classes in the local
`plantvillage dataset/color` folder. It currently supports **38 classes**
from 14 crop groups.

---

## 1. Project Overview

The system accepts a leaf image and predicts one of 38 PlantVillage classes,
such as:

- Apple — Apple scab
- Apple — healthy
- Corn — Common rust
- Potato — Late blight
- Tomato — Early blight
- Tomato — Late blight
- Tomato — healthy

The application returns:

- The predicted class
- Confidence percentage
- A ranked list of scores for all 38 classes

The model is intended for **education and rapid visual screening**. It is not
a replacement for professional plant pathology diagnosis.

---

## 2. Verified Model Accuracy

The current trained model was evaluated on a held-out test set.

| Metric | Result |
|---|---:|
| Test accuracy | **97.24%** |
| Weighted precision | **97.24%** |
| Weighted recall | **97.24%** |
| Weighted F1 score | **97.23%** |
| Macro F1 score | **96.44%** |
| Test images | 5,428 |

Additional training results:

| Metric | Final result |
|---|---:|
| Final training accuracy | 95.79% |
| Final validation accuracy | **97.46%** |
| Final training loss | 0.1270 |
| Final validation loss | 0.0849 |
| Training epochs | 12 |

The current model checkpoint is:

```text
models/crop_leaf_disease.pth
```

The evaluation report and plots are stored in:

```text
outputs/classification_report.json
outputs/confusion_matrix.png
outputs/loss_curve.png
outputs/acc_curve.png
```

> Accuracy can change if the dataset is regenerated with a different seed,
> split settings, or training options.

---

## 3. Dataset

The source PlantVillage dataset is not included in this GitHub repository
because it is several gigabytes. Download or copy the dataset locally, then
place it in this project:

```text
plantvillage dataset/
├── color/
├── grayscale/
└── segmented/
```

The default and verified configuration uses the `color` variant. The repository
includes the trained model checkpoint, so dataset download is only required
for retraining.

### Dataset statistics

| Item | Count |
|---|---:|
| Class folders | 38 |
| Source images | 54,284 |
| Training images | 43,428 |
| Validation images | 5,428 |
| Test images | 5,428 |

The split is deterministic:

- Seed: `42`
- Training: 80%
- Validation: 10%
- Test: 10%
- Byte-identical duplicates are removed within each class
- The test set is held out for final evaluation

The preparation report is written to:

```text
outputs/dataset_report.json
```

---

## 4. Requirements

Recommended:

- Python 3.10 or newer
- macOS, Linux, or Windows
- At least 8 GB RAM
- Internet access for the first pretrained model download

The project uses:

- `torch`
- `torchvision`
- `numpy`
- `matplotlib`
- `scikit-learn`
- `Pillow`
- `Flask`

The code automatically selects:

1. NVIDIA CUDA GPU
2. Apple MPS GPU
3. CPU

---

## 5. Installation

Open a terminal in the project directory.

### macOS or Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Windows PowerShell

```powershell
py -3 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If a virtual environment already exists in this project, activate it:

```bash
source crop/bin/activate
```

---

## 6. How to Run the Existing Project

The repository includes:

- A trained `models/crop_leaf_disease.pth` model
- Evaluation reports and plots in `outputs/`
- The project presentation in `Crop_Leaf_Disease_Identification_Project.pptx`

You can run prediction and the Flask app immediately. To retrain, first
download the source dataset and run `prepare_dataset.py`.

### Run the web application

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

If port 5000 is already in use, set another port:

```bash
PORT=5001 python app.py
```

Then open:

```text
http://127.0.0.1:5001
```

### Check the Flask server

```bash
curl http://127.0.0.1:5000/health
```

Expected response:

```json
{"status":"ok"}
```

### Predict one image from the terminal

```bash
python predict.py --image "/path/to/leaf.jpg"
```

Example:

```bash
python predict.py --image "dataset/test/Tomato___Late_blight/Tomato___Late_blight_00001.jpg"
```

The CLI prints:

- The predicted class
- Confidence percentage
- Scores for all 38 classes

---

## 7. Prepare the Dataset

The default command prepares the local `plantvillage dataset/color` folder:

```bash
python prepare_dataset.py
```

This command:

1. Locates the color variant.
2. Discovers all class folders.
3. Verifies each image with Pillow.
4. Removes byte-identical duplicates using SHA-256.
5. Creates seeded train, validation, and test splits.
6. Copies the images into `dataset/`.
7. Writes `outputs/dataset_report.json`.

### Prepare another local variant

```bash
python prepare_dataset.py \
  --source "plantvillage dataset" \
  --variant grayscale
```

### Create a small smoke-test dataset

Use this only to test the pipeline. It is not sufficient for a reliable model:

```bash
python prepare_dataset.py --limit-per-class 10
```

### Change split fractions

```bash
python prepare_dataset.py \
  --test-fraction 0.10 \
  --val-fraction 0.10 \
  --seed 42
```

The validation and test fractions must each be between 0 and 1 and must add
up to less than 1.

---

## 8. Train the Model

The normal training command is:

```bash
python train.py
```

The script:

1. Loads `dataset/train` and `dataset/val`.
2. Applies augmentation to training images.
3. Loads pretrained MobileNetV2 ImageNet weights.
4. Freezes the feature extractor.
5. Replaces the final classifier with a 38-class output layer.
6. Trains the classifier head.
7. Saves the checkpoint with the lowest validation loss.

The checkpoint is saved to:

```text
models/crop_leaf_disease.pth
```

### Training options

Change the number of epochs:

```bash
python train.py --epochs 12
```

Change the batch size:

```bash
python train.py --batch-size 32
```

Change the learning rate:

```bash
python train.py --learning-rate 0.001
```

Use all options together:

```bash
python train.py --epochs 12 --batch-size 32 --learning-rate 0.001
```

### Train without pretrained weights

This runs fully offline but usually produces lower accuracy:

```bash
python train.py --no-pretrained
```

The first normal training run downloads MobileNetV2 pretrained weights.
The weights are cached by Torchvision for later runs.

---

## 9. Training Configuration

The verified run used:

| Setting | Value |
|---|---|
| Architecture | MobileNetV2 |
| Initial weights | ImageNet pretrained |
| Feature extractor | Frozen |
| Output classes | 38 |
| Image size | 224 × 224 |
| Epochs | 12 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Seed | 42 |
| Device | Apple MPS during the verified run |

Training augmentation includes:

- Random horizontal flip
- Random rotation up to ±12 degrees
- Brightness jitter
- Contrast jitter
- Saturation jitter

The model is normalized using ImageNet mean and standard deviation values.

---

## 10. Evaluate the Model

Run:

```bash
python evaluate.py
```

The script:

- Loads `dataset/test`
- Loads the trained checkpoint
- Checks that dataset and model class names match
- Generates predictions
- Calculates accuracy, precision, recall, and F1
- Writes a JSON report
- Writes a confusion matrix image

Outputs:

```text
outputs/classification_report.json
outputs/confusion_matrix.png
```

The current test set contains 5,428 images.

---

## 11. Retrain from Scratch

To regenerate data and retrain the model:

```bash
python prepare_dataset.py
python train.py
python evaluate.py
```

To run the web app afterward:

```bash
python app.py
```

If you only want to test the pipeline with a small dataset:

```bash
python prepare_dataset.py --limit-per-class 10
python train.py --epochs 2
python evaluate.py
```

The small run is a smoke test only and should not be treated as a reliable
accuracy measurement.

---

## 12. Project Structure

```text
Crop_Leaf_Disease_Identification_PyTorch/
├── app.py                         # Flask web application
├── config.py                      # Paths, model, and training configuration
├── model_utils.py                 # Model loading and image inference
├── prepare_dataset.py             # Dataset discovery and splitting
├── train.py                       # MobileNetV2 training
├── evaluate.py                    # Test-set evaluation
├── predict.py                     # Command-line prediction
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── Crop_Leaf_Disease_Identification_Project.pptx
├── plantvillage dataset/
│   ├── color/                     # Default source dataset
│   ├── grayscale/
│   └── segmented/
├── dataset/                       # Generated train/val/test splits
├── models/
│   └── crop_leaf_disease.pth      # Trained model checkpoint
├── outputs/
│   ├── dataset_report.json
│   ├── training_history.json
│   ├── loss_curve.png
│   ├── acc_curve.png
│   ├── classification_report.json
│   └── confusion_matrix.png
├── templates/
│   └── index.html                 # Flask upload page
└── static/
    └── style.css                  # Web interface styling
```

---

## 13. Model Behavior and Limitations

- The model is trained on controlled PlantVillage photographs.
- Field photographs may have different lighting, backgrounds, and camera quality.
- Softmax scores are model outputs, not calibrated probabilities.
- Exact duplicate detection does not identify every visually similar image.
- Near-duplicate or same-leaf leakage should be checked manually.
- The model is an educational classifier, not a diagnosis.
- Important decisions should be confirmed by an expert agronomist or plant
  pathologist.

---

## 14. Troubleshooting

### `Model not found`

Run:

```bash
python train.py
```

Or prepare and train from scratch:

```bash
python prepare_dataset.py
python train.py
```

### `Training data not found`

Prepare the dataset:

```bash
python prepare_dataset.py
```

### `Could not locate the 'color' variant`

Make sure the project directory contains:

```text
plantvillage dataset/color
```

Or pass the source explicitly:

```bash
python prepare_dataset.py --source "/absolute/path/to/plantvillage dataset"
```

### Port 5000 is already in use

Use another port:

```bash
PORT=5001 python app.py
```

### Pretrained weight download fails

Use:

```bash
python train.py --no-pretrained
```

This initializes MobileNetV2 without ImageNet weights.

---

## 15. License and Usage

This project is intended for educational and research purposes. PlantVillage
data and pretrained model weights may have separate licensing requirements.
Review their respective terms before commercial use.
