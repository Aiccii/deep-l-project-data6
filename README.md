# Deep Learning Project: Fashion MNIST Classification

Image classification using transfer learning (ResNet18) and a custom CNN on the Fashion MNIST dataset.

## Team
- Yassine Aichi
- Yassine Haidar
- Aleksander Stojonavic

## Dataset
Fashion MNIST - 28x28 grayscale images of 10 clothing categories (60k train / 10k test)

The dataset is automatically downloaded when running the notebooks.

## Project Structure

```
├── src/                          # Source notebooks (modular)
│   ├── 01_introduction_and_plan.ipynb
│   ├── 02_data_exploration_preprocessing.ipynb
│   ├── 03_baseline_model.ipynb
│   ├── 04_hyperparameter_tuning.ipynb
│   ├── 05_scratch_cnn.ipynb
│   ├── 06_gradcam_error_analysis.ipynb
│   ├── 07_final_comparison.ipynb
│   └── 08_conclusions_future_work.ipynb
├── saved_models/                 # Trained model checkpoints + TensorBoard logs
├── app/                          # Web application
│   ├── main.py                   # FastAPI backend
│   ├── templates/index.html
│   └── static/css/js/
└── requirements.txt
```

## Setup

```bash
pip install -r requirements.txt
```

## Running the Notebooks

Run notebooks in order (03-05 train models, 06-07 require saved models):


Or use Google Colab with GPU if you have a Macbook.

## Web Application

A FastAPI web interface for making predictions with Grad-CAM visualization:

```
cd to project root
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in your browser.

## TensorBoard

View training logs:

```bash
tensorboard --logdir=saved_models
```

## Results

| Model | Test Accuracy |
|-------|---------------|
| ResNet18 (lr=0.0001) | 93.63% |
| ResNet18 (lr=0.001) | 93.56% |
| ResNet18 (lr=0.01) | 91.92% |
| Scratch CNN | 91.26% |
