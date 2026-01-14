import io
import base64
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse

# optional: grad-cam
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from pytorch_grad_cam.utils.image import show_cam_on_image
    GRADCAM_AVAILABLE = True
except ImportError:
    GRADCAM_AVAILABLE = False

app = FastAPI(title="Fashion MNIST Classifier")

# paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "saved_models" / "baseline_resnet18_lr0.001" / "best_model.pth"

# class names
CLASS_NAMES = ['T-shirt/Top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle Boot']

# device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# model placeholder
model = None
cam = None


def create_resnet18(num_classes=10):
    """Create ResNet18 adapted for Fashion MNIST"""
    resnet = models.resnet18(weights=None)
    resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    resnet.maxpool = nn.Identity()
    resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
    return resnet


def load_model():
    """Load the trained model"""
    global model, cam

    model = create_resnet18().to(device)

    if MODEL_PATH.exists():
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Model loaded from {MODEL_PATH}")
    else:
        print(f"Warning: Model not found at {MODEL_PATH}, using random weights")

    model.eval()

    # setup grad-cam
    if GRADCAM_AVAILABLE:
        target_layers = [model.layer4[-1]]
        cam = GradCAM(model=model, target_layers=target_layers)
        print("Grad-CAM initialized")


# transforms for inference
inference_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def preprocess_image(image: Image.Image) -> torch.Tensor:
    """Preprocess image for model input"""
    tensor = inference_transform(image)
    return tensor.unsqueeze(0).to(device)


def generate_gradcam(input_tensor: torch.Tensor, pred_class: int) -> str:
    """Generate Grad-CAM visualization and return as base64"""
    if not GRADCAM_AVAILABLE or cam is None:
        return None

    targets = [ClassifierOutputTarget(pred_class)]
    grayscale_cam = cam(input_tensor=input_tensor, targets=targets)
    grayscale_cam = grayscale_cam[0]

    # get original image for overlay
    img_np = input_tensor.cpu().numpy()[0]
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_np = img_np.transpose(1, 2, 0)
    img_np = img_np * std + mean
    img_np = np.clip(img_np, 0, 1).astype(np.float32)

    # create visualization
    visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)

    # convert to base64
    pil_img = Image.fromarray(visualization)
    buffer = io.BytesIO()
    pil_img.save(buffer, format='PNG')
    buffer.seek(0)
    img_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

    return img_base64


@app.on_event("startup")
async def startup_event():
    """Load model on startup"""
    load_model()


# mount static files
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main HTML page"""
    html_path = Path(__file__).parent / "templates" / "index.html"
    return HTMLResponse(content=html_path.read_text())


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict class from uploaded image"""
    try:
        # read and preprocess image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert('RGB')
        input_tensor = preprocess_image(image)

        # inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)

        pred_class = predicted.item()
        pred_confidence = confidence.item() * 100

        # get all class probabilities
        all_probs = probabilities[0].cpu().numpy().tolist()
        class_probs = {CLASS_NAMES[i]: round(all_probs[i] * 100, 2) for i in range(len(CLASS_NAMES))}

        # generate grad-cam
        gradcam_img = generate_gradcam(input_tensor, pred_class)

        return JSONResponse({
            "success": True,
            "prediction": CLASS_NAMES[pred_class],
            "confidence": round(pred_confidence, 2),
            "probabilities": class_probs,
            "gradcam": gradcam_img
        })

    except Exception as e:
        return JSONResponse({
            "success": False,
            "error": str(e)
        }, status_code=400)


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy", "model_loaded": model is not None}
