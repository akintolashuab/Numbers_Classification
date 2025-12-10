from flask import Flask, request, jsonify
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image, ImageOps
import numpy as np

app = Flask(__name__)

class FeedForwardNet(nn.Module):
    def __init__(self, input_size, hidden_size1, hidden_size2, num_classes):
        super(FeedForwardNet, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1) 
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size1, hidden_size2) 
        self.fc3 = nn.Linear(hidden_size2, num_classes) 
    
    def forward(self, x):
        out = self.fc1(x)
        out = self.relu(out)
        out = self.fc2(out)
        out = self.relu(out)
        out = self.fc3(out)
        return out

# Model hyperparams (same as training)
input_size = 784
hidden_size1 = 500
hidden_size2 = 200
num_classes = 10

# device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# instantiate and load model (use map_location to avoid CUDA/CPU issues)
model = FeedForwardNet(input_size, hidden_size1, hidden_size2, num_classes)
state = torch.load('mnist_ffn1.pth', map_location=device)
model.load_state_dict(state)
model.to(device)
model.eval()

# Normalization used during training
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

def transform_image(image_bytes):
    # 1) Load image and convert to grayscale
    image = Image.open(io.BytesIO(image_bytes)).convert('L')  # 'L' => single channel (0-255)
    # 2) Resize to 28x28 (use ANTIALIAS)
    image = ImageOps.fit(image, (28, 28), method=Image.Resampling.LANCZOS)
    
    # 3) Convert to numpy then to torch tensor (float in [0,1]) so we can check mean for inversion
    arr = np.array(image).astype(np.float32) / 255.0  # shape (28,28)
    
    # 4) Auto-invert if background looks white (typical user images have white background)
    #    MNIST has dark background (close to 0) and bright strokes (close to 1). If the image mean is high,
    #    it's likely white background with dark digit => invert to match MNIST.
    if arr.mean() > 0.5:
        arr = 1.0 - arr
    
    # 5) Convert to tensor with channel-first shape and then normalize with MNIST mean/std
    tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)  # shape (1,1,28,28)
    # Normalize (use same mean/std used during training)
    tensor = (tensor - MNIST_MEAN) / MNIST_STD
    return tensor  # shape (1,1,28,28)

def get_prediction(tensor):
    # Move to device, flatten, and do inference
    tensor = tensor.to(device)
    batch = tensor.size(0)
    flat = tensor.view(batch, -1)  # shape (batch, 784)
    with torch.no_grad():
        outputs = model(flat)
        _, predicted = torch.max(outputs, 1)
    return int(predicted.item())

allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        if 'file' not in request.files:
            return jsonify({'error': 'No file part'}), 400
        file = request.files['file']
        if file is None or file.filename == '':
            return jsonify({'error': 'No file provided'}), 400
        if not allowed_file(file.filename):
            return jsonify({'error': 'Format not supported'}), 400
        try:
            image_bytes = file.read()
            tensor = transform_image(image_bytes)  # (1,1,28,28)
            pred = get_prediction(tensor)
            return jsonify({'prediction': pred, 'class_name': str(pred)})
        except Exception as e:
            return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=8000)
