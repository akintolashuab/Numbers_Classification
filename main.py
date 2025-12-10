# %%
from flask import Flask, request, jsonify
import threading
import time
import io
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import requests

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
    
input_size = 784 #28x28
hidden_size1 = 500
hidden_size2 = 200
num_classes = 10
model = FeedForwardNet(input_size, hidden_size1, hidden_size2, num_classes)
model.load_state_dict(torch.load('mnist.pth'))
model.eval()

def transform_image(image_bytes):
    transform = transforms.Compose([transforms.Grayscale(num_output_channels=1),
                                    transforms.Resize((28, 28)),
                                    transforms.ToTensor(),
                                    transforms.Normalize((0.1307,), (0.3081,))
                                   ])
    image = Image.open(io.BytesIO(image_bytes))
    return transform(image).unsqueeze(0)

def get_prediction(image_tensor):
    outputs = model(image_tensor.reshape(-1, 28*28))
    _, predicted = torch.max(outputs, 1)
    return predicted

allowed_extensions = {'png', 'jpg', 'jpeg', 'gif'}
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        file = request.files['file']
        if file is None or file.filename == '':
            return jsonify({'error': 'No file'})
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Format not supported'})
        
        try:
            # 1. Read image file
            image_bytes = file.read()
            tensor = transform_image(image_bytes)
            prediction = get_prediction(tensor)
            data = {'prediction': prediction.item(), 'class_name': str(prediction.item())}
            return jsonify(data)
        except Exception as e:
            return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, port=8000)