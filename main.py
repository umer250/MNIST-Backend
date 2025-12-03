from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import base64
import io
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
import os
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],  # React app URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variable for the model
model = None

def load_model():
    global model
    model_path = "mnist_model.h5" # Default assumption
    
    # Check for other common names if default doesn't exist
    possible_names = ["cnn_mnist_model.h5", "mnist_model.h5", "model.h5", "mnist.h5", "model.keras", "mnist_model.keras"]
    #check for model or not os is used for this 
    for name in possible_names:
        if os.path.exists(name):
            model_path = name
            break
            
    if os.path.exists(model_path):
        print(f"Loading model from {model_path}...")
        try:
            model = tf.keras.models.load_model(model_path)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Failed to load model: {e}")
    else:
        print(f"Warning: Model file not found. Searched for: {possible_names}")
        print("Please place your model file in the 'backend' directory.")

# Load model on startup
load_model()

class ImageRequest(BaseModel):
    image: str

def preprocess_image(base64_string):
    # Decode base64 string
    img_data = base64.b64decode(base64_string)
    img = Image.open(io.BytesIO(img_data))
    
    # Resize to 28x28
    img = img.resize((28, 28))
    
    # Convert to grayscale (L mode)
    img = img.convert("L")
    
    # Invert colors if necessary (MNIST is usually white on black, but let's ensure)
    # Our canvas is white brush on black background, which matches MNIST (pixel values 0-255, 0=black, 255=white)
    # However, PIL 'L' mode might interpret this differently depending on how we convert to numpy.
    
    img_array = np.array(img)
    
    # Normalize to 0-1
    img_array = img_array / 255.0
    
    # Reshape for model (1, 28, 28) or (1, 28, 28, 1) depending on model
    # Most CNNs expect (1, 28, 28, 1)
    # Flattened models expect (1, 784)
    
    # We'll try to infer or just provide (1, 28, 28) and let TF handle it if possible, 
    # but usually (1, 28, 28, 1) is safer for CNNs.
    img_array = img_array.reshape(1, 28, 28, 1)
    
    return img_array

@app.post("/predict")
async def predict(request: ImageRequest):
    global model
    if model is None:
        # Try loading again in case user added file
        load_model()
        if model is None:
            raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")

    try:
        processed_image = preprocess_image(request.image)
        
        # Predict
        prediction = model.predict(processed_image)
        probabilities = prediction[0].tolist() # Convert to list
        digit = int(np.argmax(prediction))
        confidence = float(probabilities[digit])
        
        return {
            "digit": digit,
            "confidence": confidence,
            "probabilities": probabilities
        }
    except Exception as e:
        print(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"message": "Digit Recognition API is running"}
