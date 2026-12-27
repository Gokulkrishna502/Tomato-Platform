import os
import io
import numpy as np
import onnxruntime as ort

from PIL import Image
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import save_prediction, get_prediction_history


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="Tomato AI Disease Detection API",
    description="AI-powered Tomato Leaf Disease Detection Platform",
    version="1.0.0"
)


# --------------------------------------------------
# CORS CONFIGURATION
# --------------------------------------------------

origins = [
    # Deployed Vercel frontend
    "https://tomato-platform.vercel.app",

    # Local development
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:5175",
    "http://localhost:5176",
    "http://localhost:5177",
    "http://localhost:5178",
    "http://localhost:5179",

    "http://127.0.0.1:5173",
    "http://127.0.0.1:5174",
    "http://127.0.0.1:5175",
    "http://127.0.0.1:5176",
    "http://127.0.0.1:5177",
    "http://127.0.0.1:5178",
    "http://127.0.0.1:5179",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "tomato_disease_model.onnx"
)

CLASS_NAMES = [
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite",
    "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus",
    "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy"
]


# --------------------------------------------------
# LOAD ONNX MODEL
# --------------------------------------------------

try:
    session = ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("Tomato AI model loaded successfully!")
    print("Model input shape:", session.get_inputs()[0].shape)

except Exception as e:
    session = None
    input_name = None
    output_name = None

    print("Model loading error:", str(e))


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(image_bytes):

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        image = image.resize((224, 224))

        image_array = np.array(
            image,
            dtype=np.float32
        )

        image_array = image_array / 255.0

        input_shape = session.get_inputs()[0].shape

        if len(input_shape) == 4 and input_shape[1] == 3:
            image_array = np.transpose(
                image_array,
                (2, 0, 1)
            )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        return image_array

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Image preprocessing failed: {str(e)}"
        )


# --------------------------------------------------
# DISEASE INFORMATION
# --------------------------------------------------

DISEASE_INFO = {

    "Tomato_Bacterial_spot": {
        "description": "A bacterial disease affecting tomato leaves and fruits.",
        "symptoms": "Small dark spots may appear on leaves.",
        "prevention": "Use healthy seeds and maintain proper field hygiene."
    },

    "Tomato_Early_blight": {
        "description": "A fungal disease affecting tomato plants.",
        "symptoms": "Dark spots with concentric ring patterns on leaves.",
        "prevention": "Remove infected leaves and avoid prolonged leaf wetness."
    },

    "Tomato_Late_blight": {
        "description": "A serious disease that can spread quickly in favourable conditions.",
        "symptoms": "Dark irregular lesions on leaves.",
        "prevention": "Monitor plants and avoid prolonged leaf wetness."
    },

    "Tomato_Leaf_Mold": {
        "description": "A fungal disease commonly associated with humid conditions.",
        "symptoms": "Yellow patches and mould-like growth on leaves.",
        "prevention": "Improve ventilation and reduce excess humidity."
    },

    "Tomato_Septoria_leaf_spot": {
        "description": "A fungal disease affecting tomato foliage.",
        "symptoms": "Small circular spots with dark borders.",
        "prevention": "Remove infected plant material and avoid overhead watering."
    },

    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "description": "A pest-related condition caused by spider mites.",
        "symptoms": "Leaf stippling and visible webbing may occur.",
        "prevention": "Monitor plants regularly and manage pest populations."
    },

    "Tomato__Target_Spot": {
        "description": "A fungal disease affecting tomato leaves.",
        "symptoms": "Circular lesions with target-like patterns.",
        "prevention": "Maintain good airflow and remove infected leaves."
    },

    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "description": "A viral disease affecting tomato plant growth.",
        "symptoms": "Yellowing and curling of leaves.",
        "prevention": "Control whiteflies and use healthy planting material."
    },

    "Tomato__Tomato_mosaic_virus": {
        "description": "A viral disease affecting tomato leaves.",
        "symptoms": "Mosaic-like light and dark green leaf patterns.",
        "prevention": "Maintain sanitation and use disease-free seeds."
    },

    "Tomato_healthy": {
        "description": "No disease symptoms were identified by the model.",
        "symptoms": "The leaf is classified as healthy by the model.",
        "prevention": "Continue regular plant monitoring and good crop practices."
    }
}


# --------------------------------------------------
# PREDICTION FUNCTION
# --------------------------------------------------

def predict_disease(image_bytes):

    if session is None:
        raise HTTPException(
            status_code=500,
            detail="AI model is not loaded."
        )

    image_array = preprocess_image(image_bytes)

    try:
        outputs = session.run(
            [output_name],
            {input_name: image_array}
        )

        predictions = np.asarray(
            outputs[0]
        ).reshape(-1)

        if len(predictions) != len(CLASS_NAMES):
            raise ValueError(
                "Model output does not match configured disease classes."
            )

        shifted = predictions - np.max(predictions)

        exp_values = np.exp(shifted)

        probabilities = (
            exp_values / np.sum(exp_values)
        )

        predicted_index = int(
            np.argmax(probabilities)
        )

        disease = CLASS_NAMES[predicted_index]

        confidence = float(
            probabilities[predicted_index] * 100
        )

        return disease, round(confidence, 2)

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

@app.get("/")
def root():

    return {
        "success": True,
        "message": "Tomato AI Disease Detection API is running"
    }


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "success": True,
        "model_loaded": session is not None,
        "message": "Backend is healthy"
    }


# --------------------------------------------------
# DATABASE TEST
# --------------------------------------------------

@app.get("/api/database-test")
def database_test():

    try:
        history = get_prediction_history()

        return {
            "success": True,
            "database_connected": True,
            "message": "Database connection successful",
            "total_records": len(history)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Database test failed: {str(e)}"
        )


# --------------------------------------------------
# PREDICTION API
# --------------------------------------------------

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image file."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    disease, confidence = predict_disease(image_bytes)

    history_saved = False
    history_message = "Prediction completed, but history was not saved."

    try:
        save_prediction(
            disease,
            confidence,
            None
        )

        history_saved = True
        history_message = "Prediction saved successfully."

    except Exception as e:
        history_message = f"History save failed: {str(e)}"

    disease_info = DISEASE_INFO.get(
        disease,
        {
            "description": "Disease information unavailable.",
            "symptoms": "Please consult an agricultural expert.",
            "prevention": "Follow recommended crop management practices."
        }
    )

    return {
        "success": True,
        "disease": disease,
        "confidence": confidence,
        "message": "Tomato disease prediction completed.",
        "history_saved": history_saved,
        "history_message": history_message,
        "disease_info": disease_info
    }


# --------------------------------------------------
# PREDICTION HISTORY API
# --------------------------------------------------

@app.get("/api/history")
def prediction_history():

    try:
        history = get_prediction_history()

        return {
            "success": True,
            "total": len(history),
            "history": history
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Could not retrieve prediction history: {str(e)}"
        )


# --------------------------------------------------
# IMAGE UPLOAD API
# --------------------------------------------------

@app.post("/api/upload-image")
async def upload_image(file: UploadFile = File(...)):

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    image_bytes = await file.read()

    if not image_bytes:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty."
        )

    try:
        Image.open(
            io.BytesIO(image_bytes)
        ).verify()

        return {
            "success": True,
            "message": "Image uploaded successfully.",
            "filename": file.filename
        }

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file."
        )