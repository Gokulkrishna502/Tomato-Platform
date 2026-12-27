
import os
import io
import numpy as np
import onnxruntime as ort

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.database import save_prediction, get_prediction_history


# ==================================================
# FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Tomato AI Disease Detection API",
    description="AI-powered Tomato Leaf Disease Detection Platform",
    version="2.0.0"
)


# ==================================================
# CORS CONFIGURATION
# ==================================================

origins = [
    "https://tomato-platform.vercel.app",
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


# ==================================================
# MODEL CONFIGURATION
# ==================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DISEASE_MODEL_PATH = os.path.join(
    BASE_DIR,
    "tomato_disease_model.onnx"
)

VALIDATOR_MODEL_PATH = os.path.join(
    BASE_DIR,
    "tomato_validator.onnx"
)

VALIDATOR_THRESHOLD = 0.50

MAX_IMAGE_SIZE = 10 * 1024 * 1024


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


# ==================================================
# DISEASE INFORMATION
# Preserve/add your existing entries here.
# ==================================================

DISEASE_INFO = {
    "Tomato_Bacterial_spot": {
        "description": "A bacterial disease affecting tomato leaves.",
        "symptoms": "Dark spots on leaves.",
        "prevention": "Use healthy planting material and maintain field sanitation."
    },
    "Tomato_Early_blight": {
        "description": "A fungal disease affecting tomato leaves.",
        "symptoms": "Brown spots with concentric rings.",
        "prevention": "Remove infected leaves and maintain good airflow."
    },
    "Tomato_Late_blight": {
        "description": "A serious disease affecting tomato plants.",
        "symptoms": "Dark lesions and leaf damage.",
        "prevention": "Avoid prolonged leaf wetness and use healthy planting material."
    },
    "Tomato_Leaf_Mold": {
        "description": "A fungal disease affecting tomato foliage.",
        "symptoms": "Yellow patches and mold growth.",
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
        "symptoms": "Mosaic-like light and dark green patterns.",
        "prevention": "Maintain sanitation and use disease-free seeds."
    },
    "Tomato_healthy": {
        "description": "No disease symptoms were identified by the model.",
        "symptoms": "The leaf is classified as healthy by the model.",
        "prevention": "Continue regular plant monitoring and good crop practices."
    }
}


# ==================================================
# LOAD DISEASE MODEL
# ==================================================

session = None
input_name = None
output_name = None

try:
    session = ort.InferenceSession(
        DISEASE_MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("Tomato disease model loaded successfully!")

except Exception as e:
    print("Disease model loading error:", str(e))


# ==================================================
# LOAD TOMATO VALIDATOR
# ==================================================

validator_session = None
validator_input_name = None
validator_output_name = None

try:
    validator_session = ort.InferenceSession(
        VALIDATOR_MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

    validator_input_name = (
        validator_session.get_inputs()[0].name
    )

    validator_output_name = (
        validator_session.get_outputs()[0].name
    )

    print("Tomato Validator loaded successfully!")

except Exception as e:
    print("Validator loading error:", str(e))


# ==================================================
# IMAGE VALIDATION
# ==================================================

def open_image(image_bytes):

    try:
        image = Image.open(
            io.BytesIO(image_bytes)
        )

        image.verify()

        image = Image.open(
            io.BytesIO(image_bytes)
        ).convert("RGB")

        return image

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Invalid image file. Please upload a valid image."
        )


# ==================================================
# VALIDATOR PREPROCESSING
# ==================================================

def preprocess_validator_image(image):

    image = image.resize((160, 160))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==================================================
# TOMATO VALIDATION
# ==================================================

def validate_tomato(image):

    if validator_session is None:
        raise HTTPException(
            status_code=503,
            detail="Tomato validation model is unavailable."
        )

    try:
        image_array = preprocess_validator_image(image)

        output = validator_session.run(
            [validator_output_name],
            {
                validator_input_name: image_array
            }
        )

        tomato_probability = float(
            np.asarray(output[0]).reshape(-1)[0]
        )

        if not np.isfinite(tomato_probability):
            raise ValueError("Invalid validator output.")

        tomato_probability = float(
            np.clip(tomato_probability, 0.0, 1.0)
        )

        is_tomato = (
            tomato_probability >= VALIDATOR_THRESHOLD
        )

        return (
            is_tomato,
            round(tomato_probability * 100, 2)
        )

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Tomato validation failed: {str(e)}"
        )


# ==================================================
# DISEASE MODEL PREPROCESSING
# ==================================================

def preprocess_image(image):

    image = image.resize((224, 224))

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# ==================================================
# DISEASE PREDICTION
# ==================================================

def predict_disease(image):

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Disease detection model is unavailable."
        )

    try:
        image_array = preprocess_image(image)

        outputs = session.run(
            [output_name],
            {
                input_name: image_array
            }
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

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# ==================================================
# ROOT ENDPOINT
# ==================================================

@app.get("/")
def root():

    return {
        "success": True,
        "message": "Tomato AI Disease Detection API is running.",
        "validator_loaded": validator_session is not None,
        "disease_model_loaded": session is not None
    }


# ==================================================
# HEALTH CHECK
# ==================================================

@app.get("/api/health")
def health_check():

    return {
        "success": True,
        "validator_loaded": validator_session is not None,
        "disease_model_loaded": session is not None
    }


# ==================================================
# DATABASE TEST
# ==================================================

@app.get("/api/database-test")
def database_test():

    try:
        history = get_prediction_history()

        return {
            "success": True,
            "database": "Connected",
            "total_predictions": len(history)
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Database test failed: {str(e)}"
        )


# ==================================================
# PREDICTION API
# ==================================================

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

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    image = open_image(image_bytes)

    # STEP 1: TOMATO VALIDATION

    is_tomato, tomato_confidence = validate_tomato(image)

    if not is_tomato:

        return {
            "success": False,
            "is_tomato": False,
            "tomato_confidence": tomato_confidence,
            "message": (
                "This image does not appear to contain a tomato leaf. "
                "Please upload a clear tomato leaf image."
            )
        }

    # STEP 2: DISEASE PREDICTION

    disease, confidence = predict_disease(image)

    # STEP 3: SAVE HISTORY

    history_saved = False

    history_message = (
        "Prediction completed, but history was not saved."
    )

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

    # STEP 4: DISEASE INFORMATION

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
        "is_tomato": True,
        "tomato_confidence": tomato_confidence,
        "disease": disease,
        "confidence": confidence,
        "message": "Tomato disease prediction completed.",
        "history_saved": history_saved,
        "history_message": history_message,
        "disease_info": disease_info
    }


# ==================================================
# PREDICTION HISTORY API
# ==================================================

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


# ==================================================
# IMAGE UPLOAD API
# ==================================================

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

    if len(image_bytes) > MAX_IMAGE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Image size must not exceed 10 MB."
        )

    open_image(image_bytes)

    return {
        "success": True,
        "message": "Image uploaded successfully.",
        "filename": file.filename
    }
