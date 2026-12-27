
from supabase import create_client
from app.config import SUPABASE_URL, SUPABASE_SECRET_KEY


# ==========================================
# TOMATO AI - SUPABASE DATABASE
# ==========================================

_supabase = None


# ==========================================
# CONNECT TO SUPABASE
# ==========================================

def get_supabase():

    global _supabase

    if _supabase is None:

        if not SUPABASE_URL:
            raise RuntimeError("SUPABASE_URL is missing in supa.env")

        if not SUPABASE_SECRET_KEY:
            raise RuntimeError("SUPABASE_SECRET_KEY is missing in supa.env")

        _supabase = create_client(
            SUPABASE_URL,
            SUPABASE_SECRET_KEY
        )

    return _supabase


# ==========================================
# SAVE PREDICTION
# ==========================================

def save_prediction(disease, confidence, image_url=None):

    try:

        supabase = get_supabase()

        prediction_data = {
            "disease": str(disease),
            "confidence": float(confidence),
            "image_url": image_url
        }

        response = (
            supabase
            .table("predictions")
            .insert(prediction_data)
            .execute()
        )

        return response.data

    except Exception as e:

        print("Prediction save error:", str(e))
        raise


# ==========================================
# GET PREDICTION HISTORY
# ==========================================

def get_prediction_history():

    try:

        supabase = get_supabase()

        response = (
            supabase
            .table("predictions")
            .select("*")
            .order("created_at", desc=True)
            .execute()
        )

        return response.data

    except Exception as e:

        print("Prediction history error:", str(e))
        raise


# ==========================================
# DATABASE CONNECTION TEST
# ==========================================

def test_database_connection():

    try:

        supabase = get_supabase()

        response = (
            supabase
            .table("predictions")
            .select("id")
            .limit(1)
            .execute()
        )

        return {
            "success": True,
            "message": "Supabase database connected successfully."
        }

    except Exception as e:

        return {
            "success": False,
            "message": str(e)
        }
