import os
from dotenv import load_dotenv
from supabase import create_client, Client


# --------------------------------------------------
# LOAD ENVIRONMENT VARIABLES
# --------------------------------------------------

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

ENV_PATH = os.path.join(BASE_DIR, ".env")

load_dotenv(ENV_PATH)


# --------------------------------------------------
# SUPABASE CONFIGURATION
# --------------------------------------------------

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_KEY = os.getenv("SUPABASE_SECRET_KEY")


# --------------------------------------------------
# SAFE ENVIRONMENT DIAGNOSTICS
# --------------------------------------------------

print("----------------------------------------")
print("SUPABASE ENVIRONMENT CHECK")
print("----------------------------------------")

print(
    "SUPABASE_URL configured:",
    bool(SUPABASE_URL)
)

print(
    "SUPABASE_SECRET_KEY configured:",
    bool(SUPABASE_KEY)
)

print("----------------------------------------")


# --------------------------------------------------
# CREATE SUPABASE CONNECTION
# --------------------------------------------------

supabase: Client = None

if SUPABASE_URL and SUPABASE_KEY:

    try:

        supabase = create_client(
            SUPABASE_URL,
            SUPABASE_KEY
        )

        print("Supabase client initialized successfully!")

    except Exception as e:

        print(
            "Supabase initialization failed:",
            str(e)
        )

else:

    print(
        "WARNING: Supabase credentials are missing."
    )


# --------------------------------------------------
# DATABASE CONNECTION CHECK
# --------------------------------------------------

def check_database_connection():

    if supabase is None:

        raise Exception(
            "Supabase credentials are missing. "
            "Check SUPABASE_URL and SUPABASE_SECRET_KEY."
        )

    return True


# --------------------------------------------------
# SAVE PREDICTION
# --------------------------------------------------

def save_prediction(
    disease,
    confidence,
    image_url=None
):

    check_database_connection()

    data = {
        "disease": disease,
        "confidence": confidence,
        "image_url": image_url
    }

    try:

        response = (
            supabase
            .table("predictions")
            .insert(data)
            .execute()
        )

        print("Prediction saved successfully!")

        return response.data

    except Exception as e:

        print(
            "Prediction save error:",
            str(e)
        )

        raise Exception(
            f"Could not save prediction: {str(e)}"
        )


# --------------------------------------------------
# GET PREDICTION HISTORY
# --------------------------------------------------

def get_prediction_history():

    check_database_connection()

    try:

        response = (
            supabase
            .table("predictions")
            .select("*")
            .order(
                "created_at",
                desc=True
            )
            .execute()
        )

        print(
            "Prediction history retrieved successfully!"
        )

        return response.data

    except Exception as e:

        print(
            "History retrieval error:",
            str(e)
        )

        raise Exception(
            f"Could not retrieve prediction history: {str(e)}"
        )