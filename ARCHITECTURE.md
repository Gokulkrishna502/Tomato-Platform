\# Tomato AI – System Architecture



\## 1. Project Overview



Tomato AI is an AI-powered web application designed to identify tomato leaf diseases from uploaded images. It also validates whether an uploaded image belongs to a tomato leaf before performing disease classification.



\## 2. Technology Stack



| Component | Technology |

|---|---|

| Frontend | React.js, Vite |

| Backend | Python, FastAPI |

| AI Model Runtime | ONNX Runtime |

| Image Processing | Pillow, NumPy |

| Database | Supabase PostgreSQL |

| Frontend Hosting | Vercel |

| Backend Hosting | Render |



\## 3. System Architecture



\### Image Processing Workflow



1\. User opens the Tomato AI web application.

2\. User uploads a leaf image through the React frontend.

3\. The frontend sends the image to the FastAPI backend.

4\. The backend validates the uploaded image.

5\. The Tomato Validator ONNX model checks whether the image contains a tomato leaf.

6\. If the image is not recognized as a tomato image, the system rejects it.

7\. If the image passes validation, the disease detection model predicts the tomato leaf disease.

8\. The backend returns the prediction and confidence information.

9\. Prediction history is stored in Supabase.

10\. The frontend displays the result to the user.



\## 4. AI Models



\### Tomato Image Validator

\- Model file: `tomato\_validator.onnx`

\- Input size: 160 × 160 pixels

\- Purpose: Distinguishes tomato images from non-tomato images.

\- Classification threshold: 0.50

\- Test accuracy: 98.12%



\### Tomato Disease Detection Model

\- Model file: `tomato\_disease\_model.onnx`

\- Input size: 224 × 224 pixels

\- Purpose: Classifies tomato leaf images into supported disease categories.



\## 5. Database Architecture



Supabase PostgreSQL is used to store prediction history and related application data.



The FastAPI backend communicates with Supabase using configured environment variables.



Sensitive credentials are stored outside the source code.



\## 6. Deployment Architecture



\- Frontend: https://tomato-platform.vercel.app/

\- Backend: https://tomato-platform-5.onrender.com/

\- Backend health endpoint: https://tomato-platform-5.onrender.com/health



\## 7. Future Improvements



\- Improve performance on real-world field images.

\- Add more disease categories.

\- Provide detailed disease management recommendations.

\- Improve prediction history and analytics.

\- Enhance mobile responsiveness.



\## 8. Conclusion



Tomato AI combines image validation, deep learning-based disease classification, web technologies, and cloud database integration to provide an accessible tomato leaf disease detection platform.
