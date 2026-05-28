from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

# Inisialisasi FastAPI
app = FastAPI(title="Depression Prediction API", description="API untuk memprediksi tingkat depresi menggunakan Logistic Regression")

try:
    # Load model yang sudah disimpan
    model = joblib.load('saved_models/depression_model.pkl')
except Exception as e:
    print(f"Error loading model: {e}")

# Definisikan model request menggunakan Pydantic
class PredictionRequest(BaseModel):
    age: str
    gender: str
    university: str
    department: str
    academic_year: str
    cgpa: str
    scholarship: str
    q1: int
    q2: int
    q3: int
    q4: int
    q5: int
    q6: int
    q7: int
    q8: int
    q9: int

# Endpoint untuk prediksi
@app.post("/predict")
def predict_depression(data: PredictionRequest):
    try:
        # Buat DataFrame dari input data
        # Ini penting agar Preprocessor Scikit-Learn mengenali kolomnya
        input_data = {
            "1. Age": [data.age],
            "2. Gender": [data.gender],
            "3. University": [data.university],
            "4. Department": [data.department],
            "5. Academic Year": [data.academic_year],
            "6. Current CGPA": [data.cgpa],
            "7. Did you receive a waiver or scholarship at your university?": [data.scholarship],
            "1. In a semester, how often have you had little interest or pleasure in doing things?": [data.q1],
            "2. In a semester, how often have you been feeling down, depressed or hopeless?": [data.q2],
            "3. In a semester, how often have you had trouble falling or staying asleep, or sleeping too much? ": [data.q3],
            "4. In a semester, how often have you been feeling tired or having little energy? ": [data.q4],
            "5. In a semester, how often have you had poor appetite or overeating? ": [data.q5],
            "6. In a semester, how often have you been feeling bad about yourself - or that you are a failure or have let yourself or your family down? ": [data.q6],
            "7. In a semester, how often have you been having trouble concentrating on things, such as reading the books or watching television? ": [data.q7],
            "8. In a semester, how often have you moved or spoke too slowly for other people to notice? Or you've been moving a lot more than usual because you've been restless? ": [data.q8],
            "9. In a semester, how often have you had thoughts that you would be better off dead, or of hurting yourself? ": [data.q9]
        }
        
        # Konversi input data menjadi DataFrame
        df_input = pd.DataFrame(input_data)
        
        # Lakukan prediksi menggunakan model yang sudah diload
        prediction = model.predict(df_input)
        
        # Kembalikan hasil prediksi dalam format JSON
        return {
            "status": "success",
            "prediction": prediction[0]
        }
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Endpoint root untuk memastikan API berjalan
@app.get("/")
def read_root():
    return {"message": "Welcome to the Depression Prediction API!"}