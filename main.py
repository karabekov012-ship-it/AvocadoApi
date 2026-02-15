from fastapi import FastAPI
import joblib
import uvicorn
from pydantic import BaseModel

app = FastAPI()

model = joblib.load('model (5).pkl')
scaler = joblib.load('scaler (7).pkl')

class AvocadoSchema(BaseModel):
    firmness: float
    hue: int
    saturation: int
    brightness: int
    sound_db: int
    weight_g: int
    size_cm3: int
    color_category: str

@app.post('/predict/')
async def predict(ripeness: AvocadoSchema):
    ripeness_dict = ripeness.dict()

    new_color = ripeness_dict.pop('color_category')
    color1or_0 = [
        1 if new_color == 'dark green' else 0,
        1 if new_color == 'green' else 0,
        1 if new_color == 'purple' else 0
    ]

    features = list(ripeness_dict.values()) + color1or_0
    scaled_data = scaler.transform([features])
    pred = model.predict(scaled_data)[0]

    return {
        "predicted_ripeness": pred
    }

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8001)