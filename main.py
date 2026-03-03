from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
import numpy as np

# إنشاء خادم FastAPI
app = FastAPI(title="Alwaha AI Engine API", version="1.0")

print("⏳ جاري تحميل عقل محرك الواحة...")
# تحميل النموذج الذي دربناه في Colab
model = tf.keras.models.load_model('alwaha_wide_deep_model.keras')
print("✅ تم تحميل النموذج بنجاح ومستعد لاستقبال الطلبات!")

# ---------------------------------------------------------
# تعريف هيكل البيانات الذي نتوقعه من Laravel (JSON Format)
# ---------------------------------------------------------
class RecommendationRequest(BaseModel):
    user_id: int
    target_product_id: int
    session_history: list[int]  # مصفوفة تحتوي على آخر 10 منتجات

# ---------------------------------------------------------
# نقطة الاتصال (Endpoint) التي سيطلبها Laravel
# ---------------------------------------------------------
@app.post("/api/predict")
def predict_recommendation(request: RecommendationRequest):
    # 1. تحويل البيانات القادمة إلى مصفوفات NumPy يفهمها النموذج
    user_input = np.array([[request.user_id]])
    target_product_input = np.array([[request.target_product_id]])
    
    # التأكد من أن قصة التصفح لا تتجاوز 10 منتجات، أو إكمالها بالأصفار إذا كانت أقل
    history = request.session_history[:10]
    while len(history) < 10:
        history.append(0)
    session_history_input = np.array([history])

    # 2. تجهيز قاموس المدخلات
    inference_inputs = {
        "user_id": user_input,
        "target_product_id": target_product_input,
        "session_history": session_history_input
    }

    # 3. اتخاذ القرار (Inference)
    prediction = model.predict(inference_inputs, verbose=0)
    score = float(prediction[0][0])
    percentage = round(score * 100, 2)

    # 4. إرجاع النتيجة إلى Laravel بصيغة JSON
    return {
        "status": "success",
        "user_id": request.user_id,
        "product_id": request.target_product_id,
        "recommendation_score": percentage,
        "is_recommended": percentage > 50.0  # true إذا كانت النسبة أعلى من 50%
    }