import pandas as pd
import gradio as gr
import joblib
import os

# Eğitilmiş model ve özellik sırası yüklenir.
model_data = joblib.load("churn_model.joblib")
final_model = model_data["model"]
feature_columns = model_data["feature_columns"]


def churn_prediction(
    gender, senior, partner, dependents, tenure,
    phone_service, multiple_lines, internet_service,
    online_security, online_backup, device_protection,
    tech_support, streaming_tv, streaming_movies,
    contract, paperless_billing, payment_method,
    monthly_charges, total_charges
):
    monthly_charges = float(monthly_charges)
    total_charges = float(total_charges)
    if phone_service == "No":
        multiple_lines = "No phone service"

    if internet_service == "No":
        online_security = online_backup = device_protection = "No internet service"
        tech_support = streaming_tv = streaming_movies = "No internet service"

    customer_encoded = pd.DataFrame(
        0, index=[0], columns=feature_columns
    )
    customer_encoded.loc[0, "SeniorCitizen"] = int(senior)
    customer_encoded.loc[0, "tenure"] = tenure
    customer_encoded.loc[0, "MonthlyCharges"] = monthly_charges
    customer_encoded.loc[0, "TotalCharges"] = total_charges

    categories = {
        "gender": gender,
        "Partner": partner,
        "Dependents": dependents,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method
    }

    for column, value in categories.items():
        feature = f"{column}_{value}"
        if feature in customer_encoded.columns:
            customer_encoded.loc[0, feature] = 1

    prediction = final_model.predict(customer_encoded)[0]
    probabilities = final_model.predict_proba(customer_encoded)[0]
    churn_probability = probabilities[
        list(final_model.classes_).index(1)
    ]
    risk_percent = churn_probability * 100

    if risk_percent < 30:
        risk = "DÜŞÜK RİSK"
        recommendation = "Müşteri memnuniyetini korumaya yönelik çalışmalar sürdürülmelidir."
    elif risk_percent < 60:
        risk = "ORTA RİSK"
        recommendation = "Müşteri takip edilmeli ve ihtiyaçlarına uygun hizmet seçenekleri sunulmalıdır."
    else:
        risk = "YÜKSEK RİSK"
        recommendation = "Müşteriyle iletişime geçilmeli, memnuniyetsizlik nedenleri araştırılmalı ve uygun teklifler sunulmalıdır."

    prediction_text = (
        "Müşterinin kaybedilmesi bekleniyor."
        if prediction == 1
        else "Müşterinin şirkette kalması bekleniyor."
    )

    result = (
        f"Tahmini müşteri kaybı olasılığı: %{risk_percent:.2f}\n"
        f"Risk seviyesi: {risk}\n\n{prediction_text}"
    )
    return result, recommendation


demo = gr.Interface(
    fn=churn_prediction,
    inputs=[
        gr.Dropdown([("Kadın", "Female"), ("Erkek", "Male")], label="Cinsiyet"),
        gr.Dropdown([("Hayır", 0), ("Evet", 1)], label="65 yaş üstü"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No")], label="Partneri var mı?"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No")], label="Bakmakla yükümlü olduğu kişi"),
        gr.Slider(0, 72, value=12, step=1, label="Şirkette kalma süresi (ay)"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No")], label="Telefon hizmeti"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("Telefon hizmeti yok", "No phone service")], label="Birden fazla hat"),
        gr.Dropdown([("DSL", "DSL"), ("Fiber optik", "Fiber optic"), ("İnternet hizmeti yok", "No")], label="İnternet hizmeti"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="Online güvenlik"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="Online yedekleme"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="Cihaz koruma"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="Teknik destek"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="TV yayın hizmeti"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No"), ("İnternet hizmeti yok", "No internet service")], label="Film yayın hizmeti"),
        gr.Dropdown([("Aylık", "Month-to-month"), ("Bir yıllık", "One year"), ("İki yıllık", "Two year")], label="Sözleşme türü"),
        gr.Dropdown([("Evet", "Yes"), ("Hayır", "No")], label="Elektronik fatura"),
        gr.Dropdown([
            ("Elektronik çek", "Electronic check"),
            ("Posta yoluyla çek", "Mailed check"),
            ("Otomatik banka havalesi", "Bank transfer (automatic)"),
            ("Otomatik kredi kartı", "Credit card (automatic)")
        ], label="Ödeme yöntemi"),
        gr.Number(value=70, minimum=0, label="Aylık ücret"),
        gr.Number(value=840, minimum=0, label="Toplam ödeme tutarı")
    ],
    outputs=[
        gr.Textbox(label="Müşteri Kaybı Tahmini", lines=4),
        gr.Textbox(label="Karar Destek Önerisi", lines=4)
    ],
    title="TELEKOMÜNİKASYON MÜŞTERİ KAYBI KARAR DESTEK SİSTEMİ",
    description="Müşteri bilgilerini girerek kayıp olasılığını ve risk seviyesini öğrenebilirsiniz.",
    submit_btn="Müşteri Kaybını Tahmin Et",
    clear_btn="Bilgileri Temizle",
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
