from fastapi import FastAPI
import pandas as pd
import numpy as np
import joblib

app = FastAPI()

model = joblib.load("xgb_price_model.pkl")
region_mean = joblib.load("region_mean.pkl")
rf_model = joblib.load("rf_invest_model.pkl")


@app.get("/")
def home():
    return {"message": "API çalışıyor"}


@app.post("/predict")
def predict(data: dict):
    try:
        df = pd.DataFrame([data])

        df["Toplam_Oda"] = df["Oda_Sayısı"] + df["Banyo_Sayısı"]
        df["Yeni_Bina"] = (df["Binanın_Yaşı"] <= 5).astype(int)
        df["Yuksek_Kat"] = (df["Bulunduğu_Kat"] > 5).astype(int)
        df["Kat_Yas_Orani"] = df["Bulunduğu_Kat"] / (df["Binanın_Yaşı"] + 1)
        df["Oda_Basina_M2"] = df["Net_Metrekare"] / df["Oda_Sayısı"]

        # Modelin eğitimde gördüğü kolon sırası
        model_columns = list(model.feature_names_in_)
        df = df[model_columns]

        fiyat_log = model.predict(df)[0]
        tahmini_fiyat = np.expm1(fiyat_log) * 1e7

        invest_df = df[[
            "Şehir",
            "Toplam_Oda",
            "Yeni_Bina",
            "Yuksek_Kat",
            "Yatırıma_Uygunluk",
            "Bulunduğu_Kat",
            "Binanın_Yaşı"
        ]]

        yatirim_skoru = rf_model.predict(invest_df)[0]

        return {
            "tahmini_fiyat": round(float(tahmini_fiyat), 2),
            "yatirim_skoru": round(float(yatirim_skoru), 2)
        }

    except Exception as e:
        return {"error": str(e)}