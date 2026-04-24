
 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
 
# -------------------------------
# 1. VERİYİ OKU
# -------------------------------
df = pd.read_csv("home_price.csv")
 
# -------------------------------
# 2. KOLONLARI SİL
# -------------------------------
df.drop([
    "Brüt_Metrekare", "Eşya_Durumu", "Isıtma_Tipi",
    "Takas", "Tapu_Durumu", "Kullanım_Durumu"
], axis=1, inplace=True, errors="ignore")
 
# -------------------------------
# 3. KAT DÖNÜŞÜMÜ
# -------------------------------
def kat_convert(x):
    x = str(x)
    if "Zemin" in x or "Giriş" in x:
        return 0
    try:
        return int(x.split(".")[0])
    except:
        return np.nan
df["Bulunduğu_Kat"] = df["Bulunduğu_Kat"].apply(kat_convert)
 
# -------------------------------
# 4. YAŞ DÖNÜŞÜMÜ
# -------------------------------
def yas_convert(x):
    x = str(x)
    if "Yeni" in x:
        return 0
    elif "Ve Üzeri" in x:
        return 25
    elif "-" in x:
        return int(x.split("-")[0])
    try:
        return int(x)
    except:
        return np.nan
df["Binanın_Yaşı"] = df["Binanın_Yaşı"].apply(yas_convert)
 
# -------------------------------
# 5. FEATURE ENGINEERING
# -------------------------------
df["Toplam_Oda"] = df["Oda_Sayısı"] + df["Banyo_Sayısı"]
df["Yeni_Bina"] = (df["Binanın_Yaşı"] <= 5).astype(int)
df["Yuksek_Kat"] = (df["Bulunduğu_Kat"] > 5).astype(int)
df["Kat_Yas_Orani"] = df["Bulunduğu_Kat"] / (df["Binanın_Yaşı"] + 1)
df["Oda_Basina_M2"] = df["Net_Metrekare"] / df["Oda_Sayısı"]
 
# -------------------------------
# 6. ŞEHİR → PLAKA KODU
# -------------------------------
sehir_map = { "adana":1,"adiyaman":2,"afyonkarahisar":3,"agri":4,"amasya":5,"ankara":6,"antalya":7,"artvin":8,"aydin":9,
              "balikesir":10,"bilecik":11,"bingol":12,"bitlis":13,"bolu":14,"burdur":15,"bursa":16,"canakkale":17,"cankiri":18,
              "corum":19,"denizli":20,"diyarbakir":21,"edirne":22,"elazig":23,"erzincan":24,"erzurum":25,"eskisehir":26,
              "gaziantep":27,"giresun":28,"gumushane":29,"hakkari":30,"hatay":31,"isparta":32,"mersin":33,"istanbul":34,
              "izmir":35,"kars":36,"kastamonu":37,"kayseri":38,"kirklareli":39,"kirsehir":40,"kocaeli":41,"konya":42,
              "kutahya":43,"malatya":44,"manisa":45,"kahramanmaras":46,"mardin":47,"mugla":48,"mus":49,"nevsehir":50,
              "nigde":51,"ordu":52,"rize":53,"sakarya":54,"samsun":55,"siirt":56,"sinop":57,"sivas":58,"tekirdag":59,
              "tokat":60,"trabzon":61,"tunceli":62,"sanliurfa":63,"usak":64,"van":65,"yozgat":66,"zonguldak":67,
              "aksaray":68,"bayburt":69,"karaman":70,"kirikkale":71,"batman":72,"sirnak":73,"bartin":74,"ardahan":75,
              "igdir":76,"yalova":77,"karabuk":78,"kilis":79,"osmaniye":80,"duzce":81 }
df["Şehir"] = df["Şehir"].str.lower().map(sehir_map).fillna(0)
 
# -------------------------------
# 7. YATIRIMA UYGUNLUK → 0/1
# -------------------------------
df["Yatırıma_Uygunluk"] = df["Yatırıma_Uygunluk"].map({
    "Uygun": 1, "Bilinmiyor": 0, "": 0, np.nan: 0
}).astype(int)
 
# -------------------------------
# 8. NA TEMİZLEME
# -------------------------------
df.fillna(df.median(numeric_only=True), inplace=True)
 
# -------------------------------
# 9. OUTLIER TEMİZLEME
# -------------------------------
df = df[df["Fiyat"] < df["Fiyat"].quantile(0.99)]
 
# -------------------------------
# 10. X - Y AYIR (FİYAT MODELİ)
# -------------------------------
X = df.drop("Fiyat", axis=1)
y = np.log1p(df["Fiyat"] / 1e7)
 
# -------------------------------
# 11. SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
 
# -------------------------------
# 12. XGBOOST MODEL & GRID SEARCH
# -------------------------------
xgb = XGBRegressor(objective='reg:squarederror', random_state=42)
params = {'n_estimators':[200,400], 'max_depth':[4,6], 'learning_rate':[0.05,0.1], 'subsample':[0.8,1]}
grid = GridSearchCV(xgb, params, cv=5, scoring='r2', n_jobs=-1)
grid.fit(X_train, y_train)
model = grid.best_estimator_
 
# -------------------------------
# 13. FİYAT MODELİ METRİKLERİ
# -------------------------------
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("En iyi parametreler:", grid.best_params_)
print("Test R²:", r2)
print("MAE:", mae)
print("RMSE:", rmse)
 
# -------------------------------
# 14. TAHMİN DATAFRAME (TEST SETİ)
# -------------------------------
sonuc_df = X_test.copy()
sonuc_df["Gerçek_Fiyat"] = y_test.values
sonuc_df["Tahmin_Fiyat"] = y_pred
 
# -------------------------------
# 15. BÖLGE ORTALAMA (SADECE TRAIN SETİNDEN)
# -------------------------------
train_df = X_train.copy()
train_df["Tahmin_Fiyat"] = model.predict(X_train)
region_mean = train_df.groupby("Şehir")["Tahmin_Fiyat"].mean().to_dict()
sonuc_df["Bölge_Ortalama_Fiyat"] = sonuc_df["Şehir"].map(region_mean)
sonuc_df["Getiri_Potansiyeli"] = (sonuc_df["Bölge_Ortalama_Fiyat"] - sonuc_df["Tahmin_Fiyat"]) / sonuc_df["Bölge_Ortalama_Fiyat"]
 
# -------------------------------
# 16. BASE YATIRIM SKORU (LABEL)
# -------------------------------
sonuc_df["Yatırım_Skoru_Label"] = (
    sonuc_df["Getiri_Potansiyeli"] * 50 +
    sonuc_df["Yeni_Bina"] * 15 +
    sonuc_df["Yuksek_Kat"] * 10 +
    sonuc_df["Yatırıma_Uygunluk"] * 25 +
    sonuc_df["Bulunduğu_Kat"] * 2 +
    sonuc_df["Binanın_Yaşı"] * -0.5
)
sonuc_df["Yatırım_Skoru_Label"] = 100 * (
    (sonuc_df["Yatırım_Skoru_Label"] - sonuc_df["Yatırım_Skoru_Label"].min()) /
    (sonuc_df["Yatırım_Skoru_Label"].max() - sonuc_df["Yatırım_Skoru_Label"].min())
)
 
# -------------------------------
# -------------------------------
# 17. RANDOM FOREST MODELİ (YATIRIM SKORU) - TAM TEST SETİ
# -------------------------------
X_invest = sonuc_df[["Şehir","Toplam_Oda","Yeni_Bina","Yuksek_Kat",
                     "Yatırıma_Uygunluk","Bulunduğu_Kat","Binanın_Yaşı"]]
y_invest = sonuc_df["Yatırım_Skoru_Label"]
 
rf_model = RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42)
rf_model.fit(X_invest, y_invest)  # Tüm test setini kullanarak eğitim
 
# Tahmini skorları tüm dataframe'e atıyoruz
sonuc_df["Tahmini_Yatırım_Skoru"] = rf_model.predict(X_invest)
 
# -------------------------------
# 18. YATIRIM MODELİ METRİKLERİ
# -------------------------------
r2_invest = r2_score(sonuc_df["Yatırım_Skoru_Label"], sonuc_df["Tahmini_Yatırım_Skoru"])
mae_invest = mean_absolute_error(sonuc_df["Yatırım_Skoru_Label"], sonuc_df["Tahmini_Yatırım_Skoru"])
rmse_invest = np.sqrt(mean_squared_error(sonuc_df["Yatırım_Skoru_Label"], sonuc_df["Tahmini_Yatırım_Skoru"]))
 
print("\n--- Yatırım Modeli Performansı ---")
print("R² Score:", r2_invest)
print("MAE:", mae_invest)
print("RMSE:", rmse_invest)
 
# 19.FİYATLARI GERÇEK DEĞERE ÇEVİR + FORMATLA
# -------------------------------
sonuc_df["Gerçek_Fiyat"] = np.expm1(sonuc_df["Gerçek_Fiyat"]) * 1e7
sonuc_df["Tahmin_Fiyat"] = np.expm1(sonuc_df["Tahmin_Fiyat"]) * 1e7
sonuc_df["Bölge_Ortalama_Fiyat"] = np.expm1(sonuc_df["Bölge_Ortalama_Fiyat"]) * 1e7
 
for col in ["Gerçek_Fiyat", "Tahmin_Fiyat", "Bölge_Ortalama_Fiyat"]:
    sonuc_df[col] = sonuc_df[col].apply(lambda x: f"{x:,.2f}")
 
# -------------------------------
# 20. EN İYİ 10 YATIRIM
# -------------------------------
print("\n--- En İyi 10 Yatırım ---")
print(sonuc_df.sort_values("Tahmini_Yatırım_Skoru", ascending=False).head(10))


joblib.dump(model, "xgb_price_model.pkl")
joblib.dump(region_mean, "region_mean.pkl")
joblib.dump(rf_model, "rf_invest_model.pkl")

print("Modeller kaydedildi.")
