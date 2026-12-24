[gdp_time_series_analysis.py](https://github.com/user-attachments/files/36798232/gdp_time_series_analysis.py)
"""
美國季度 GDP 時間序列分析與預測

資料期間：1947 Q1–2020 Q4（296 季）
最終候選模型：M7 SARIMA(5, 1, 0)(0, 1, 1, 4)

執行前請將 USA_GDP.csv 放在本程式所在的專案根目錄。
本程式以截至 2020 Q4 的資料進行歷史樣本外預測，
預測期間為 2021 Q1–2022 Q4，並非目前 GDP 預測。
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import f_oneway
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.tsa.stattools import adfuller, acf
from statsmodels.tsa.statespace.sarimax import SARIMAX

# 專案根目錄與資料路徑：使用相對路徑，避免綁定個人電腦位置。

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "USA_GDP.csv"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"找不到資料檔：{DATA_PATH}")

data = pd.read_csv(DATA_PATH)

required_columns = {"DATE", "USA_GDP"}
missing_columns = required_columns.difference(data.columns)
if missing_columns:
    raise ValueError(f"資料缺少必要欄位：{sorted(missing_columns)}")

data["DATE"] = pd.to_datetime(data["DATE"], errors="raise")
data["USA_GDP"] = pd.to_numeric(data["USA_GDP"], errors="coerce")
if data["USA_GDP"].isna().any():
    raise ValueError("USA_GDP 欄位含有缺失或無法轉換為數值的內容，請先檢查原始資料。")
if (data["USA_GDP"] <= 0).any():
    raise ValueError("GDP 含有小於或等於 0 的值，無法直接進行 Log 轉換，請先查明原因。")

# 日期欄位已在讀取後轉換為 datetime，以下直接進行資料檢查。

# 3. 基本資料資訊
print("===== 1. 基本資料資訊 =====")
print("資料筆數：", len(data))
print("最早日期：", data["DATE"].min())
print("最晚日期：", data["DATE"].max())
#資料筆數完整：1947 Q1 至 2020 Q4，共 296 季，符合預期。

# 4. 檢查重複日期
print("\n===== 2. 重複日期檢查 =====")
duplicate_count = data["DATE"].duplicated().sum()
print("重複日期數量：", duplicate_count)
if duplicate_count:
    raise ValueError("日期欄位存在重複紀錄，請先查明並處理。")
# 每個季度應只對應一筆觀測值。

# 5. 檢查空值
print("\n===== 3. 空值檢查 =====")
print(data.isnull().sum())
#沒有空值： DATE 和 USA_GDP 欄位都沒有缺失值。

# 6. 檢查日期排序
print("\n===== 4. 日期排序檢查 =====")
is_time_sorted = data["DATE"].is_monotonic_increasing
print("是否按照時間排序：", is_time_sorted)
if not is_time_sorted:
    raise ValueError("日期未依時間由早到晚排序，請先確認資料順序。")
# 時間序列分析必須保留正確的時間先後順序。

# 7. 檢查季度是否缺漏
print("\n===== 5. 季度缺漏檢查 =====")
expected_dates = pd.date_range(
    start="1947-01-01",
    end="2020-10-01",
    freq="QS"
)
missing_dates = expected_dates.difference(data["DATE"])
#沒有季度缺漏： 每一季都有對應的資料紀錄。

print("預期季度數量：", len(expected_dates))
print("實際季度數量：", len(data))
print("缺漏季度數量：", len(missing_dates))
print("缺漏日期：")
if len(missing_dates) == 0:
    print("沒有缺漏季度資料")
else:
    print(missing_dates)
    raise ValueError("季度資料有缺漏，請先確認資料來源與缺漏原因。")

# ===== 第二階段：數值品質檢查 =====

# 6. 檢查資料型態
print("\n===== 6. 資料型態檢查 =====")
print(data.dtypes)
#確認日期與 GDP 欄位的資料型態，確保後續分析可正常進行。

# 7. GDP 敘述統計
print("\n===== 7. GDP 敘述統計 =====")
print(data["USA_GDP"].describe())
# 使用描述統計了解資料尺度與分布。由於 GDP 長期成長，平均數、中位數與標準差
# 會受到時間趨勢及數值尺度影響，不宜單憑這些統計量判定經濟波動或異常值。

# 8. 零值與負值檢查
print("\n===== 8. 零值與負值檢查 =====")
print("零值數量：", (data["USA_GDP"] == 0).sum())
print("負值數量：", (data["USA_GDP"] < 0).sum())
#GDP 數值在這份資料的定義下，若出現零值或負值，就需要進一步追查：
#- 是否資料輸入錯誤？
#- 是否存在特殊編碼？
#- 是否資料來源或計算方式有問題？
# ===== 第三階段：原始資料視覺化 =====

# 9. 繪製 GDP 時間序列折線圖
plt.figure(figsize=(12, 6))

plt.plot(
    data["DATE"],
    data["USA_GDP"],
    label="USA GDP",
    color="blue"
)

plt.title("USA GDP (1947 Q1 - 2020 Q4)")
plt.xlabel("Year")
plt.ylabel("GDP")
plt.legend()
plt.grid(True)

plt.tight_layout()
#調整版面
plt.show()
#發現後期斜率比較大想針對這方面做分析

# ===== 第四階段：對數轉換觀察 =====

# 10. GDP 對數轉換
data["GDP_log"] = np.log(data["USA_GDP"])
# 對數轉換可縮小尺度，並有助於以相對變化角度觀察資料；不保證序列因此平穩。

plt.figure(figsize=(12, 6))

plt.plot(
    data["DATE"],
    data["GDP_log"],
    label="Log USA GDP",
    color="green"
)

plt.title("Log USA GDP (1947 Q1 - 2020 Q4)")
plt.xlabel("Year")
plt.ylabel("Log GDP")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
# ===== 第五階段：平穩性檢定 =====
# 對數轉換與圖形已於上一階段完成。

# 11. 對數 GDP 的 ADF 檢定
adf_result = adfuller(data["GDP_log"])

print("\n===== 11. Log GDP ADF 檢定 =====")
print("ADF Statistic：", adf_result[0])
print("p-value：", adf_result[1])
print("Critical Values：", adf_result[4])
# ADF 的虛無假設為存在單根；p-value = 0.5986，大於 0.05，因此無法拒絕虛無假設。
# 原始 GDP 有明顯上升趨勢。
# 取對數後，尺度變得比較容易觀察，但仍有上升趨勢。
# ADF 檢定 p-value = 0.5986，尚無法拒絕具有單根的虛無假設。

# ===== STEP 12：Log GDP 一階差分 =====

# 1. 計算 Log GDP 一階差分
data["GDP_log_diff"] = data["GDP_log"].diff()

# 2. 繪製一階差分圖
plt.figure(figsize=(12, 6))
plt.plot(
    data["DATE"],
    data["GDP_log_diff"],
    label="Log GDP First Difference",
    color="orange"
)

plt.title("First Difference of Log USA GDP")
plt.xlabel("Year")
plt.ylabel("Log GDP Difference")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 3. 檢查差分後的基本統計
print("\n===== 12. Log GDP 一階差分統計 =====")
print(data["GDP_log_diff"].describe())

# 4. 檢查差分後的空值
print("\n===== 13. 差分後空值檢查 =====")
print(data["GDP_log_diff"].isnull().sum())

# ===== STEP 14：Log GDP 一階差分 ADF 檢定 =====

adf_diff_result = adfuller(data["GDP_log_diff"].dropna())

print("\n===== 14. Log GDP 一階差分 ADF 檢定 =====")
print("ADF Statistic：", adf_diff_result[0])
print("p-value：", adf_diff_result[1])
print("Critical Values：", adf_diff_result[4])
# p-value = 0.2837，大於 0.05，尚無法拒絕 ADF 單根虛無假設。
# ===== STEP 15：加入線性趨勢項的 ADF 檢定 =====

adf_trend_result = adfuller(
    data["GDP_log_diff"].dropna(),
    regression="ct"
)

print("\n===== 15. 一階差分 ADF（含線性趨勢） =====")
print("ADF Statistic：", adf_trend_result[0])
print("p-value：", adf_trend_result[1])
print("Critical Values：", adf_trend_result[4])
# 含線性趨勢的 ADF p-value = 0.3663，仍無法拒絕單根虛無假設。

# ===== STEP 16：一階差分波動觀察 =====

plt.figure(figsize=(12, 6))

plt.plot(
    data["DATE"],
    data["GDP_log_diff"],
    label="Log GDP First Difference",
    color="orange"
)

# 加入零基準線
plt.axhline(
    y=0,
    color="black",
    linestyle="--",
    linewidth=1
)

plt.title("First Difference of Log USA GDP")
plt.xlabel("Year")
plt.ylabel("Log GDP Difference")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 初步觀察不同時期的波動可能不同；此處先作描述性比較，不直接推論結構性變化。
# ===== STEP 17：比較不同時期的波動程度 =====

before_2000 = data.loc[
    data["DATE"] < "2000-01-01",
    "GDP_log_diff"
].dropna()

after_2000 = data.loc[
    data["DATE"] >= "2000-01-01",
    "GDP_log_diff"
].dropna()

print("\n===== 17. 不同時期波動比較 =====")

print("2000 年以前：")
print("平均值：", before_2000.mean())
print("標準差：", before_2000.std())
print("變異數：", before_2000.var())

print("\n2000 年以後：")
print("平均值：", after_2000.mean())
print("標準差：", after_2000.std())
print("變異數：", after_2000.var())


# ===== STEP 18：20 季滾動標準差 =====
#為了觀察GDP 每 20 季的波動程度如何隨時間改變。
# 以 20 季（約五年）滾動標準差觀察波動隨時間的變化。高峰需回到原始資料與歷史背景進一步確認。
data["GDP_rolling_std"] = (
    data["GDP_log_diff"].rolling(window=20).std()
)

plt.figure(figsize=(12, 6))

plt.plot(
    data["DATE"],
    data["GDP_rolling_std"],
    label="20-Quarter Rolling Standard Deviation",
    color="purple"
)

plt.title("20-Quarter Rolling Standard Deviation of Log GDP")
plt.xlabel("Year")
plt.ylabel("Rolling Standard Deviation")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ===== STEP 19：找出滾動標準差最高的 10 個季度 =====
#我們目前已經觀察到 2000 年前後的波動程度不同，也看到 1965、2019 附近有較高峰值。

#接下來要確認這些高峰對應哪些季度，再決定是否值得進一步研究結構變化或波動模型。
rolling_std_top10 = (
    data[["DATE", "GDP_rolling_std"]]
    .dropna()
    .nlargest(10, "GDP_rolling_std")
)

print("\n===== 19. 滾動標準差最高的 10 個季度 =====")
print(rolling_std_top10.to_string(index=False))

# ===== STEP 20：ACF 自相關圖 =====


plt.figure(figsize=(12, 6))

plot_acf(
    data["GDP_log_diff"].dropna(),
    lags=20
)

plt.title("ACF of Log GDP First Difference")
plt.xlabel("Lag")
plt.ylabel("Autocorrelation")
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 21：PACF 偏自相關圖 =====


plt.figure(figsize=(12, 6))

plot_pacf(
    data["GDP_log_diff"].dropna(),
    lags=20,
    method="ywm"
)

plt.title("PACF of Log GDP First Difference")
plt.xlabel("Lag")
plt.ylabel("Partial Autocorrelation")
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 22：PACF 出現每隔四期的突出現象，是否也能在季度平均成長率中找到支持 =====

data["Quarter"] = data["DATE"].dt.quarter

quarter_mean = data.groupby("Quarter")["GDP_log_diff"].mean()

print("\n===== 22. 不同季度平均成長變化 =====")
print(quarter_mean)

# ===== STEP 23：不同季度的平均成長變化圖 =====

plt.figure(figsize=(10, 5))

plt.bar(
    quarter_mean.index,
    quarter_mean.values
)

plt.axhline(y=0, color="black", linestyle="--")

plt.title("Average Log GDP Growth by Quarter")
plt.xlabel("Quarter")
plt.ylabel("Average Log Difference")
plt.xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
plt.grid(axis="y")
plt.tight_layout()
plt.show()
# ===== STEP 24：不同季度的分布統計 =====

quarter_stats = data.groupby("Quarter")["GDP_log_diff"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print("\n===== 24. 不同季度分布統計 =====")
print(quarter_stats)
# ===== STEP 25：觀察不同季度的年度變化 =====

plt.figure(figsize=(14, 6))

for quarter in [1, 2, 3, 4]:
    quarter_data = data[data["Quarter"] == quarter]

    plt.plot(
        quarter_data["DATE"].dt.year,
        quarter_data["GDP_log_diff"],
        label=f"Q{quarter}"
    )

plt.title("Quarterly GDP Log Difference by Year")
plt.xlabel("Year")
plt.ylabel("Log GDP Difference")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 26：季度平均差異檢定（ANOVA）=====


q1 = data.loc[data["Quarter"] == 1, "GDP_log_diff"].dropna()
q2 = data.loc[data["Quarter"] == 2, "GDP_log_diff"].dropna()
q3 = data.loc[data["Quarter"] == 3, "GDP_log_diff"].dropna()
q4 = data.loc[data["Quarter"] == 4, "GDP_log_diff"].dropna()

f_stat, p_value = f_oneway(q1, q2, q3, q4)

print("\n===== 26. 季度平均差異檢定 =====")
print("F-statistic：", f_stat)
print("p-value：", p_value)
# 若 p-value < 0.05，代表至少一組季度平均數有差異；ANOVA 本身無法指出是哪幾組。時間序列相依性可能違反傳統 ANOVA 的獨立性假設，因此結果作探索性參考。

# ===== STEP 27：Tukey HSD 季度事後比較 =====
# Tukey 用於探索哪些季度配對的平均數有差異；同樣需留意時間序列觀測值相依性的限制。


tukey_result = pairwise_tukeyhsd(
    endog=data["GDP_log_diff"].dropna(),
    groups=data.loc[data["GDP_log_diff"].notna(), "Quarter"],
    alpha=0.05
)

print("\n===== 27. Tukey HSD 事後比較 =====")
print(tukey_result)

# ===== STEP 28：四期季節差分 =====
# 對一階差分序列再做 lag=4 差分，等價於對 Log GDP 同時做一般一階與四期季節差分。

data["GDP_log_diff_seasonal"] = (
    data["GDP_log_diff"].diff(4)
)

print("\n===== 28. 季節差分統計 =====")
print(data["GDP_log_diff_seasonal"].describe())
print(
    "缺失值數量：",
    data["GDP_log_diff_seasonal"].isna().sum()
)
# ===== STEP 29：季節差分後 ADF 檢定 =====

adf_seasonal_result = adfuller(
    data["GDP_log_diff_seasonal"].dropna()
)

print("\n===== 29. 季節差分後 ADF 檢定 =====")
print("ADF Statistic：", adf_seasonal_result[0])
print("p-value：", adf_seasonal_result[1])
print("Critical Values：", adf_seasonal_result[4])

# ===== STEP 30：比較不同差分方式的 ADF =====
# ADF 結果需與圖形、ACF/PACF 及資料背景一起判讀；不能只為了取得較小 p-value 而增加差分。

# A：一階差分
series_a = data["GDP_log_diff"].dropna()

# B：只做四期季節差分
series_b = data["GDP_log"].diff(4).dropna()

# C：一階差分 + 四期季節差分
series_c = data["GDP_log_diff_seasonal"].dropna()

for name, series in [
    ("A. 一階差分", series_a),
    ("B. 四期季節差分", series_b),
    ("C. 一階差分 + 四期季節差分", series_c)
]:
    result = adfuller(series)

    print(f"\n===== {name} =====")
    print("ADF Statistic：", result[0])
    print("p-value：", result[1])

# ===== STEP 31：季節差分後 ACF =====

plt.figure(figsize=(12, 6))

plot_acf(
    data["GDP_log_diff_seasonal"].dropna(),
    lags=20
)

plt.title("ACF after First and Seasonal Differencing")
plt.xlabel("Lag")
plt.ylabel("Autocorrelation")
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 32：季節差分後 PACF =====


plt.figure(figsize=(12, 6))

plot_pacf(
    data["GDP_log_diff_seasonal"].dropna(),
    lags=20,
    method="ywm"
)

plt.title("PACF after First and Seasonal Differencing")
plt.xlabel("Lag")
plt.ylabel("Partial Autocorrelation")
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 33：觀察差分後的序列 =====

plt.figure(figsize=(14, 6))

plt.plot(
    data["DATE"],
    data["GDP_log_diff_seasonal"],
    label="First + Seasonal Differencing"
)

plt.axhline(y=0, color="black", linestyle="--")

plt.title("GDP after First and Seasonal Differencing")
plt.xlabel("Year")
plt.ylabel("Differenced Log GDP")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ===== STEP 34：檢查 Lag 1 自相關 =====

acf_values = acf(
    data["GDP_log_diff_seasonal"].dropna(),
    nlags=5
)

print("Lag 1 自相關：", acf_values[1])
print("Lag 2 自相關：", acf_values[2])
print("Lag 3 自相關：", acf_values[3])
print("Lag 4 自相關：", acf_values[4])
# ===== STEP 35：比較不同差分方式的自相關 =====


series_list = {
    "A. 一階差分": data["GDP_log_diff"].dropna(),
    "B. 四期季節差分": data["GDP_log"].diff(4).dropna(),
    "C. 一階＋季節差分": data["GDP_log_diff_seasonal"].dropna()
}

for name, series in series_list.items():
    values = acf(series, nlags=4)

    print("\n", name)
    print("Lag 1：", round(values[1], 4))
    print("Lag 4：", round(values[4], 4))

# ===== STEP 36：比較差分後的波動程度 =====

for name, series in series_list.items():

    print("\n", name)
    print("平均值：", series.mean())
    print("標準差：", series.std())
    print("變異數：", series.var())

# ===== STEP 37：比較三種差分方式的 ACF =====


fig, axes = plt.subplots(3, 1, figsize=(12, 12))

plot_acf(series_list["A. 一階差分"], lags=20, ax=axes[0])
axes[0].set_title("ACF - First Difference")

plot_acf(series_list["B. 四期季節差分"], lags=20, ax=axes[1])
axes[1].set_title("ACF - Seasonal Difference")

plot_acf(series_list["C. 一階＋季節差分"], lags=20, ax=axes[2])
axes[2].set_title("ACF - First + Seasonal Difference")

plt.tight_layout()
plt.show()

# ===== STEP 38：比較三種差分方式的 PACF =====


fig, axes = plt.subplots(3, 1, figsize=(12, 12))

plot_pacf(series_list["A. 一階差分"], lags=20,
          ax=axes[0], method="ywm")
axes[0].set_title("PACF - First Difference")

plot_pacf(series_list["B. 四期季節差分"], lags=20,
          ax=axes[1], method="ywm")
axes[1].set_title("PACF - Seasonal Difference")

plot_pacf(series_list["C. 一階＋季節差分"], lags=20,
          ax=axes[2], method="ywm")
axes[2].set_title("PACF - First + Seasonal Difference")

plt.tight_layout()
plt.show()
# ===== STEP 40：確認資料數值 =====

print(data[["DATE", "USA_GDP"]].head(8))
print(data[["DATE", "USA_GDP"]].tail(8))
# ===== STEP 41：建立訓練集與測試集 =====

# 1. 將日期設定為季度時間索引
data = data.set_index("DATE").asfreq("QS")

# 2. 選擇 Log GDP 作為建模序列
y = data["GDP_log"]

# 3. 保留最後 20 季作為測試集
train = y.iloc[:-20]
test = y.iloc[-20:]

# 4. 顯示資料切分結果
print("\n===== STEP 41：訓練集與測試集 =====")

print("訓練集筆數：", len(train))
print("訓練集期間：", train.index.min(), "至", train.index.max())

print("測試集筆數：", len(test))
print("測試集期間：", test.index.min(), "至", test.index.max())
# ===== STEP 42：建立第一個 SARIMA 模型 =====


model_1 = SARIMAX(
    train,
    order=(0, 0, 1),
    seasonal_order=(0, 1, 1, 4)
)

result_1 = model_1.fit()

print("\n===== STEP 42：SARIMA 模型結果 =====")
print(result_1.summary())
# ===== STEP 43：模型殘差分析 =====

residuals = result_1.resid

plt.figure(figsize=(12, 5))
plt.plot(residuals)
plt.axhline(y=0, color="red", linestyle="--")
plt.title("SARIMA Model Residuals")
plt.xlabel("Date")
plt.ylabel("Residuals")
plt.grid(True)
plt.show()
# ===== STEP 43-1：檢查初期殘差 =====

print("前 12 筆殘差：")
print(residuals.head(12))

print("\n殘差基本統計：")
print(residuals.describe())
# ===== STEP 44–45：模型一殘差診斷 =====
# 使用模型提供的 likelihood burn-in，而不是固定排除四筆。
burn_in_1 = result_1.loglikelihood_burn
residuals_clean = result_1.resid.iloc[burn_in_1:]

print("模型一初期排除筆數：", burn_in_1)
print("模型一殘差統計：")
print(residuals_clean.describe())

# 模型一為 (0,0,1)(0,1,1,4)，q + Q = 2。
ljung_result = acorr_ljungbox(
    residuals_clean,
    lags=[4, 8, 12, 16],
    model_df=2,
    return_df=True
)

print("\n===== 模型一 Ljung-Box 檢定 =====")
print(ljung_result)

# ===== STEP 46：殘差 ACF 分析 =====


plot_acf(
    residuals_clean,
    lags=24,
    zero=False
)

plt.title("Residual ACF - SARIMA Model 1")
plt.grid(True)
plt.show()
# ===== STEP 47：建立第二個 SARIMA 模型 =====

model_2 = SARIMAX(
    train,
    order=(1, 0, 1),
    seasonal_order=(0, 1, 1, 4)
)

result_2 = model_2.fit()

print("\n===== STEP 47：第二個 SARIMA 模型結果 =====")
print(result_2.summary())
# ===== STEP 48：確認模型二收斂狀態 =====

print("模型一收斂狀態：")
print(result_1.mle_retvals)

print("\n模型二收斂狀態：")
print(result_2.mle_retvals)
# ===== STEP 49：增加模型二最大迭代次數 =====

result_2_retry = model_2.fit(
    method="lbfgs",
    maxiter=500,
    disp=False
)

print("\n===== STEP 49：重新估計模型二 =====")
print(result_2_retry.summary())

print("\n收斂狀態：")
print(result_2_retry.mle_retvals)
# ===== STEP 50：模型二殘差診斷 =====

burn_in_2 = result_2_retry.loglikelihood_burn
residuals_2 = result_2_retry.resid.iloc[burn_in_2:]


ljung_2 = acorr_ljungbox(
    residuals_2,
    lags=[4, 8, 12, 16],
    model_df=3,
    return_df=True
)

print("\n===== STEP 50：模型二 Ljung-Box 檢定 =====")
print(ljung_2)
# ===== STEP 51：建立第三個 SARIMA 模型 =====

model_3 = SARIMAX(
    train,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 4)
)

result_3 = model_3.fit(
    method="lbfgs",
    maxiter=500,
    disp=False
)

print("\n===== STEP 51：第三個 SARIMA 模型結果 =====")
print(result_3.summary())

print("\n收斂狀態：")
print(result_3.mle_retvals)
# 模型三完整殘差診斷於後續 likelihood burn-in 區塊統一執行。
# ===== STEP 54：模型三殘差分布 =====

residuals_3 = result_3.resid.iloc[result_3.loglikelihood_burn:]

print("\n===== 模型三殘差統計 =====")
print(residuals_3.describe())

plt.figure(figsize=(10, 5))
plt.hist(residuals_3, bins=30, edgecolor="black")
plt.title("Model 3 Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.show()
# ===== STEP 55：找出模型三極端殘差 =====

print("最小的 10 個殘差：")
print(residuals_3.nsmallest(10))

print("\n最大的 10 個殘差：")
print(residuals_3.nlargest(10))
# ===== STEP 56：檢查模型三初期殘差 =====

print("模型三前 12 期殘差：")
print(result_3.resid.head(12))

print("\n模型三前 12 期預測誤差：")
print(result_3.resid.head(12).describe())

# ===== STEP 57：檢查模型三初始化設定 =====

print("模型三初始化方式：")
print(result_3.model.ssm.initialization)

print("\n模型三 loglikelihood burn：")
print(result_3.loglikelihood_burn)

print("\n模型三前 10 期標準化預測誤差：")
print(result_3.filter_results.standardized_forecasts_error[0, :10])

# ===== STEP 58：取得初始化細節 =====

init = result_3.model.ssm.initialization

print("初始化類型：", init.initialization_type)
print("初始化狀態維度：", init.k_states)

print("\nLoglikelihood burn：")
print(result_3.loglikelihood_burn)

print("\n標準化預測誤差前 20 期：")
print(
    result_3.filter_results
    .standardized_forecasts_error[0, :20]
)
# ===== 修正：模型三初期殘差診斷 =====

# 依模型本身的 likelihood burn-in 設定排除初期殘差，避免手動固定排除筆數。
burn_in = result_3.loglikelihood_burn

residuals_3 = result_3.resid.iloc[burn_in:]

print("初期排除筆數：", burn_in)
print("殘差診斷筆數：", len(residuals_3))
print("\n殘差統計：")
print(residuals_3.describe())

# Ljung-Box 檢定

ljung_3 = acorr_ljungbox(
    residuals_3,
    lags=[4, 8, 12, 16],
    model_df=2,
    return_df=True
)

print("\n===== 模型三 Ljung-Box 檢定 =====")
print(ljung_3)

# 殘差 ACF

plot_acf(residuals_3, lags=24, zero=False)
plt.title("Model 3 Residual ACF")
plt.grid(True)
plt.show()
# ===== STEP 60：測試集預測 =====

# 使用模型三預測未參與訓練的 20 季
forecast_result = result_3.get_forecast(
    steps=len(test)
)

forecast_log = forecast_result.predicted_mean

# 取得 95% 預測區間
forecast_ci = forecast_result.conf_int()
# 95% 是模型區間設定的名目涵蓋水準，不代表預測準確率為 95%。

# 整理預測與實際值
forecast_comparison = pd.DataFrame({
    "Actual_Log_GDP": test,
    "Forecast_Log_GDP": forecast_log,
    "Lower_95%": forecast_ci.iloc[:, 0],
    "Upper_95%": forecast_ci.iloc[:, 1]
})

print("\n===== STEP 60：預測結果比較 =====")
print(forecast_comparison)

# ===== STEP 61：預測準確度評估 =====


mae = mean_absolute_error(test, forecast_log)
rmse = np.sqrt(mean_squared_error(test, forecast_log))

print("\n===== STEP 61：預測誤差 =====")
print("MAE（Log GDP）：", mae)
print("RMSE（Log GDP）：", rmse)
# MAE/RMSE 均以 Log GDP 尺度計算，不是原始百萬美元尺度，也不是準確率百分比。
# 本版本尚未計算 Seasonal Naive 基準模型，因此不據此宣稱 SARIMA 為最佳模型。
coverage_count = (
    (test >= forecast_ci.iloc[:, 0]) & (test <= forecast_ci.iloc[:, 1])
).sum()
print("95% 預測區間實際涵蓋筆數：", coverage_count, "/", len(test))
# 此涵蓋率僅描述本次測試樣本，不等於預測準確率。

# ===== STEP 62：實際值與預測值比較 =====

plt.figure(figsize=(14, 6))

plt.plot(
    train.index,
    train,
    label="Training Data",
    color="gray"
)

plt.plot(
    test.index,
    test,
    label="Actual GDP",
    color="blue"
)

plt.plot(
    forecast_log.index,
    forecast_log,
    label="SARIMA Forecast",
    color="red"
)

plt.fill_between(
    forecast_ci.index,
    forecast_ci.iloc[:, 0],
    forecast_ci.iloc[:, 1],
    alpha=0.2,
    label="95% Forecast Interval"
)

plt.title("USA GDP: Actual vs SARIMA Forecast")
plt.xlabel("Year")
plt.ylabel("Log GDP")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# ===== STEP 63：未來八季 GDP 預測 =====

final_model = SARIMAX(
    y,
    order=(0, 1, 1),
    seasonal_order=(0, 1, 1, 4)
)

final_result = final_model.fit(
    method="lbfgs",
    maxiter=500,
    disp=False
)

future_result = final_result.get_forecast(steps=8)

future_log = future_result.predicted_mean
future_ci = future_result.conf_int()

# 轉換回原始 GDP 尺度
future_gdp = np.exp(future_log)

future_table = pd.DataFrame({
    "Forecast_GDP": future_gdp,
    "Lower_95%": np.exp(future_ci.iloc[:, 0]),
    "Upper_95%": np.exp(future_ci.iloc[:, 1])
})

print("\n===== STEP 63：未來八季 GDP 預測 =====")
print(future_table)

plt.figure(figsize=(14, 6))

plt.plot(y.index, y, label="Historical GDP")

plt.plot(
    future_log.index,
    future_log,
    label="Future Forecast",
    color="red"
)

plt.fill_between(
    future_ci.index,
    future_ci.iloc[:, 0],
    future_ci.iloc[:, 1],
    alpha=0.2,
    label="95% Forecast Interval"
)

plt.title("USA GDP Future Forecast")
plt.xlabel("Year")
plt.ylabel("Log GDP")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 1. 最終模型收斂狀態
print("===== 最終模型收斂檢查 =====")
print("是否收斂：", final_result.mle_retvals.get("converged"))
print("迭代次數：", final_result.mle_retvals.get("iterations"))

# 2. 測試集預測誤差
print("\n===== 測試集預測誤差 =====")

mae = mean_absolute_error(test, forecast_log)
rmse = np.sqrt(mean_squared_error(test, forecast_log))

print("MAE：", mae)
print("RMSE：", rmse)

# ===== STEP 59：三個 SARIMA 模型 AIC / BIC 比較 =====

# 使用模型二重新估計後的結果，因為第一次估計沒有收斂。
model_results = {
    "模型一 SARIMA(0,0,1)(0,1,1,4)": {
        "result": result_1,
        "model_df": 2
    },
    "模型二 SARIMA(1,0,1)(0,1,1,4)": {
        "result": result_2_retry,
        "model_df": 3
    },
    "模型三 SARIMA(0,1,1)(0,1,1,4)": {
        "result": result_3,
        "model_df": 2
    }
}

model_comparison = []

for name, info in model_results.items():

    result = info["result"]

    model_comparison.append({
        "模型": name,
        "AIC": result.aic,
        "BIC": result.bic,
        "是否收斂": result.mle_retvals.get("converged"),
        "迭代次數": result.mle_retvals.get("iterations")
    })

model_comparison_df = pd.DataFrame(model_comparison)

print("\n===== 三個模型 AIC / BIC 比較 =====")
print(model_comparison_df.to_string(index=False))

# 分別找出 AIC 與 BIC 最低的模型
print("\nAIC 最低模型：")
print(model_comparison_df.loc[
    model_comparison_df["AIC"].idxmin(), "模型"
])

print("\nBIC 最低模型：")
print(model_comparison_df.loc[
    model_comparison_df["BIC"].idxmin(), "模型"
])

# ===== STEP 60：三個模型殘差診斷比較 =====

residuals_by_model = {}

for name, info in model_results.items():

    result = info["result"]

    # 使用模型自己的 likelihood burn-in 設定
    burn_in = result.loglikelihood_burn

    residuals_clean = result.resid.iloc[burn_in:]

    residuals_by_model[name] = residuals_clean

    print(f"\n===== {name} 殘差統計 =====")
    print("排除初期筆數：", burn_in)
    print("有效殘差筆數：", len(residuals_clean))
    print(residuals_clean.describe())


# ===== STEP 61：Ljung-Box 檢定比較 =====

ljung_comparison = []

for name, info in model_results.items():

    residuals_clean = residuals_by_model[name]

    ljung_result = acorr_ljungbox(
        residuals_clean,
        lags=[4, 8, 12, 16],
        model_df=info["model_df"],
        return_df=True
    )

    print(f"\n===== {name} Ljung-Box 檢定 =====")
    print(ljung_result)

    for lag, row in ljung_result.iterrows():

        ljung_comparison.append({
            "模型": name,
            "Lag": lag,
            "Q統計量": row["lb_stat"],
            "p-value": row["lb_pvalue"],
            "是否大於0.05": row["lb_pvalue"] > 0.05
        })


ljung_comparison_df = pd.DataFrame(ljung_comparison)

print("\n===== 所有模型 Ljung-Box 比較 =====")
print(ljung_comparison_df.to_string(index=False))


# ===== STEP 62：各模型殘差是否通過檢定 =====

ljung_summary = (
    ljung_comparison_df
    .groupby("模型")
    .agg(
        通過期數=("是否大於0.05", "sum"),
        檢定期數=("是否大於0.05", "count"),
        最小p值=("p-value", "min"),
        是否全部通過=("是否大於0.05", "all")
    )
    .reset_index()
)

print("\n===== Ljung-Box 最終比較 =====")
print(ljung_summary.to_string(index=False))

# ===== STEP 63：三個模型殘差 ACF / PACF =====

for name, residuals_clean in residuals_by_model.items():

    # 殘差 ACF
    plot_acf(
        residuals_clean,
        lags=24,
        zero=False
    )

    plt.title(f"{name} Residual ACF")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 殘差 PACF
    plot_pacf(
        residuals_clean,
        lags=24,
        zero=False,
        method="ywm"
    )

    plt.title(f"{name} Residual PACF")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ===== STEP 64：模型三殘差分布 =====

plt.figure(figsize=(10, 5))

plt.hist(
    residuals_by_model[
        "模型三 SARIMA(0,1,1)(0,1,1,4)"
    ],
    bins=30,
    edgecolor="black"
)

plt.title("Model 3 Residual Distribution")
plt.xlabel("Residuals")
plt.ylabel("Frequency")
plt.grid(True)
plt.tight_layout()
plt.show()


# ===== STEP 65：三個模型測試集預測誤差比較 =====

forecast_metrics = []

for name, info in model_results.items():

    result = info["result"]

    # 預測最後 20 季
    forecast_result = result.get_forecast(
        steps=len(test)
    )

    forecast_log = forecast_result.predicted_mean

    # 預測誤差
    mae_value = mean_absolute_error(
        test,
        forecast_log
    )

    rmse_value = np.sqrt(
        mean_squared_error(
            test,
            forecast_log
        )
    )

    forecast_metrics.append({
        "模型": name,
        "MAE": mae_value,
        "RMSE": rmse_value
    })


forecast_metrics_df = pd.DataFrame(forecast_metrics)

print("\n===== 三個模型測試集預測誤差比較 =====")
print(forecast_metrics_df.to_string(index=False))


# ===== STEP 66：整合模型選擇指標 =====

final_comparison = (
    model_comparison_df
    .merge(ljung_summary, on="模型")
    .merge(forecast_metrics_df, on="模型")
)

print("\n===== 最終模型綜合比較 =====")
print(final_comparison.to_string(index=False))


# ===== STEP 67：初步模型選擇結果 =====

if final_comparison["是否全部通過"].any():

    print("\n至少有一個模型的 Ljung-Box 檢定全部通過。")
    print("仍需綜合 AIC、BIC、預測誤差與收斂狀態判斷。")

else:

    print("\n目前沒有任何模型在所有指定 Lag 都通過 Ljung-Box。")
    print("代表目前候選模型的殘差仍有自相關。")
    print("需要依照殘差 ACF/PACF 再設計合理的新候選模型。")


# ===== STEP 68：建立新候選 SARIMA 模型 =====

candidate_orders = [
    ((0, 1, 1), (0, 1, 1, 4)),  # M0：原始基準模型
    ((1, 1, 1), (0, 1, 1, 4)),  # M1：增加 AR(1)
    ((0, 1, 2), (0, 1, 1, 4)),  # M2：增加 MA(2)
    ((1, 1, 1), (1, 1, 1, 4)),  # M3：增加季節 AR、MA
    ((0, 1, 1), (1, 1, 1, 4)),  # M4：增加季節 AR
    ((1, 1, 2), (0, 1, 1, 4))   # M5：增加非季節 AR、MA
]

candidate_results = {}

for i, (order, seasonal_order) in enumerate(candidate_orders):

    model_name = f"M{i}"

    print(f"\n===== {model_name} =====")
    print("Order:", order)
    print("Seasonal order:", seasonal_order)

    try:

        model = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order
        )

        result = model.fit(
            method="lbfgs",
            maxiter=500,
            disp=False
        )

        candidate_results[model_name] = {
            "result": result,
            "order": order,
            "seasonal_order": seasonal_order
        }

        print("AIC:", result.aic)
        print("BIC:", result.bic)
        print("收斂:", result.mle_retvals.get("converged"))
        print("迭代次數:", result.mle_retvals.get("iterations"))

    except Exception as e:

        print("模型估計失敗:", e)

# ===== STEP 69：候選模型 AIC / BIC 比較 =====

candidate_comparison = []

for name, info in candidate_results.items():

    result = info["result"]

    candidate_comparison.append({
        "模型": name,
        "Order": info["order"],
        "Seasonal_Order": info["seasonal_order"],
        "AIC": result.aic,
        "BIC": result.bic,
        "收斂": result.mle_retvals.get("converged")
    })

candidate_df = pd.DataFrame(candidate_comparison)

print("\n===== 候選模型比較 =====")
print(
    candidate_df.sort_values("AIC").to_string(index=False)
)


# ===== STEP 70：候選模型殘差 Ljung-Box 比較 =====

lb_lags = [4, 8, 12, 16]

raw_lb_results = []
adjusted_lb_results = []

for model_name, info in candidate_results.items():

    result = info["result"]

    p, d, q = info["order"]
    P, D, Q, s = info["seasonal_order"]

    model_df = p + q + P + Q

    # 取得殘差
    residuals = result.resid

    # 排除模型初始化期間的殘差
    burn = result.loglikelihood_burn
    residuals = residuals.iloc[burn:]

    # -------------------------
    # A. 原始 Ljung-Box
    # -------------------------

    lb_raw = acorr_ljungbox(
        residuals,
        lags=lb_lags,
        model_df=0,
        return_df=True
    )

    for lag in lb_lags:

        p_value = lb_raw.loc[lag, "lb_pvalue"]

        raw_lb_results.append({
            "模型": model_name,
            "Lag": lag,
            "Q統計量": lb_raw.loc[lag, "lb_stat"],
            "p-value": p_value,
            "是否通過": p_value > 0.05
        })

    # -------------------------
    # B. 自由度調整後 Ljung-Box
    # -------------------------

    valid_lags = [
        lag for lag in lb_lags
        if lag > model_df
    ]

    if valid_lags:

        lb_adjusted = acorr_ljungbox(
            residuals,
            lags=valid_lags,
            model_df=model_df,
            return_df=True
        )

        for lag in valid_lags:

            p_value = lb_adjusted.loc[lag, "lb_pvalue"]

            adjusted_lb_results.append({
                "模型": model_name,
                "model_df": model_df,
                "Lag": lag,
                "Q統計量": lb_adjusted.loc[lag, "lb_stat"],
                "p-value": p_value,
                "是否通過": p_value > 0.05
            })


# -------------------------
# C. 輸出比較結果
# -------------------------

raw_lb_df = pd.DataFrame(raw_lb_results)
adjusted_lb_df = pd.DataFrame(adjusted_lb_results)

print("\n===== A. 原始 Ljung-Box（model_df=0） =====")
print(raw_lb_df.to_string(index=False))

print("\n===== B. 自由度調整後 Ljung-Box =====")
print(adjusted_lb_df.to_string(index=False))

# ===== STEP 71：M2 殘差 ACF、PACF 診斷 =====

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# 取得 M2 模型
m2_result = candidate_results["M2"]["result"]

# 排除初始化期間的殘差
burn = m2_result.loglikelihood_burn
m2_residuals = m2_result.resid.iloc[burn:]

print("\n===== STEP 71：M2 殘差基本資訊 =====")
print("殘差筆數：", len(m2_residuals))
print("殘差平均值：", m2_residuals.mean())
print("殘差標準差：", m2_residuals.std())

# ACF
fig, ax = plt.subplots(figsize=(12, 5))

plot_acf(
    m2_residuals,
    lags=24,
    zero=False,
    ax=ax
)

ax.set_title("M2 Residual ACF")
plt.tight_layout()
plt.show()

# PACF
fig, ax = plt.subplots(figsize=(12, 5))

plot_pacf(
    m2_residuals,
    lags=24,
    zero=False,
    method="ywm",
    ax=ax
)

ax.set_title("M2 Residual PACF")
plt.tight_layout()
plt.show()

# 列出前 16 期 ACF 數值
from statsmodels.tsa.stattools import acf

acf_values = acf(
    m2_residuals,
    nlags=16,
    fft=False
)

print("\n===== M2 殘差 ACF 數值 =====")

for lag in range(1, 17):
    print(f"Lag {lag}: {acf_values[lag]:.6f}")

# ===== STEP 72：M2 殘差 ACF、PACF 文字診斷 =====

from statsmodels.tsa.stattools import acf, pacf
import numpy as np

# 信賴區間粗略估計
n = len(m2_residuals)
confidence_limit = 1.96 / np.sqrt(n)

# ACF
acf_values, acf_confint = acf(
    m2_residuals,
    nlags=24,
    alpha=0.05,
    fft=False
)

# PACF
pacf_values, pacf_confint = pacf(
    m2_residuals,
    nlags=24,
    alpha=0.05,
    method="ywm"
)

print("\n===== M2 殘差 ACF / PACF =====")
print("殘差筆數：", n)
print("粗略信賴區間：±", round(confidence_limit, 4))

for lag in range(1, 25):

    acf_lower = acf_confint[lag, 0]
    acf_upper = acf_confint[lag, 1]

    pacf_lower = pacf_confint[lag, 0]
    pacf_upper = pacf_confint[lag, 1]

    acf_significant = (
        acf_lower > 0 or acf_upper < 0
    )

    pacf_significant = (
        pacf_lower > 0 or pacf_upper < 0
    )

    print(f"\nLag {lag}")
    print(
        f"ACF: {acf_values[lag]:.4f} "
        f"[{acf_lower:.4f}, {acf_upper:.4f}] "
        f"顯著：{acf_significant}"
    )

    print(
        f"PACF: {pacf_values[lag]:.4f} "
        f"[{pacf_lower:.4f}, {pacf_upper:.4f}] "
        f"顯著：{pacf_significant}"
    )

# ===== STEP 73：檢查 Lag 5 負相關來源 =====

# 將殘差中心化
residual_centered = m2_residuals - m2_residuals.mean()

# 建立 Lag 5 配對資料
lag = 5

lag5_data = pd.DataFrame({
    "目前日期": residual_centered.index[lag:],
    "目前殘差": residual_centered.iloc[lag:].values,
    "前5期日期": residual_centered.index[:-lag],
    "前5期殘差": residual_centered.iloc[:-lag].values
})

# 計算兩期殘差乘積
lag5_data["殘差乘積"] = (
    lag5_data["目前殘差"] *
    lag5_data["前5期殘差"]
)

# 依照乘積絕對值排序
lag5_data["乘積絕對值"] = (
    lag5_data["殘差乘積"].abs()
)

lag5_sorted = lag5_data.sort_values(
    "乘積絕對值",
    ascending=False
)

print("\n===== STEP 73：Lag 5 配對相關分析 =====")

print("\nLag 5 相關係數：",
      residual_centered.autocorr(lag=5))

print("\n貢獻最大的前 15 組配對：")

print(
    lag5_sorted.head(15).to_string(index=False)
)

# 檢查殘差本身最大的季度
print("\n===== 殘差絕對值最大的前 10 筆 =====")

largest_residuals = pd.DataFrame({
    "日期": m2_residuals.index,
    "殘差": m2_residuals.values
})

largest_residuals["絕對值"] = (
    largest_residuals["殘差"].abs()
)

print(
    largest_residuals
    .sort_values("絕對值", ascending=False)
    .head(10)
    .to_string(index=False)
)

# ===== STEP 74：不同時期的 Lag 5 自相關比較 =====

from statsmodels.tsa.stattools import acf

periods = {
    "1948-1960": ("1948-01-01", "1960-12-31"),
    "1961-1980": ("1961-01-01", "1980-12-31"),
    "1981-2020": ("1981-01-01", "2020-12-31")
}

print("\n===== STEP 74：分時期殘差自相關 =====")

for period_name, (start, end) in periods.items():

    period_residuals = m2_residuals.loc[start:end]

    print(f"\n===== {period_name} =====")
    print("資料筆數：", len(period_residuals))

    if len(period_residuals) <= 10:
        print("資料不足，無法可靠計算 Lag 5")
        continue

    values = acf(
        period_residuals,
        nlags=5,
        fft=False
    )

    print("Lag 1 ACF：", round(values[1], 4))
    print("Lag 2 ACF：", round(values[2], 4))
    print("Lag 3 ACF：", round(values[3], 4))
    print("Lag 4 ACF：", round(values[4], 4))
    print("Lag 5 ACF：", round(values[5], 4))

    print("Lag 5 粗略信賴區間：±",
          round(1.96 / (len(period_residuals) ** 0.5), 4))
# ===== STEP 75：分時期 Lag 5 自相關信賴區間 =====

from statsmodels.tsa.stattools import acf

periods = {
    "1948-1960": ("1948-01-01", "1960-12-31"),
    "1961-1980": ("1961-01-01", "1980-12-31"),
    "1981-2020": ("1981-01-01", "2020-12-31")
}

print("\n===== STEP 75：Lag 5 信賴區間檢查 =====")

for period_name, (start, end) in periods.items():

    period_residuals = m2_residuals.loc[start:end]

    values, confidence_intervals = acf(
        period_residuals,
        nlags=5,
        alpha=0.05,
        fft=False,
        bartlett_confint=False
    )

    lag5 = values[5]

    lower = confidence_intervals[5, 0]
    upper = confidence_intervals[5, 1]

    print(f"\n===== {period_name} =====")
    print("樣本數：", len(period_residuals))
    print("Lag 5 ACF：", round(lag5, 4))
    print("95% 信賴區間：",
          round(lower, 4), "至", round(upper, 4))

    if lower > 0 or upper < 0:
        print("判斷：信賴區間未包含 0")
    else:
        print("判斷：信賴區間包含 0")
# ===== STEP 76：移動視窗 Lag 5 自相關分析 =====

from statsmodels.tsa.stattools import acf
import pandas as pd
import numpy as np

window_size = 40
step_size = 4

rolling_results = []

for start in range(
    0,
    len(m2_residuals) - window_size + 1,
    step_size
):

    window_data = m2_residuals.iloc[
        start:start + window_size
    ]

    acf_values = acf(
        window_data,
        nlags=5,
        fft=False,
        bartlett_confint=False
    )

    lag5 = acf_values[5]

    confidence = 1.96 / np.sqrt(len(window_data))

    rolling_results.append({
        "開始日期": window_data.index[0],
        "結束日期": window_data.index[-1],
        "Lag 5 ACF": lag5,
        "信賴區間下限": lag5 - confidence,
        "信賴區間上限": lag5 + confidence
    })

rolling_df = pd.DataFrame(rolling_results)

print("\n===== STEP 76：移動視窗 Lag 5 自相關 =====")

print(
    rolling_df.round(4).to_string(index=False)
)

print("\n===== Lag 5 統計摘要 =====")
print(rolling_df["Lag 5 ACF"].describe())

# 繪製 Lag 5 變化
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 5))

plt.plot(
    rolling_df["開始日期"],
    rolling_df["Lag 5 ACF"],
    marker="o",
    label="Lag 5 ACF"
)

plt.axhline(0, linestyle="--")

plt.axhline(
    1.96 / np.sqrt(window_size),
    linestyle=":",
    label="Approx. 95% boundary"
)

plt.axhline(
    -1.96 / np.sqrt(window_size),
    linestyle=":"
)

plt.title("Rolling Window Lag 5 Residual Autocorrelation")
plt.xlabel("Start Date")
plt.ylabel("Lag 5 ACF")
plt.legend()
plt.grid(True)
plt.show()
# ===== STEP 77：殘差時間走勢與波動分析 =====

import matplotlib.pyplot as plt

# 1. 殘差時間走勢
plt.figure(figsize=(14, 5))

plt.plot(
    m2_residuals.index,
    m2_residuals,
    label="Residuals"
)

plt.axhline(0, linestyle="--")

plt.title("M2 Residuals Over Time")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.legend()
plt.grid(True)
plt.show()


# 2. 40 季移動平均
rolling_mean = m2_residuals.rolling(40).mean()

plt.figure(figsize=(14, 5))

plt.plot(
    rolling_mean.index,
    rolling_mean,
    label="Rolling Mean (40 quarters)"
)

plt.axhline(0, linestyle="--")

plt.title("Rolling Residual Mean")
plt.xlabel("Date")
plt.ylabel("Rolling Mean")
plt.legend()
plt.grid(True)
plt.show()


# 3. 40 季移動標準差
rolling_std = m2_residuals.rolling(40).std()

plt.figure(figsize=(14, 5))

plt.plot(
    rolling_std.index,
    rolling_std,
    label="Rolling Standard Deviation"
)

plt.title("Rolling Residual Volatility")
plt.xlabel("Date")
plt.ylabel("Rolling Standard Deviation")
plt.legend()
plt.grid(True)
plt.show()


# 4. 不同時期殘差統計
periods = {
    "1948-1960": ("1948-01-01", "1960-12-31"),
    "1961-1980": ("1961-01-01", "1980-12-31"),
    "1981-2020": ("1981-01-01", "2020-12-31")
}

print("\n===== STEP 77：分時期殘差統計 =====")

for name, (start, end) in periods.items():

    subset = m2_residuals.loc[start:end]

    print(f"\n{name}")
    print("樣本數：", len(subset))
    print("平均數：", subset.mean())
    print("標準差：", subset.std())
    print("最大值：", subset.max())
    print("最小值：", subset.min())
# ===== STEP 78：新增候選模型 =====

from statsmodels.tsa.statespace.sarimax import SARIMAX

new_candidate_orders = {

    "M2": ((0, 1, 2), (0, 1, 1, 4)),

    "M6": ((0, 1, 5), (0, 1, 1, 4)),

    "M7": ((5, 1, 0), (0, 1, 1, 4))

}

new_candidate_results = {}

print("\n===== STEP 78：新候選模型擬合 =====")

for name, (order, seasonal_order) in new_candidate_orders.items():

    print(f"\n正在估計 {name}")
    print("Order：", order)
    print("Seasonal Order：", seasonal_order)

    try:

        model = SARIMAX(
            train,
            order=order,
            seasonal_order=seasonal_order
        )

        result = model.fit(
            method="lbfgs",
            maxiter=1000,
            disp=False
        )

        converged = result.mle_retvals.get(
            "converged", False
        )

        new_candidate_results[name] = {
            "order": order,
            "seasonal_order": seasonal_order,
            "result": result,
            "converged": converged
        }

        print("AIC：", result.aic)
        print("BIC：", result.bic)
        print("是否收斂：", converged)
        print(
            "迭代次數：",
            result.mle_retvals.get("iterations", "未知")
        )

    except Exception as e:

        print("模型估計失敗：", e)
# 合併原本六組模型與新增模型
all_candidate_results = dict(candidate_results)
all_candidate_results.update(new_candidate_results)
# ===== STEP 79：候選模型資訊準則比較 =====

comparison_rows = []

for name, item in all_candidate_results.items():

    result = item["result"]

    # 優先讀取紀錄中的收斂狀態
    # 如果沒有，就從模型結果中取得
    converged = item.get(
        "converged",
        result.mle_retvals.get("converged", False)
    )

    comparison_rows.append({

        "模型": name,
        "Order": item["order"],
        "Seasonal Order": item["seasonal_order"],
        "AIC": result.aic,
        "BIC": result.bic,
        "收斂": converged

    })

comparison_df = pd.DataFrame(comparison_rows)

print("\n===== STEP 79：AIC 排序 =====")

print(
    comparison_df
    .sort_values("AIC")
    .to_string(index=False)
)

print("\n===== STEP 79：BIC 排序 =====")

print(
    comparison_df
    .sort_values("BIC")
    .to_string(index=False)
)
# ============================================================
# 共用函式：統一判斷模型是否收斂
# ============================================================

def check_convergence(item):

    result = item["result"]

    return bool(
        item.get(
            "converged",
            result.mle_retvals.get("converged", False)
        )
    )


# ============================================================
# STEP 80：候選模型 Ljung-Box 與 ACF 診斷
# ============================================================

diagnostic_rows = []

for name, item in all_candidate_results.items():

    result = item["result"]

    # 1. 檢查模型是否收斂
    if not check_convergence(item):

        print(f"{name} 未收斂，跳過正式診斷")
        continue

    # 2. 取得模型殘差
    burn = result.loglikelihood_burn

    residuals = result.resid.iloc[burn:].dropna()

    # 3. 取得模型參數
    p, d, q = item["order"]
    P, D, Q, s = item["seasonal_order"]

    # 4. 計算模型自由度
    model_df = p + q + P + Q

    # 5. 設定 Ljung-Box 檢查期數
    valid_lags = [
        lag for lag in [4, 8, 12, 16]
        if lag > model_df and lag < len(residuals)
    ]

    if len(valid_lags) == 0:

        print(f"{name} 沒有可用的 Ljung-Box 檢查期數")
        continue

    # 6. Ljung-Box 檢定
    lb = acorr_ljungbox(
        residuals,
        lags=valid_lags,
        model_df=model_df,
        return_df=True
    )

    # 7. ACF 殘差自相關
    acf_values = acf(
        residuals,
        nlags=16,
        fft=False
    )

    # 8. 整理結果
    for lag in valid_lags:

        diagnostic_rows.append({

            "模型": name,
            "Lag": lag,
            "Ljung-Box Q": lb.loc[lag, "lb_stat"],
            "p-value": lb.loc[lag, "lb_pvalue"],
            "Lag 5 ACF": acf_values[5]

        })


diagnostic_df = pd.DataFrame(diagnostic_rows)

print("\n===== STEP 80：殘差診斷結果 =====")

if not diagnostic_df.empty:

    print(
        diagnostic_df
        .round(6)
        .to_string(index=False)
    )

else:

    print("沒有可用的殘差診斷結果")


# ============================================================
# STEP 81：測試集預測誤差比較
# ============================================================

forecast_rows = []

forecast_results = {}

for name, item in all_candidate_results.items():

    # 1. 檢查模型收斂
    if not check_convergence(item):

        print(f"{name} 未收斂，跳過預測比較")
        continue

    result = item["result"]

    # 2. 預測測試集
    prediction = result.get_forecast(
        steps=len(test)
    )

    predicted_mean = prediction.predicted_mean

    conf_int = prediction.conf_int()

    # 3. 確認預測長度
    if len(predicted_mean) != len(test):

        print(f"{name} 預測長度與測試集不一致，跳過")
        continue

    # 4. 計算預測誤差
    actual_values = test.values
    predicted_values = predicted_mean.values

    mae = np.mean(
        np.abs(actual_values - predicted_values)
    )

    rmse = np.sqrt(
        np.mean(
            (actual_values - predicted_values) ** 2
        )
    )

    # 5. 計算 95% 預測區間覆蓋率
    lower = conf_int.iloc[:, 0].values
    upper = conf_int.iloc[:, 1].values

    coverage = np.mean(
        (actual_values >= lower) &
        (actual_values <= upper)
    )

    # 6. 保存預測結果
    forecast_results[name] = {

        "prediction": predicted_mean,
        "lower": lower,
        "upper": upper

    }

    forecast_rows.append({

        "模型": name,
        "MAE": mae,
        "RMSE": rmse,
        "95%區間覆蓋率": coverage

    })


forecast_comparison = pd.DataFrame(forecast_rows)

print("\n===== STEP 81：測試集預測表現 =====")

if not forecast_comparison.empty:

    print(
        forecast_comparison
        .sort_values("RMSE")
        .round(6)
        .to_string(index=False)
    )

else:

    print("沒有可用的預測比較結果")


# ============================================================
# STEP 82：季節性天真預測 Seasonal Naive
# ============================================================

seasonal_period = 4

# 使用訓練集最後四季的數值作為下一年度預測
seasonal_naive = np.tile(

    train.iloc[-seasonal_period:].values,

    int(
        np.ceil(
            len(test) / seasonal_period
        )
    )

)[:len(test)]


# 計算誤差
naive_mae = np.mean(
    np.abs(test.values - seasonal_naive)
)

naive_rmse = np.sqrt(
    np.mean(
        (test.values - seasonal_naive) ** 2
    )
)


print("\n===== STEP 82：Seasonal Naive =====")

print("MAE：", naive_mae)
print("RMSE：", naive_rmse)


# 與 SARIMA 模型比較
benchmark_rows = forecast_rows.copy()

benchmark_rows.append({

    "模型": "Seasonal Naive",
    "MAE": naive_mae,
    "RMSE": naive_rmse,
    "95%區間覆蓋率": np.nan

})

benchmark_df = pd.DataFrame(benchmark_rows)

print("\n===== SARIMA 與 Seasonal Naive 比較 =====")

print(
    benchmark_df
    .sort_values("RMSE")
    .round(6)
    .to_string(index=False)
)


# ============================================================
# STEP 83：最終候選模型綜合比較
# ============================================================

final_comparison = []

for name, item in all_candidate_results.items():

    result = item["result"]

    # 1. 排除未收斂模型
    if not check_convergence(item):

        continue

    # 2. 找出預測表現
    forecast_row = forecast_comparison[
        forecast_comparison["模型"] == name
    ]

    if forecast_row.empty:

        continue

    # 3. 找出殘差診斷
    diagnostic_subset = diagnostic_df[
        diagnostic_df["模型"] == name
    ]

    # 4. 計算 Ljung-Box 通過次數
    if not diagnostic_subset.empty:

        lb_pass_count = (
            diagnostic_subset["p-value"] > 0.05
        ).sum()

        lb_total = len(diagnostic_subset)

        lb_min_pvalue = diagnostic_subset[
            "p-value"
        ].min()

        lag5_acf = diagnostic_subset[
            "Lag 5 ACF"
        ].iloc[0]

    else:

        lb_pass_count = 0
        lb_total = 0
        lb_min_pvalue = np.nan
        lag5_acf = np.nan

    # 5. 整理模型比較資料
    final_comparison.append({

        "模型": name,
        "AIC": result.aic,
        "BIC": result.bic,
        "MAE": forecast_row["MAE"].iloc[0],
        "RMSE": forecast_row["RMSE"].iloc[0],
        "95%區間覆蓋率": forecast_row[
            "95%區間覆蓋率"
        ].iloc[0],
        "LB通過數": lb_pass_count,
        "LB檢查數": lb_total,
        "LB最小p值": lb_min_pvalue,
        "Lag5 ACF": lag5_acf

    })


final_comparison_df = pd.DataFrame(final_comparison)

print("\n===== STEP 83：最終模型比較 =====")

if not final_comparison_df.empty:

    print(
        final_comparison_df
        .sort_values("BIC")
        .round(6)
        .to_string(index=False)
    )

else:

    raise ValueError("沒有符合條件的候選模型，無法進行最終選擇")



# ============================================================
# STEP 84：M7 最終模型重新訓練
# ============================================================

# 正式選定 M7
final_model_name = "M7"

if final_model_name not in all_candidate_results:
    raise KeyError(
        f"找不到指定模型：{final_model_name}"
    )

final_item = all_candidate_results[final_model_name]

if not check_convergence(final_item):
    raise ValueError(
        f"{final_model_name} 未收斂，不能作為最終模型"
    )

final_order = final_item["order"]
final_seasonal_order = final_item["seasonal_order"]

print("\n===== STEP 84：最終模型設定 =====")

print("模型名稱：", final_model_name)
print("Order：", final_order)
print("Seasonal Order：", final_seasonal_order)

# 使用完整資料重新訓練
final_model = SARIMAX(
    y,
    order=final_order,
    seasonal_order=final_seasonal_order
)

final_result = final_model.fit(
    method="lbfgs",
    maxiter=1000,
    disp=False
)

print("\n===== M7 完整資料模型結果 =====")
print(final_result.summary())

# 收斂檢查
final_converged = final_result.mle_retvals.get(
    "converged",
    False
)

print("\n是否收斂：", final_converged)

if not final_converged:
    raise ValueError(
        "M7 重新訓練後未收斂，請勿使用預測結果"
    )


# ============================================================
# STEP 85：未來 8 季 GDP 預測
# ============================================================

future_steps = 8

future_prediction = final_result.get_forecast(
    steps=future_steps
)

future_mean = future_prediction.predicted_mean
future_conf_int = future_prediction.conf_int()

# 將 Log GDP 轉換回原始 GDP 尺度
# exp(log forecast) 為中位數尺度預測

future_gdp = np.exp(future_mean)

future_lower = np.exp(
    future_conf_int.iloc[:, 0]
)

future_upper = np.exp(
    future_conf_int.iloc[:, 1]
)

future_forecast_df = pd.DataFrame({

    "預測日期": future_mean.index,
    "GDP預測值": future_gdp.values,
    "95%下限": future_lower.values,
    "95%上限": future_upper.values

})

print("\n===== STEP 85：未來 8 季 GDP 預測 =====")

print(
    future_forecast_df
    .round(2)
    .to_string(index=False)
)

# 繪製預測圖
plt.figure(figsize=(14, 6))

plt.plot(
    data.index,
    np.exp(y),
    label="Historical GDP"
)

plt.plot(
    future_mean.index,
    future_gdp,
    marker="o",
    label="Forecast GDP"
)

plt.fill_between(
    future_mean.index,
    future_lower,
    future_upper,
    alpha=0.2,
    label="95% Prediction Interval"
)

plt.title(
    f"USA GDP Forecast - {final_model_name}"
)

plt.xlabel("Date")
plt.ylabel("GDP")

plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()



# ============================================================
# STEP 86：輸出最終預測結果
# ============================================================

# 確認使用 M7
if final_model_name != "M7":
    raise ValueError("目前最終模型不是 M7")

if not final_result.mle_retvals.get("converged", False):
    raise ValueError("最終模型尚未收斂")

# 輸出至專案資料夾
output_path = BASE_DIR / "GDP_Future_Forecast.csv"

future_forecast_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n===== STEP 86：完成 =====")
print("最終模型：", final_model_name)
print("模型階數：", final_order)
print("預測期數：", future_steps, "季")
print("預測資料筆數：", len(future_forecast_df))
print("輸出位置：", output_path)

print("\nCSV 預覽：")
print(future_forecast_df.round(2).to_string(index=False))
