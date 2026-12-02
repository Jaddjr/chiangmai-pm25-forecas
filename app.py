"""
เว็บแอปพยากรณ์ PM2.5 เชียงใหม่ล่วงหน้า 1-3 วัน (Streamlit)
- ดึงข้อมูลย้อนหลังและพยากรณ์อากาศจาก Open-Meteo (ฟรี ไม่ต้องมี key)
- เทรนโมเดล Gradient Boosting ตอนเปิดแอป (แคช 6 ชั่วโมง)
- ค่า PM2.5 เป็นข้อมูลจากแบบจำลอง CAMS ไม่ใช่ค่าวัดจากสถานีจริง
"""
import time

import numpy as np
import pandas as pd
import requests
import streamlit as st
import altair as alt
from sklearn.ensemble import HistGradientBoostingRegressor

# ----------------------------------------------------------------- ตั้งค่า
LAT, LON = 18.79, 98.98
START = "2023-01-01"
HORIZONS = [1, 2, 3]
# ความคลาดเคลื่อนเฉลี่ย (MAE) จากการทดสอบ walk-forward ปี 2024-2026 ของโมเดลนี้
MAE_BT = {1: 3.83, 2: 4.95, 3: 5.32}
MAE_BASE = {1: 4.05, 2: 5.64, 3: 6.32}   # baseline: เดาว่าเท่าวันนี้

AQ_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTFC_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
FC_URL = "https://api.open-meteo.com/v1/forecast"
WX_VARS = "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,surface_pressure"
FC_VARS = WX_VARS + ",boundary_layer_height"

TH_MONTH = ["", "ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.",
            "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]
TH_DAY = ["จันทร์", "อังคาร", "พุธ", "พฤหัสบดี", "ศุกร์", "เสาร์", "อาทิตย์"]

st.set_page_config(page_title="PM2.5 Chiang Mai | พยากรณ์ PM2.5 เชียงใหม่", page_icon="🌫️", layout="centered")


def now_bkk():
    return pd.Timestamp.now(tz="Asia/Bangkok").normalize().tz_localize(None)


# ----------------------------------------------------------------- ดึงข้อมูล
HEADERS = {"User-Agent": "chiangmai-pm25-forecast/1.0 (student project)"}


def get_json(url, params, tries=5):
    """เรียก API พร้อมลองใหม่เมื่อพลาด (หน่วงเวลาเพิ่มเป็น 1, 2, 4, 8 วินาที)"""
    last = ""
    for i in range(tries):
        r = None
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=90)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as ex:   # timeout, ผลตอบกลับไม่ใช่ JSON ฯลฯ
            body = r.text[:200] if r is not None else ""
            last = f"{type(ex).__name__}: {ex} | {body}"
        time.sleep(2 ** i)
    raise RuntimeError(f"ดึงข้อมูลจาก {url} ไม่สำเร็จ ({last})")


def fetch(url, params, start, end, tries=5):
    frames = []
    s = pd.Timestamp(start)
    e_all = pd.Timestamp(end)
    while s <= e_all:
        e = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), e_all)
        p = dict(params, start_date=s.date().isoformat(), end_date=e.date().isoformat())
        j = get_json(url, p, tries=tries)
        if "hourly" not in j:
            raise RuntimeError(f"API ไม่ส่งข้อมูลกลับมา: {str(j)[:200]}")
        frames.append(pd.DataFrame(j["hourly"]))
        s = e + pd.Timedelta(days=1)
        time.sleep(0.5)
    out = pd.concat([f for f in frames if len(f)], ignore_index=True)
    out["time"] = pd.to_datetime(out["time"])
    out = out.set_index("time")
    return out.apply(pd.to_numeric, errors="coerce")   # คอลัมน์ที่เป็น null ล้วนจะไม่กลายเป็น object


def hourly_to_daily_wx(h):
    cols = [
        h["temperature_2m"].resample("D").mean().rename("temp"),
        h["relative_humidity_2m"].resample("D").mean().rename("rh"),
        h["precipitation"].resample("D").sum().rename("rain"),
        h["wind_speed_10m"].resample("D").mean().rename("wind"),
        h["surface_pressure"].resample("D").mean().rename("pressure"),
    ]
    if "boundary_layer_height" in h.columns:
        cols.append(h["boundary_layer_height"].resample("D").mean().rename("blh"))
    return pd.concat(cols, axis=1)


@st.cache_data(ttl=6 * 3600, show_spinner="กำลังดึงข้อมูลย้อนหลัง... / Loading history...")
def load_history(end_str):
    base = {"latitude": LAT, "longitude": LON, "timezone": "Asia/Bangkok"}
    aq = fetch(AQ_URL, dict(base, hourly="pm2_5"), START, end_str)
    try:
        hf = fetch(HISTFC_URL, dict(base, hourly=FC_VARS), START, end_str)
    except Exception:
        hf = fetch(HISTFC_URL, dict(base, hourly=WX_VARS), START, end_str)
    try:
        wx = fetch(ARCHIVE_URL, dict(base, hourly=WX_VARS), START, end_str, tries=2)
    except Exception:
        wx = hf   # archive ล่ม: ใช้ข้อมูลอากาศจาก historical forecast แทน
    daily = pd.concat([aq["pm2_5"].resample("D").mean().rename("pm25"),
                       hourly_to_daily_wx(wx)], axis=1)
    daily = daily.interpolate(limit=3).dropna(subset=["pm25"])
    return daily, hourly_to_daily_wx(hf)


@st.cache_data(ttl=1800, show_spinner="กำลังดึงข้อมูลล่าสุด... / Loading latest data...")
def load_live():
    base = {"latitude": LAT, "longitude": LON, "past_days": 30,
            "forecast_days": 5, "timezone": "Asia/Bangkok"}
    aq = get_json(AQ_URL, dict(base, hourly="pm2_5"))
    wx = get_json(FC_URL, dict(base, hourly=FC_VARS))
    to_df = lambda j: (pd.DataFrame(j["hourly"])
                       .assign(time=lambda x: pd.to_datetime(x["time"])).set_index("time")
                       .apply(pd.to_numeric, errors="coerce"))
    return to_df(aq), to_df(wx)


# ----------------------------------------------------------------- ฟีเจอร์และโมเดล
def make_features(d):
    f = pd.DataFrame(index=d.index)
    for k in [0, 1, 2, 3, 7]:
        f[f"pm25_lag{k}"] = d["pm25"].shift(k)
    f["pm25_ma3"] = d["pm25"].rolling(3).mean()
    f["pm25_ma7"] = d["pm25"].rolling(7).mean()
    f["pm25_std7"] = d["pm25"].rolling(7).std()
    f["pm25_diff1"] = d["pm25"].diff(1)
    for c in ["temp", "rh", "rain", "wind", "pressure"]:
        f[c] = d[c]
        f[f"{c}_ma3"] = d[c].rolling(3).mean()
    f["rain_7d"] = d["rain"].rolling(7).sum()
    doy = d.index.dayofyear
    f["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    f["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    return f


def make_fc_features(fcd, h):
    f = pd.DataFrame(index=fcd.index)
    for c in fcd.columns:
        f[f"fc_{c}_target"] = fcd[c].shift(-h)
    for c in [c for c in ["wind", "rain", "blh"] if c in fcd.columns]:
        f[f"fc_{c}_mean"] = sum(fcd[c].shift(-k) for k in range(1, h + 1)) / h
    return f


@st.cache_resource(ttl=6 * 3600, show_spinner="กำลังเทรนโมเดล... / Training model...")
def train_models(end_str):
    daily, fc_daily = load_history(end_str)
    X = make_features(daily)
    models = {}
    for h in HORIZONS:
        y = (daily["pm25"].shift(-h) - daily["pm25"]).rename("y")
        d = pd.concat([X, make_fc_features(fc_daily, h).reindex(daily.index), y], axis=1)
        d = d.dropna(subset=list(X.columns) + ["y"])
        cols = [c for c in d.columns if c != "y"]
        m = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.03, max_depth=4,
            l2_regularization=5.0, random_state=42,
        ).fit(d[cols], d["y"])
        models[h] = (m, cols)
    return models, list(fc_daily.columns)


def forecast(models, fc_cols):
    today = now_bkk()
    aq_l, wx_l = load_live()
    wx_daily = hourly_to_daily_wx(wx_l)
    cams_daily = aq_l["pm2_5"].resample("D").mean().rename("pm25")
    live = pd.concat([cams_daily, wx_daily[["temp", "rh", "rain", "wind", "pressure"]]], axis=1)
    live_past = live.loc[:today].interpolate(limit=3)
    X_live = make_features(live_past).dropna()
    row_day = X_live.index[-1]
    now_val = float(live_past.loc[row_day, "pm25"])
    fc_use = [c for c in fc_cols if c in wx_daily.columns]
    out = {}
    for h in HORIZONS:
        model, cols = models[h]
        x = pd.concat([X_live.loc[[row_day]],
                       make_fc_features(wx_daily[fc_use], h).loc[[row_day]]],
                      axis=1).reindex(columns=cols)
        out[h] = max(0.0, float(model.predict(x)[0] + now_val))
    return row_day, now_val, out, live_past["pm25"], cams_daily



EN_MONTH = ["", "Jan", "Feb", "Mar", "Apr", "May", "Jun",
            "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
EN_DAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

# ระดับ AQI PM2.5 เฉลี่ย 24 ชม. (ประเทศไทย ตั้งแต่ปี 2566)
LIMITS = [15, 25, 37.5, 75]
LEVELS = [
    {"color": "#3BB2E8", "fg": "#ffffff", "emoji": "😄",
     "th": ("ดีมาก", ["🏃 ออกกำลังกายกลางแจ้งได้", "🪟 เปิดหน้าต่างระบายอากาศได้",
                      "🌳 เหมาะกับกิจกรรมกลางแจ้งและการท่องเที่ยว"]),
     "en": ("Very good", ["🏃 Outdoor exercise is fine", "🪟 Fine to open windows",
                          "🌳 Great for outdoor activities and sightseeing"])},
    {"color": "#3FB950", "fg": "#ffffff", "emoji": "🙂",
     "th": ("ดี", ["🏃 ทำกิจกรรมกลางแจ้งได้ตามปกติ", "🪟 เปิดหน้าต่างได้",
                   "👀 ผู้ที่ไวต่อฝุ่นมากให้สังเกตอาการ"]),
     "en": ("Good", ["🏃 Normal outdoor activities are fine", "🪟 Fine to open windows",
                     "👀 Very sensitive people should watch for symptoms"])},
    {"color": "#F2C94C", "fg": "#222222", "emoji": "😐",
     "th": ("ปานกลาง", ["🏃 กลุ่มเสี่ยงลดกิจกรรมกลางแจ้งที่ใช้แรงนาน ๆ",
                        "😷 กลุ่มเสี่ยงควรเตรียมหน้ากากติดตัว",
                        "👀 สังเกตอาการ เช่น ไอ แสบตา หายใจไม่สะดวก"]),
     "en": ("Moderate", ["🏃 Sensitive groups: limit long, strenuous outdoor activity",
                         "😷 Sensitive groups: keep a mask handy",
                         "👀 Watch for coughing, eye irritation, breathing trouble"])},
    {"color": "#F2994A", "fg": "#ffffff", "emoji": "😷",
     "th": ("เริ่มมีผลต่อสุขภาพ", ["😷 สวมหน้ากากป้องกันฝุ่นเมื่ออยู่กลางแจ้ง",
                                  "🏃 ลดหรือเลี่ยงกิจกรรมกลางแจ้ง โดยเฉพาะกลุ่มเสี่ยง",
                                  "🏠 ปิดหน้าต่าง ใช้เครื่องฟอกอากาศถ้ามี"]),
     "en": ("Starting to affect health", ["😷 Wear a dust mask outdoors",
                                          "🏃 Reduce or avoid outdoor activity, especially sensitive groups",
                                          "🏠 Close windows; use an air purifier if you have one"])},
    {"color": "#EB5757", "fg": "#ffffff", "emoji": "🚨",
     "th": ("มีผลต่อสุขภาพ", ["🏠 อยู่ในอาคารให้มากที่สุด",
                             "😷 สวมหน้ากากป้องกันฝุ่นเมื่อจำเป็นต้องออกนอกบ้าน",
                             "🩺 พบแพทย์หากมีอาการผิดปกติ"]),
     "en": ("Affects health", ["🏠 Stay indoors as much as possible",
                               "😷 Wear a dust mask if you must go out",
                               "🩺 See a doctor if you have unusual symptoms"])},
]


def level_idx(v):
    for i, lim in enumerate(LIMITS):
        if v <= lim:
            return i
    return len(LIMITS)


T = {
    "th": {
        "title": "🌫️ พยากรณ์ PM2.5 เชียงใหม่",
        "subtitle": "ล่วงหน้า 1-3 วัน ด้วยโมเดล Machine Learning จากข้อมูลย้อนหลังและพยากรณ์อากาศ",
        "err": "ดึงข้อมูลหรือสร้างพยากรณ์ไม่สำเร็จ ลองรีเฟรชอีกครั้งในอีกสักครู่",
        "tab_ig": "📊 อินโฟกราฟิก", "tab_dt": "📈 รายละเอียด",
        "ig_place": "เชียงใหม่",
        "ig_scale": "ระดับคุณภาพอากาศ (µg/m³)",
        "ig_next": "พยากรณ์ 3 วันข้างหน้า",
        "ig_tips": "ควรทำอย่างไร (อ้างอิงค่าสูงสุดในช่วงนี้)",
        "ig_share": "💡 แคปหน้าจอส่วนนี้เพื่อแชร์ได้",
        "ig_foot": "ข้อมูล: Open-Meteo (CAMS) · โมเดล ML · ไม่ใช่ข้อมูลทางการ",
        "latest": "ล่าสุด {d}",
        "day_lbl": "{d} (+{h} วัน)",
        "err_note": "คลาดเคลื่อนปกติ ±{m}",
        "chart_h": "แนวโน้ม 30 วันล่าสุดและพยากรณ์",
        "chart_cap": ("เส้นเทาทึบ = ค่าย้อนหลัง · เส้นแดง = พยากรณ์ของโมเดลนี้ (แถบ = ช่วงคลาดเคลื่อนปกติ) · "
                      "เส้นเทาประ = พยากรณ์ของ CAMS (Open-Meteo) เทียบ · เส้นประแนวนอน = 25 และ 37.5 µg/m³"),
        "exp_model": "โมเดลแม่นแค่ไหน",
        "model_txt": ("ทดสอบแบบ walk-forward ปี 2024-2026 (เทรนด้วยข้อมูลก่อนปีที่ทดสอบเท่านั้น) "
                      "เทียบกับ baseline คือการเดาว่าเท่ากับวันนี้ (ค่า MAE ยิ่งต่ำยิ่งดี)"),
        "col_h": "ล่วงหน้า", "col_model": "MAE โมเดล (µg/m³)",
        "col_base": "MAE baseline (µg/m³)", "col_gain": "ดีขึ้น", "ahead": "+{h} วัน",
        "model_note": ("ในช่วงหน้าแล้ง (ม.ค.-เม.ย.) โมเดลช่วยได้ชัดเจนที่สุดที่ +3 วัน "
                       "ส่วน +1 วันยังไม่ชนะ baseline เพราะค่าเปลี่ยนช้าในช่วงสั้น ๆ"),
        "exp_lim": "ข้อจำกัดและแหล่งข้อมูล",
        "lim_txt": (
            "- ค่า PM2.5 มาจากแบบจำลอง **CAMS** ผ่าน Open-Meteo **ไม่ใช่เครื่องวัดจากสถานีจริง** "
            "จึงอาจต่างจากที่เห็นในแอปอย่าง Air4Thai หรือ AirVisual\n"
            "- โมเดลยังไม่มีข้อมูลจุดความร้อนไฟป่า ช่วงหน้าแล้ง (ม.ค.-เม.ย.) ความคลาดเคลื่อนจึงสูงกว่าช่วงอื่น\n"
            "- ใช้เพื่อการศึกษาและประกอบการวางแผนเท่านั้น ไม่ใช่ข้อมูลทางการ "
            "ค่าตรวจวัดอย่างเป็นทางการดูที่ [Air4Thai](http://air4thai.pcd.go.th)\n"
            "- ข้อมูลสภาพอากาศและ PM2.5 จาก [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0)"),
        "refresh": "รีเฟรชข้อมูล",
    },
    "en": {
        "title": "🌫️ Chiang Mai PM2.5 Forecast",
        "subtitle": "1-3 days ahead, using a machine-learning model on historical data and weather forecasts",
        "err": "Could not fetch data or build the forecast. Please try refreshing in a moment.",
        "tab_ig": "📊 Infographic", "tab_dt": "📈 Details",
        "ig_place": "Chiang Mai",
        "ig_scale": "Air quality scale (µg/m³)",
        "ig_next": "Next 3 days",
        "ig_tips": "What to do (based on the highest level in this period)",
        "ig_share": "💡 Screenshot this section to share",
        "ig_foot": "Data: Open-Meteo (CAMS) · ML model · not official data",
        "latest": "Latest · {d}",
        "day_lbl": "{d} (+{h}d)",
        "err_note": "typical error ±{m}",
        "chart_h": "Last 30 days and forecast",
        "chart_cap": ("Solid grey = past values · red = this model's forecast (band = typical error) · "
                      "dashed grey = CAMS forecast (Open-Meteo) for comparison · "
                      "dotted horizontal lines = 25 and 37.5 µg/m³"),
        "exp_model": "How accurate is it?",
        "model_txt": ("Walk-forward test on 2024-2026 (trained only on data before each test year), "
                      "compared with a baseline that guesses tomorrow equals today (lower MAE is better)."),
        "col_h": "Lead time", "col_model": "Model MAE (µg/m³)",
        "col_base": "Baseline MAE (µg/m³)", "col_gain": "Improvement", "ahead": "+{h} day(s)",
        "model_note": ("In the dry season (Jan-Apr) the model helps most at +3 days. "
                       "At +1 day it does not beat the baseline, since values change slowly over short spans."),
        "exp_lim": "Limitations and data sources",
        "lim_txt": (
            "- PM2.5 comes from the **CAMS** model via Open-Meteo, **not from physical monitoring stations**, "
            "so it may differ from apps such as Air4Thai or AirVisual.\n"
            "- The model has no wildfire hotspot data yet, so errors are larger in the burning season (Jan-Apr).\n"
            "- For education and planning only, not official data. "
            "For official measurements see [Air4Thai](http://air4thai.pcd.go.th).\n"
            "- Weather and PM2.5 data from [Open-Meteo.com](https://open-meteo.com) (CC BY 4.0)"),
        "refresh": "Refresh data",
    },
}

# ----------------------------------------------------------------- เลือกภาษา
lang_choice = st.radio("Language / ภาษา", ["ไทย", "English"], horizontal=True,
                       key="lang_choice", label_visibility="collapsed")
L = "th" if lang_choice == "ไทย" else "en"


def t(key, **kw):
    s = T[L][key]
    return s.format(**kw) if kw else s


def fmt_date(d):
    d = pd.Timestamp(d)
    if L == "th":
        return f"{TH_DAY[d.weekday()]} {d.day} {TH_MONTH[d.month]}"
    return f"{EN_DAY[d.weekday()]} {d.day} {EN_MONTH[d.month]}"


# ----------------------------------------------------------------- ส่วนประกอบแสดงผล
def card(title, val, mae=None):
    lv = LEVELS[level_idx(val)]
    err = (f"<div style='font-size:.8rem;opacity:.7'>{t('err_note', m=f'{mae:.0f}')}</div>"
           if mae else "")
    st.markdown(
        f'<div style="background:{lv["color"]}22;border-left:6px solid {lv["color"]};'
        f'padding:12px 14px;border-radius:8px;height:100%">'
        f'<div style="font-size:.9rem;opacity:.8">{title}</div>'
        f'<div style="font-size:2rem;font-weight:700;line-height:1.2">{val:.0f} '
        f'<span style="font-size:1rem;font-weight:400">µg/m³</span></div>'
        f'<div style="font-weight:600">{lv[L][0]}</div>{err}</div>',
        unsafe_allow_html=True,
    )


def infographic_html(row_day, now_val, preds):
    lv = LEVELS[level_idx(now_val)]
    hero = (
        f'<div style="background:linear-gradient(135deg,{lv["color"]},{lv["color"]}cc);'
        f'color:{lv["fg"]};border-radius:18px;padding:22px 18px;text-align:center">'
        f'<div style="font-size:.95rem;opacity:.9">{t("ig_place")} · {fmt_date(row_day)}</div>'
        f'<div style="font-size:3.2rem;line-height:1.15">{lv["emoji"]}</div>'
        f'<div style="font-size:3.6rem;font-weight:800;line-height:1.05">{now_val:.0f}</div>'
        f'<div style="font-size:.95rem;opacity:.9">µg/m³ PM2.5</div>'
        f'<div style="font-size:1.4rem;font-weight:700;margin-top:6px">{lv[L][0]}</div></div>'
    )

    segs = [(15, "#3BB2E8"), (10, "#3FB950"), (12.5, "#F2C94C"), (37.5, "#F2994A"), (25, "#EB5757")]
    bar = "".join(f'<div style="width:{w}%;background:{c}"></div>' for w, c in segs)
    pos = max(0, min(now_val, 100))
    ticks = "".join(
        f'<span style="position:absolute;left:{p}%;transform:translateX(-50%)">{lbl}</span>'
        for p, lbl in [(0, "0"), (15, "15"), (25, "25"), (37.5, "37.5"), (75, "75")]
    )
    scale = (
        f'<div style="margin:22px 6px 0"><div style="font-size:.8rem;opacity:.75;margin-bottom:4px">{t("ig_scale")}</div>'
        f'<div style="position:relative;height:14px">'
        f'<div style="display:flex;height:14px;border-radius:7px;overflow:hidden">{bar}</div>'
        f'<div style="position:absolute;left:{pos}%;top:-17px;transform:translateX(-50%);font-size:1rem">🔻</div></div>'
        f'<div style="position:relative;height:18px;font-size:.7rem;opacity:.7;margin-top:3px">{ticks}</div></div>'
    )

    cells = ""
    for h in HORIZONS:
        v = preds[h]
        l = LEVELS[level_idx(v)]
        cells += (
            f'<div style="flex:1;background:{l["color"]}26;border-top:5px solid {l["color"]};'
            f'border-radius:10px;padding:10px 4px;text-align:center">'
            f'<div style="font-size:.8rem;opacity:.8">{fmt_date(row_day + pd.Timedelta(days=h))}</div>'
            f'<div style="font-size:1.8rem">{l["emoji"]}</div>'
            f'<div style="font-size:1.5rem;font-weight:700">{v:.0f}</div>'
            f'<div style="font-size:.75rem">{l[L][0]}</div></div>'
        )
    strip = (
        f'<div style="margin-top:18px"><div style="font-size:.9rem;font-weight:600;margin-bottom:6px">'
        f'{t("ig_next")}</div><div style="display:flex;gap:8px">{cells}</div></div>'
    )

    worst = LEVELS[level_idx(max([now_val] + list(preds.values())))]
    tips = "".join(
        f'<div style="padding:8px 12px;margin:5px 0;border-radius:8px;'
        f'background:rgba(128,128,128,.14)">{x}</div>' for x in worst[L][1]
    )
    tips_html = (
        f'<div style="margin-top:18px"><div style="font-size:.9rem;font-weight:600;margin-bottom:4px">'
        f'{t("ig_tips")}</div>{tips}</div>'
    )
    foot = (f'<div style="margin-top:14px;text-align:center;font-size:.72rem;opacity:.6">'
            f'{t("ig_foot")}</div>')
    return (f'<div style="max-width:520px;margin:0 auto;padding:6px">'
            f'{hero}{scale}{strip}{tips_html}{foot}</div>')


# ----------------------------------------------------------------- หน้าเว็บ
st.title(t("title"))
st.caption(t("subtitle"))

try:
    end_str = (now_bkk() - pd.Timedelta(days=7)).date().isoformat()
    models, fc_cols = train_models(end_str)
    row_day, now_val, preds, past, cams = forecast(models, fc_cols)
except Exception as ex:
    st.error(t("err"))
    st.exception(ex)
    st.stop()

tab_ig, tab_dt = st.tabs([t("tab_ig"), t("tab_dt")])

with tab_ig:
    st.markdown(infographic_html(row_day, now_val, preds), unsafe_allow_html=True)
    st.caption(t("ig_share"))

with tab_dt:
    card(t("latest", d=fmt_date(row_day)), now_val)
    st.write("")
    cols = st.columns(3)
    for c, h in zip(cols, HORIZONS):
        with c:
            card(t("day_lbl", d=fmt_date(row_day + pd.Timedelta(days=h)), h=h), preds[h], MAE_BT[h])

    fc_df = pd.DataFrame({
        "date": [row_day] + [row_day + pd.Timedelta(days=h) for h in HORIZONS],
        "value": [now_val] + [preds[h] for h in HORIZONS],
        "lo": [now_val] + [max(0, preds[h] - MAE_BT[h]) for h in HORIZONS],
        "hi": [now_val] + [preds[h] + MAE_BT[h] for h in HORIZONS],
    })
    past_df = past.loc[row_day - pd.Timedelta(days=30):row_day].rename("pm25").reset_index()
    past_df.columns = ["date", "pm25"]
    cams_f = cams[cams.index > row_day].rename("pm25").reset_index()
    cams_f.columns = ["date", "pm25"]
    cams_f = pd.concat([past_df.tail(1), cams_f.head(4)], ignore_index=True)

    x = alt.X("date:T", title=None, axis=alt.Axis(format="%d %b"))
    y = alt.Y("pm25:Q", title="PM2.5 (µg/m³)", scale=alt.Scale(zero=True))
    rules = alt.Chart(pd.DataFrame({"v": [25, 37.5]})).mark_rule(
        strokeDash=[2, 4], color="#999").encode(y="v:Q")
    chart = (
        alt.Chart(past_df).mark_line(color="#555", strokeWidth=2).encode(x=x, y=y)
        + alt.Chart(cams_f).mark_line(color="#888", strokeDash=[5, 4]).encode(x=x, y=y)
        + alt.Chart(fc_df).mark_area(opacity=0.2, color="#d62728").encode(
            x="date:T", y=alt.Y("lo:Q"), y2="hi:Q")
        + alt.Chart(fc_df).mark_line(color="#d62728", point=True, strokeWidth=2).encode(
            x="date:T", y=alt.Y("value:Q"))
        + rules
    ).properties(height=300)
    st.subheader(t("chart_h"))
    st.altair_chart(chart, use_container_width=True)
    st.caption(t("chart_cap"))

    with st.expander(t("exp_model")):
        st.markdown(t("model_txt"))
        st.dataframe(pd.DataFrame({
            t("col_h"): [t("ahead", h=h) for h in HORIZONS],
            t("col_model"): [MAE_BT[h] for h in HORIZONS],
            t("col_base"): [MAE_BASE[h] for h in HORIZONS],
            t("col_gain"): [f"{(1 - MAE_BT[h] / MAE_BASE[h]) * 100:.0f}%" for h in HORIZONS],
        }), hide_index=True, use_container_width=True)
        st.markdown(t("model_note"))

    with st.expander(t("exp_lim")):
        st.markdown(t("lim_txt"))

if st.button(t("refresh")):
    st.cache_data.clear()
    st.cache_resource.clear()
    st.rerun()
