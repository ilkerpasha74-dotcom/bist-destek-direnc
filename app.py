from __future__ import annotations

import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots


st.set_page_config(
    page_title="BIST Destek - Direnç Sistemi",
    page_icon="📈",
    layout="wide",
)


GEREKLI_SUTUNLAR = ["Open", "High", "Low", "Close", "Volume"]
DONEMLER = {
    "3 Ay": "3mo",
    "6 Ay": "6mo",
    "1 Yıl": "1y",
    "2 Yıl": "2y",
}


def kolonlari_duzelt(veri: pd.DataFrame) -> pd.DataFrame:
    """Yahoo Finance ve CSV çıktılarını ortak OHLCV biçimine getirir."""
    veri = veri.copy()

    if isinstance(veri.columns, pd.MultiIndex):
        veri.columns = veri.columns.get_level_values(0)

    veri.columns = [str(kolon).strip().title() for kolon in veri.columns]

    if "Date" in veri.columns:
        veri["Date"] = pd.to_datetime(veri["Date"], errors="coerce")
        veri = veri.dropna(subset=["Date"]).set_index("Date")

    eksik = [kolon for kolon in GEREKLI_SUTUNLAR if kolon not in veri.columns]
    if eksik:
        raise ValueError("Eksik sütunlar: " + ", ".join(eksik))

    for kolon in GEREKLI_SUTUNLAR:
        veri[kolon] = pd.to_numeric(veri[kolon], errors="coerce")

    veri.index = pd.to_datetime(veri.index, errors="coerce")
    veri = veri[~veri.index.isna()]
    veri = veri[GEREKLI_SUTUNLAR].dropna(subset=["Open", "High", "Low", "Close"])
    veri = veri[~veri.index.duplicated(keep="last")].sort_index()
    return veri


@st.cache_data(ttl=900, show_spinner=False)
def internetten_veri_getir(hisse: str, donem: str) -> pd.DataFrame:
    sembol = hisse.upper().strip()
    if not sembol:
        raise ValueError("Hisse kodu boş bırakılamaz.")
    if not sembol.endswith(".IS"):
        sembol += ".IS"

    veri = yf.download(
        sembol,
        period=donem,
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if veri.empty:
        raise ValueError("Hisse verisi bulunamadı. Kodu kontrol et.")
    return kolonlari_duzelt(veri)


def csv_verisi_oku(dosya_icerigi: bytes) -> pd.DataFrame:
    son_hata: Exception | None = None
    for kodlama in ("utf-8-sig", "utf-8", "cp1254"):
        try:
            veri = pd.read_csv(io.BytesIO(dosya_icerigi), encoding=kodlama)
            return kolonlari_duzelt(veri)
        except Exception as hata:  # Farklı CSV kodlamalarını sırayla dene.
            son_hata = hata
    raise ValueError(f"CSV okunamadı: {son_hata}")


def pivot_adaylari(
    veri: pd.DataFrame,
    hassasiyet: int,
    yon: str,
) -> list[dict]:
    """Yerel tepe/dipleri ve güncel dönem uçlarını aday seviye olarak bulur."""
    seri = veri["Low" if yon == "destek" else "High"].to_numpy(dtype=float)
    tarihler = veri.index
    adaylar: list[dict] = []

    for sira in range(hassasiyet, len(veri) - hassasiyet):
        pencere = seri[sira - hassasiyet : sira + hassasiyet + 1]
        deger = seri[sira]
        pivot_mu = deger <= np.nanmin(pencere) if yon == "destek" else deger >= np.nanmax(pencere)
        if pivot_mu:
            adaylar.append({"fiyat": float(deger), "tarih": tarihler[sira]})

    # Son haftalardaki yeni seviyeler henüz iki kez test edilmemiş olabilir.
    # Bu ek adaylar, güçlü trendlerde eski ve çok uzak seviyelerin gösterilmesini önler.
    for gun in (10, 20, 40, 60):
        if len(veri) < min(gun, 5):
            continue
        parca = veri.tail(gun)
        tarih = parca["Low"].idxmin() if yon == "destek" else parca["High"].idxmax()
        fiyat = parca.loc[tarih, "Low" if yon == "destek" else "High"]
        adaylar.append({"fiyat": float(fiyat), "tarih": tarih})

    return adaylar


def adaylari_grupla(
    adaylar: list[dict],
    bolge_yuzdesi: float,
) -> list[dict]:
    """Birbirine yakın dönüş noktalarını fiyat bölgeleri halinde birleştirir."""
    if not adaylar:
        return []

    adaylar = sorted(adaylar, key=lambda kayit: kayit["fiyat"])
    gruplar: list[list[dict]] = []

    for aday in adaylar:
        if not gruplar:
            gruplar.append([aday])
            continue

        merkez = float(np.median([kayit["fiyat"] for kayit in gruplar[-1]]))
        uzaklik = abs(aday["fiyat"] - merkez) / merkez * 100
        if uzaklik <= bolge_yuzdesi:
            gruplar[-1].append(aday)
        else:
            gruplar.append([aday])

    sonuclar: list[dict] = []
    for grup in gruplar:
        benzersiz = {}
        for kayit in grup:
            anahtar = pd.Timestamp(kayit["tarih"]).normalize()
            benzersiz[anahtar] = kayit

        kayitlar = list(benzersiz.values())
        fiyatlar = [kayit["fiyat"] for kayit in kayitlar]
        sonuclar.append(
            {
                "seviye": float(np.median(fiyatlar)),
                "temas": len(kayitlar),
                "son_temas": max(kayit["tarih"] for kayit in kayitlar),
            }
        )

    return sonuclar


def seviyeleri_sec(
    gruplar: list[dict],
    son_fiyat: float,
    yon: str,
    en_az_temas: int,
    adet: int,
) -> list[dict]:
    """Yakın ve onaylı seviyeleri seçer; güncel tek temaslı seviyeleri de kaçırmaz."""
    if yon == "destek":
        uygun = [grup for grup in gruplar if grup["seviye"] < son_fiyat]
    else:
        uygun = [grup for grup in gruplar if grup["seviye"] > son_fiyat]

    for grup in uygun:
        grup["uzaklik"] = abs(grup["seviye"] - son_fiyat) / son_fiyat * 100
        grup["durum"] = "Onaylı" if grup["temas"] >= en_az_temas else "Yeni"

    # Yakındaki yeni seviyeleri koru, uzaktaki zayıf seviyeleri ele.
    uygun = [
        grup
        for grup in uygun
        if grup["temas"] >= en_az_temas or grup["uzaklik"] <= 12
    ]
    uygun.sort(key=lambda grup: grup["uzaklik"])
    return uygun[:adet]


def destek_direnc_hesapla(
    veri: pd.DataFrame,
    hassasiyet: int,
    bolge_yuzdesi: float,
    en_az_temas: int,
    adet: int,
) -> tuple[list[dict], list[dict]]:
    son_fiyat = float(veri["Close"].iloc[-1])

    destek_adaylari = pivot_adaylari(veri, hassasiyet, "destek")
    direnc_adaylari = pivot_adaylari(veri, hassasiyet, "direnc")

    destekler = seviyeleri_sec(
        adaylari_grupla(destek_adaylari, bolge_yuzdesi),
        son_fiyat,
        "destek",
        en_az_temas,
        adet,
    )
    direncler = seviyeleri_sec(
        adaylari_grupla(direnc_adaylari, bolge_yuzdesi),
        son_fiyat,
        "direnc",
        en_az_temas,
        adet,
    )
    return destekler, direncler


def trend_cizgisi(
    veri: pd.DataFrame,
    hassasiyet: int,
    yon: str,
    inceleme_gunu: int,
) -> tuple[pd.DatetimeIndex, np.ndarray, int] | None:
    parca = veri.tail(inceleme_gunu)
    adaylar = pivot_adaylari(parca, hassasiyet, yon)
    if len(adaylar) < 2:
        return None

    # Aynı tarihin farklı gün aralıklarından tekrar eklenmesini engelle.
    benzersiz = {}
    for aday in adaylar:
        benzersiz[pd.Timestamp(aday["tarih"]).normalize()] = aday
    adaylar = sorted(benzersiz.values(), key=lambda aday: aday["tarih"])[-6:]
    if len(adaylar) < 2:
        return None

    tarih_siralari = np.array([parca.index.get_loc(aday["tarih"]) for aday in adaylar], dtype=float)
    fiyatlar = np.array([aday["fiyat"] for aday in adaylar], dtype=float)
    egim, sabit = np.polyfit(tarih_siralari, fiyatlar, 1)
    tum_siralar = np.arange(len(parca), dtype=float)
    return parca.index, egim * tum_siralar + sabit, len(adaylar)


def grafik_olustur(
    veri: pd.DataFrame,
    destekler: list[dict],
    direncler: list[dict],
    bolge_yuzdesi: float,
    hassasiyet: int,
    trend_goster: bool,
    trend_gunu: int,
) -> go.Figure:
    grafik = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.76, 0.24],
    )

    grafik.add_trace(
        go.Candlestick(
            x=veri.index,
            open=veri["Open"],
            high=veri["High"],
            low=veri["Low"],
            close=veri["Close"],
            name="Fiyat",
            increasing_line_color="#14b8a6",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    grafik.add_trace(
        go.Scatter(x=veri.index, y=veri["EMA20"], name="EMA 20", line=dict(color="#f59e0b", width=1.5)),
        row=1,
        col=1,
    )
    grafik.add_trace(
        go.Scatter(x=veri.index, y=veri["EMA50"], name="EMA 50", line=dict(color="#3b82f6", width=1.5)),
        row=1,
        col=1,
    )

    hacim_renkleri = np.where(veri["Close"] >= veri["Open"], "#14b8a6", "#ef4444")
    grafik.add_trace(
        go.Bar(x=veri.index, y=veri["Volume"], name="Hacim", marker_color=hacim_renkleri, opacity=0.45),
        row=2,
        col=1,
    )

    yarim_bolge = bolge_yuzdesi / 200
    for sira, kayit in enumerate(destekler, start=1):
        seviye = kayit["seviye"]
        grafik.add_hrect(
            y0=seviye * (1 - yarim_bolge),
            y1=seviye * (1 + yarim_bolge),
            fillcolor="#10b981",
            opacity=0.13,
            line_width=0,
            row=1,
            col=1,
        )
        grafik.add_hline(
            y=seviye,
            line_dash="dot",
            line_color="#059669",
            annotation_text=f"D{sira}: {seviye:.2f}",
            annotation_position="right",
            row=1,
            col=1,
        )

    for sira, kayit in enumerate(direncler, start=1):
        seviye = kayit["seviye"]
        grafik.add_hrect(
            y0=seviye * (1 - yarim_bolge),
            y1=seviye * (1 + yarim_bolge),
            fillcolor="#f43f5e",
            opacity=0.11,
            line_width=0,
            row=1,
            col=1,
        )
        grafik.add_hline(
            y=seviye,
            line_dash="dot",
            line_color="#e11d48",
            annotation_text=f"R{sira}: {seviye:.2f}",
            annotation_position="right",
            row=1,
            col=1,
        )

    if trend_goster:
        alt_trend = trend_cizgisi(veri, hassasiyet, "destek", trend_gunu)
        ust_trend = trend_cizgisi(veri, hassasiyet, "direnc", trend_gunu)

        if alt_trend:
            tarihler, degerler, temas = alt_trend
            grafik.add_trace(
                go.Scatter(
                    x=tarihler,
                    y=degerler,
                    name=f"Alt trend · {temas} temas",
                    line=dict(color="#06b6d4", width=2.2),
                ),
                row=1,
                col=1,
            )
        if ust_trend:
            tarihler, degerler, temas = ust_trend
            grafik.add_trace(
                go.Scatter(
                    x=tarihler,
                    y=degerler,
                    name=f"Üst trend · {temas} temas",
                    line=dict(color="#f97316", width=2.2),
                ),
                row=1,
                col=1,
            )

    grafik.update_layout(
        height=720,
        margin=dict(l=10, r=75, t=35, b=10),
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )
    grafik.update_yaxes(title_text="Fiyat (TL)", row=1, col=1)
    grafik.update_yaxes(title_text="Hacim", row=2, col=1)
    return grafik


def seviye_tablosu(
    destekler: list[dict],
    direncler: list[dict],
    son_fiyat: float,
) -> pd.DataFrame:
    satirlar = []
    for tur, seviyeler in (("Destek", destekler), ("Direnç", direncler)):
        for kayit in seviyeler:
            yonlu_uzaklik = (kayit["seviye"] / son_fiyat - 1) * 100
            satirlar.append(
                {
                    "Tür": tur,
                    "Seviye": round(kayit["seviye"], 2),
                    "Fiyata uzaklık": f"{yonlu_uzaklik:+.2f}%",
                    "Temas": kayit["temas"],
                    "Durum": kayit["durum"],
                    "Son temas": pd.Timestamp(kayit["son_temas"]).strftime("%d.%m.%Y"),
                }
            )
    return pd.DataFrame(satirlar)


st.title("Destek – Direnç Sistemi")
st.caption(
    "Dönüş noktalarını gruplayarak güncel destek ve direnç bölgelerini gösterir. "
    "Veriler gecikmeli olabilir; sonuçlar eğitim amaçlıdır."
)

with st.sidebar:
    st.header("Ayarlar")
    veri_kaynagi = st.radio("Veri kaynağı", ["İnternetten hisse", "CSV dosyası"])

    hisse = "CSV"
    donem = "6mo"
    yuklenen_dosya = None

    if veri_kaynagi == "İnternetten hisse":
        hisse = st.text_input("Hisse kodu", value="THYAO").upper().strip()
        donem_adi = st.selectbox("Grafik süresi", list(DONEMLER.keys()), index=1)
        donem = DONEMLER[donem_adi]
    else:
        yuklenen_dosya = st.file_uploader("OHLCV CSV dosyası", type=["csv"])
        st.caption("Sütunlar: Date, Open, High, Low, Close, Volume")

    st.divider()
    hassasiyet = st.slider("Dönüş hassasiyeti", 2, 10, 4)
    bolge_yuzdesi = st.slider("Bölge genişliği (%)", 0.50, 4.00, 1.50, 0.25)
    en_az_temas = st.slider("Onay için en az temas", 1, 5, 2)
    seviye_adedi = st.slider("Her yönde seviye sayısı", 1, 5, 3)
    st.divider()
    trend_goster = st.checkbox("Otomatik trend çizgilerini göster", value=True)
    trend_gunu = st.slider("Trend inceleme günü", 30, 180, 90, 10)


try:
    if veri_kaynagi == "İnternetten hisse":
        with st.spinner("Fiyat verileri alınıyor..."):
            df = internetten_veri_getir(hisse, donem)
        baslik = hisse if hisse.endswith(".IS") else f"{hisse}.IS"
    else:
        if yuklenen_dosya is None:
            st.info("Devam etmek için bir CSV dosyası yükle.")
            st.stop()
        df = csv_verisi_oku(yuklenen_dosya.getvalue())
        baslik = yuklenen_dosya.name

    if len(df) < 25:
        st.warning("Sağlıklı analiz için en az 25 işlem günü verisi gerekir.")
        st.stop()

    df["EMA20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["Close"].ewm(span=50, adjust=False).mean()

    destekler, direncler = destek_direnc_hesapla(
        df,
        hassasiyet,
        bolge_yuzdesi,
        en_az_temas,
        seviye_adedi,
    )

    son_fiyat = float(df["Close"].iloc[-1])
    onceki_fiyat = float(df["Close"].iloc[-2])
    gunluk_degisim = (son_fiyat / onceki_fiyat - 1) * 100

    st.subheader(baslik)
    sutun1, sutun2, sutun3, sutun4 = st.columns(4)
    sutun1.metric("Son kapanış", f"{son_fiyat:.2f} TL", f"{gunluk_degisim:+.2f}%")
    sutun2.metric(
        "En yakın destek",
        f"{destekler[0]['seviye']:.2f} TL" if destekler else "Bulunamadı",
    )
    sutun3.metric(
        "En yakın direnç",
        f"{direncler[0]['seviye']:.2f} TL" if direncler else "Yeni zirve bölgesi",
    )
    sutun4.metric("Son veri", df.index[-1].strftime("%d.%m.%Y"))

    grafik = grafik_olustur(
        df,
        destekler,
        direncler,
        bolge_yuzdesi,
        hassasiyet,
        trend_goster,
        trend_gunu,
    )
    st.plotly_chart(grafik, use_container_width=True)

    st.subheader("Bulunan fiyat bölgeleri")
    tablo = seviye_tablosu(destekler, direncler, son_fiyat)
    if tablo.empty:
        st.info("Seçilen ayarlarda yeterli dönüş bölgesi bulunamadı.")
    else:
        st.dataframe(tablo, use_container_width=True, hide_index=True)

    with st.expander("Seviyeler nasıl hesaplanıyor?"):
        st.write(
            "Sistem yerel tepe ve dipleri bulur, birbirine yakın fiyatları bölge halinde "
            "gruplar ve güncel fiyata en yakın seviyeleri sıralar. Tek temaslı yeni seviyeler "
            "yakındaysa gösterilir; iki veya daha çok temas alanlar onaylı olarak işaretlenir."
        )

except Exception as hata:
    st.error(f"Veriler işlenirken hata oluştu: {hata}")
    st.caption("Hisse kodunu, internet bağlantısını veya CSV sütunlarını kontrol et.")
