# %% [markdown]
# <div align="center">
#   <div style="display: flex; justify-content: center; align-items: center; gap: 40px;">
#     <img src="https://www.its.ac.id/wp-content/uploads/2020/06/Lambang-ITS.png" width="150"/>
#     <img src="https://avalon-ai.org/_app/immutable/assets/avalon-logo.lBCx27g7.svg" width="150"/>
#   </div>
#
#   <h3>IRIS x Avalon Kaggle Clash 3</h3>
#
#   <h2>
#     Full Run Submission Final:<br>
#     famXT, Blend fam7 dan TS-ICL v2 dengan Koreksi Level Theta
#   </h2>
#
#   <p><strong>Departemen Teknik Informatika, Institut Teknologi Sepuluh Nopember</strong></p>
# </div>
#
# ---
#
# ### **Author**
#
# - **Benedictus Ryu Gunawan**
#
# ---
#
# ### **Deskripsi Singkat**
#
# Kompetisi ini meminta prediksi kuantil **q10, q50, dan q90** harga listrik per jam untuk **9 seri** selama **336 jam** (14 hari) setelah akhir data train.
# Rentang q10 sampai q90 membentuk **interval 80%**, sehingga idealnya 80% harga aktual jatuh di dalamnya.
#
# Metriknya adalah **scaled pinball loss**. Untuk kuantil tau dan galat d = y - y_pred, loss = max(tau * d, (tau - 1) * d). Nilai ini dirata-rata atas
# 3 kuantil dan 336 jam, lalu dibagi skala seri `mean|p_t - p_(t-24)|` dari train, yaitu galat naif "harga kemarin di jam yang sama". Semua seri
# berbobot sama dan makin kecil makin baik. **Public LB memakai hari 1-7, sedangkan private LB memakai hari 8-14.**
#
# ---
#
# ### **Tujuan**
#
# Notebook ini menjalankan ulang **seluruh** pipeline dua submission final dari data mentah, tanpa memuat prediksi lama.
#
# | submission | Kaggle ref | public LB |
# |---|---|---|
# | **A: famXT** | 59640396 | 0,21805 |
# | **B: famXT x0,8** (interval dipersempit) | 59640398 | 0,21542 |
#
# Bagian EDA mempelajari data. Approach 1 lalu melatih ulang 13 model dasar (LightGBM per seri, regresi kuantil spline, LightGBM global,
# 5 varian Theta, dan 5 foundation model zero-shot), mengkalibrasi dan menggabungkannya, menulis submission, kemudian melakukan post-analysis dan xAI.
# Bagian 6 membuktikan hasilnya sama dengan file yang dikirim ke Kaggle (selisih relatif 6e-5), sehingga skor public-nya sama.
#
# ---
#
# Sumber: [FaizIqbal75, IRIS x Avalon Kaggle Clash 3](https://www.kaggle.com/competitions/iris-x-avalon-kaggle-clash-3/overview), Kaggle, 2026.
# [LightGBM](https://github.com/microsoft/LightGBM), [statsforecast AutoTheta](https://nixtlaverse.nixtla.io/statsforecast/) (Assimakopoulos dan Nikolopoulos, 2000),
# [Chronos-2](https://github.com/amazon-science/chronos-forecasting), [TimesFM-2.5](https://github.com/google-research/timesfm),
# [TabICL](https://github.com/soda-inria/tabicl), [TS-ICL v2](https://arxiv.org/abs/2612.13610).

# %% [markdown]
# # Import
#
# Notebook dijalankan Python 3.13 dengan `lightgbm==4.7.0`, `scikit-learn==1.9.1`, `statsforecast==2.1.1`,
# `torch==2.11.0`, `chronos-forecasting`, `tabicl`, `timesfm` 2.5 (dari GitHub), dan `tsicl==0.3.0`. Input hanya data mentah kompetisi:
# `train.csv` (wajib) dan `test.csv` (kalender serta ramalan beban, angin, dan surya untuk 336 jam horizon, **tanpa harga**). `sample_submission.csv` tidak diperlukan.
#
# ```bash
# python -m pip install lightgbm==4.7.0 scikit-learn==1.9.1 statsforecast==2.1.1 chronos-forecasting tabicl \
#     "timesfm[torch] @ git+https://github.com/google-research/timesfm" matplotlib nbconvert ipykernel
# ```
#
# Paket `tsicl` 0.3.0 (TS-ICL v2) harus dapat di-import. Jika dipasang di folder terpisah agar tidak bentrok dependensi, arahkan variabel lingkungan
# `TSICL_PKGS` ke folder tersebut. Bobot pretrained semua foundation model diunduh otomatis dari Hugging Face saat pertama kali dijalankan.

# %%
import os, sys, time, warnings
os.environ.setdefault("JAX_PLATFORMS", "cpu")                 # regresi XReg TimesFM (JAX) di CPU, presisi penuh seperti run asli
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
from IPython.display import display
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
import lightgbm as lgb
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import SplineTransformer
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False})
def savefig(name):
    plt.tight_layout(); plt.savefig(FIG_DIR / f"{name}.png", dpi=110); plt.show(); plt.close()

# %% [markdown]
# # Load Data
#
# ## [1] Berkas dan struktur dataset

# %%
HERE = Path(os.environ.get("FULLRUN_HOME", ".")).resolve()
DATA_DIR = Path(os.environ.get("DATA_DIR", HERE.parent / "data" / "raw"))
OUT_DIR = HERE / "outputs"; FIG_DIR = OUT_DIR / "figs"; FIG_DIR.mkdir(parents=True, exist_ok=True)
T0 = time.time()
train = pd.read_csv(DATA_DIR / "train.csv")
HAS_TEST = (DATA_DIR / "test.csv").exists()
test = pd.read_csv(DATA_DIR / "test.csv") if HAS_TEST else None
SERIES = sorted(train.series_id.unique()); NS = len(SERIES)
NTR = {s: int((train.series_id == s).sum()) for s in SERIES}
LF = [s for s in SERIES if train.loc[train.series_id == s, "load_forecast"].notna().all()]
print(f"train {train.shape} | test {'ada ' + str(test.shape) if HAS_TEST else 'TIDAK ADA (mode CV saja)'} | {NS} seri | jam train per seri: {sorted(set(NTR.values()))}")
print("seri dengan load_forecast:", LF)
display(train.head())

# %% [markdown]
# Data train berisi 16.128 baris (9 seri dengan 1.776 sampai 1.801 jam, sekitar 74 hari per seri) dan data test berisi 3.024 baris (9 x 336 jam).
# Kolom `load_actual`, `generation_actual_total`, dan `price` hanya ada di train, sehingga tidak dapat dipakai sebagai fitur horizon. Untuk 14 hari
# ke depan, yang tersedia hanya kalender dan **ramalan** beban, angin, dan surya. `load_forecast` pun hanya ada untuk 3 seri (01, 04, dan 07).

# %% [markdown]
# # EDA
#
# ## [1] Audit awal
#
# ### [1.1] Kelengkapan kolom dan ringkasan per seri
#
# Tabel merangkum harga, porsi harga negatif, kelengkapan `load_forecast`, dan **skala metrik** tiap seri. Karena loss dibagi skala ini,
# galat absolut yang sama bernilai sangat berbeda antar seri.

# %%
def series_scale(p):
    p = np.asarray(p, float); return np.abs(p[24:] - p[:-24]).mean()
summ = train.groupby("series_id").agg(
    n=("price", "size"), price_mean=("price", "mean"), price_std=("price", "std"), price_min=("price", "min"),
    price_max=("price", "max"), neg_share=("price", lambda x: (x < 0).mean()), load_fc_missing=("load_forecast", lambda x: x.isna().mean()),
    wind_mean=("wind_forecast", "mean"), solar_mean=("solar_forecast", "mean"))
summ["metric_scale"] = [series_scale(train[train.series_id == s].sort_values("t").price) for s in summ.index]
summ["std_over_scale"] = summ.price_std / summ.metric_scale
display(summ.round(3))

# %% [markdown]
# Skala metrik berkisar dari 9,3 (seri 06) sampai 101,1 (seri 04), sehingga galat 10 unit di seri 06 bernilai sekitar 11 kali lebih mahal daripada di seri 04.
# Empat seri (01, 02, 05, dan 08) memiliki harga negatif, paling banyak 6,9% jam di seri 08, sehingga ekor bawah dan q10 penting. Seri 04 memiliki
# lonjakan sampai 1.977, hampir 6,4 kali rata-ratanya. Nilai `std_over_scale` antara 1,2 dan 2,4 menunjukkan bahwa sebaran harga jauh lebih lebar
# daripada perubahan hari ke hari.

# %% [markdown]
# ## [2] Pola harga
#
# ### [2.1] Deret harga 4 minggu terakhir train
#
# Grafik memperlihatkan 672 jam terakhir tiap seri, yaitu konteks yang paling dekat dengan horizon tes.

# %%
fig, axes = plt.subplots(3, 3, figsize=(15, 8), sharex=True)
for ax, s in zip(axes.ravel(), SERIES):
    g = train[train.series_id == s].sort_values("t").tail(672)
    ax.plot(g.t, g.price, lw=0.8); ax.set_title(f"{s} (skala {summ.metric_scale[s]:.1f})", fontsize=9)
savefig("eda_last4weeks")

# %% [markdown]
# Semua seri menunjukkan siklus harian yang jelas, tetapi amplitudo dan levelnya berbeda jauh. Beberapa seri (02, 03, dan 09) turun tajam pada
# minggu terakhir. Model yang hanya mengandalkan rata-rata histori panjang karena itu berisiko bias level. Alasan ini muncul kembali pada koreksi
# Theta di Approach 1 bagian [4.6].

# %% [markdown]
# ### [2.2] Profil harian dan mingguan
#
# Kurva menampilkan median harga relatif (harga dibagi median seri) per jam dan per `day_of_week`. Kalender adalah satu-satunya fitur yang pasti
# diketahui untuk seluruh 14 hari horizon.

# %%
rel = train.assign(rel=train.price / train.groupby("series_id").price.transform("median"))
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for s in SERIES:
    r = rel[rel.series_id == s]
    axes[0].plot(r.groupby("hour_of_day").rel.median(), lw=1, label=s[-2:])
    axes[1].plot(r.groupby("day_of_week").rel.median(), lw=1, marker="o", ms=3)
axes[0].set(title="median harga relatif per jam", xlabel="jam"); axes[1].set(title="median harga relatif per day_of_week", xlabel="day_of_week")
axes[0].legend(ncol=5, fontsize=7); savefig("eda_profiles")
hp = rel.groupby(["series_id", "hour_of_day"]).rel.median().unstack()
display((hp.max(1) - hp.min(1)).round(2).rename("rentang profil jam").to_frame().T)

# %% [markdown]
# Rentang profil jam (selisih harga relatif tertinggi dan terendah) sangat bervariasi: 2,81 di seri 01, antara 1,5 dan 1,7 di seri 02, 04, dan 08,
# dan hanya 0,44 sampai 0,46 di seri 05 dan 06. Di seri 01, harga pada jam termahal hampir 3 kali median seri, sehingga jam menjadi fitur penting.
# Pola `day_of_week` tidak sejajar antar seri karena hari termurah jatuh pada indeks yang berbeda. Indeks hari tiap seri tampaknya digeser, sehingga
# Approach 1 menyelaraskannya di bagian [2.2].

# %% [markdown]
# ## [3] Hubungan harga dengan fundamental
#
# ### [3.1] Korelasi Spearman dan scatter terbarukan
#
# Ramalan angin, surya, dan beban diketahui untuk seluruh horizon karena tersedia di test.csv, sehingga menjadi penggerak utama model fundamental.
# `resid_load` adalah beban dikurangi angin dan surya, yaitu beban residual yang harus dipenuhi pembangkit konvensional.

# %%
cor = []
for s in SERIES:
    g = train[train.series_id == s]
    d = dict(series=s, wind=g.price.corr(g.wind_forecast, "spearman"), solar=g.price.corr(g.solar_forecast, "spearman"),
             renew=g.price.corr(g.wind_forecast + g.solar_forecast, "spearman"))
    d["resid_load"] = g.price.corr(g.load_forecast - g.wind_forecast - g.solar_forecast, "spearman") if s in LF else np.nan
    cor.append(d)
cor = pd.DataFrame(cor).set_index("series"); display(cor.round(2))
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, s in zip(axes, [SERIES[0], SERIES[4], SERIES[8]]):
    g = train[train.series_id == s]
    ax.scatter(g.wind_forecast + g.solar_forecast, g.price, s=2, alpha=0.3); ax.set(title=s, xlabel="wind+solar forecast", ylabel="price")
savefig("eda_renew_scatter")

# %% [markdown]
# Korelasi harga dengan terbarukan negatif di 8 dari 9 seri (median -0,63, sampai -0,86 di seri 02 dan 08). Hasil ini sesuai dengan *merit order*:
# listrik angin dan surya berbiaya marginal hampir nol sehingga menekan harga. Pada 3 seri yang memiliki data beban, korelasi harga dengan beban
# residual jauh lebih kuat (0,82 sampai 0,86). Seri 04 dan 07 justru berkorelasi positif dengan surya (0,37 dan 0,71) karena produksi surya ikut naik
# pada jam siang yang permintaannya tinggi. Hubungan ini tidak linear, sehingga dipakai model berbasis pohon dan spline.

# %% [markdown]
# ## [4] Pergeseran level antar periode
#
# ### [4.1] Rata-rata harga per jendela validasi
#
# Approach 1 memvalidasi pada 4 jendela 336 jam terakhir train (T-4 sampai T-1). Tabel membandingkan level harga tiap jendela dengan rata-rata seluruh histori.

# %%
H = 336
ORIG = {s: [NTR[s] - H * k for k in (4, 3, 2, 1)] + [NTR[s]] for s in SERIES}
FOLDS = ["T-4", "T-3", "T-2", "T-1", "TEST"]
lvl = pd.DataFrame({FOLDS[f]: [train[train.series_id == s].sort_values("t").price.values[ORIG[s][f]:ORIG[s][f] + H].mean() for s in SERIES]
                    for f in range(4)}, index=SERIES)
lvl["hist_mean"] = summ.price_mean
display(lvl.round(1))
print(f"rata-rata |perubahan level| antar fold berurutan: {np.abs(np.diff(lvl.iloc[:, :4].values, axis=1)).mean():.1f} | skala metrik median: {summ.metric_scale.median():.1f}")

# %% [markdown]
# Level harga berpindah rata-rata 29,7 unit antar jendela berurutan, sekitar 0,7 kali skala metrik median (43,7). Pergeseran terbesar terjadi di
# seri 03 (dari 290,9 ke 107,2) dan seri 02 (dari 172,6 ke 65,4), keduanya turun tajam menjelang akhir train. Akibatnya galat level dapat mendominasi
# pinball loss, terutama pada hari 8-14 ketika level makin tidak pasti.

# %% [markdown]
# ## [5] Kesimpulan dan batas interpretasi
#
# ### [5.1] Ringkasan terhitung

# %%
display(pd.DataFrame({
    "skala metrik min / maks": f"{summ.metric_scale.min():.1f} / {summ.metric_scale.max():.1f}",
    "seri dengan load_forecast": ", ".join(s[-2:] for s in LF),
    "porsi harga negatif maks": f"{summ.neg_share.max():.1%}",
    "median korelasi harga dan terbarukan": f"{cor.renew.median():.2f}",
    "median korelasi harga dan beban residual": f"{cor.resid_load.median():.2f}",
    "rata-rata |perubahan level| antar fold": f"{np.abs(np.diff(lvl.iloc[:, :4].values, axis=1)).mean():.1f}",
}, index=["nilai"]).T)

# %% [markdown]
# Catatan:
#
# - Skala metrik berbeda sampai 11 kali antar seri, sehingga seri dengan skala kecil (05, 06, dan 07) sangat sensitif terhadap galat absolut.
# - Terbarukan dan beban residual adalah penggerak harga yang kuat dan diketahui untuk seluruh horizon. Namun beban hanya tersedia di 3 seri,
#   sehingga 6 seri lainnya bergantung pada angin, surya, dan kalender.
# - Level harga bergeser jauh dari minggu ke minggu. Validasi harus meniru kondisi tes (rolling origin), bukan KFold acak.
# - Korelasi di atas dihitung pada seluruh train dan bersifat deskriptif. Hubungannya dapat berubah antar periode.

# %% [markdown]
# # Approach 1: famXT, Blend fam7 dan TS-ICL v2 dengan Koreksi Level Theta
#
# Sebanyak 13 model dasar dilatih ulang pada setiap *rolling origin*. Tujuh model membentuk **fam7**, yaitu rata-rata setelah kalibrasi interval.
# fam7 kemudian digabung setengah-setengah dengan **TS-ICL v2** menjadi **famX**. Terakhir, median famX ditarik 7,5% ke arah rata-rata 5 model
# **Theta** untuk mengoreksi level, dan hasilnya disebut famXT. Varian B mempersempit interval famXT menjadi 0,8 kali.

# %% [markdown]
# ## 1. Setup
#
# Bagian ini menyiapkan dependensi, konfigurasi eksperimen, dan target validasi yang dipakai di seluruh pipeline.
#
# ### [1.1] Install & Import
#
# Paket di bagian Import sudah cukup untuk model CPU. Foundation model pada bagian [4.4] dijalankan di notebook ini juga dan membutuhkan GPU CUDA
# serta paket `chronos-forecasting`, `tabicl`, `timesfm` 2.5, dan `tsicl` 0.3.0. Notebook tidak memanggil file atau skrip lain.

# %%
from statsforecast import StatsForecast
from statsforecast.models import AutoTheta
import sklearn, statsforecast
print("lightgbm", lgb.__version__, "| scikit-learn", sklearn.__version__, "| statsforecast", statsforecast.__version__, "| python", sys.version.split()[0])

# %% [markdown]
# ### [1.2] Konfigurasi
#
# > **Catatan reproduksibilitas:** Seed sudah ditetapkan (42) dan semua model CPU deterministik. TabICL di GPU tidak sepenuhnya deterministik,
# > sehingga hasilnya dapat berbeda sekitar 5e-4 relatif antar run. Chronos-2, TimesFM-2.5, dan TS-ICL v2 menghasilkan angka yang identik dengan run asli.

# %%
CFG = dict(data_dir=DATA_DIR, out_dir=OUT_DIR, ref_dir=HERE / "reference_submitted",
           seed=42, n_jobs=int(os.environ.get("N_JOBS", "8")),
           theta_ctx=1344,      # 8 minggu histori untuk Theta
           theta_w=0.075,       # bobot campuran median Theta (dipilih nested LOFO di E024)
           sharp_c=0.8)         # faktor penajaman interval varian B
Q = np.array([0.1, 0.5, 0.9])
NF = 5 if HAS_TEST else 4      # 4 fold validasi + TEST bila test.csv tersedia
full = (pd.concat([train.assign(split="train")] + ([test.assign(split="test")] if HAS_TEST else []), ignore_index=True)
        .sort_values(["series_id", "t"]).reset_index(drop=True))
print({k: str(v) for k, v in CFG.items()})

# %% [markdown]
# ### [1.3] Load Data
#
# Origin fold f untuk seri s adalah `NTR[s] - 336 * (4 - f)` untuk T-4 sampai T-1, dan origin TEST adalah `NTR[s]`. `Y` menyimpan harga aktual
# 336 jam setelah tiap origin validasi. `SC` menyimpan skala metrik yang dihitung **hanya** dari histori sebelum origin, sama seperti penyelenggara
# menghitung skala dari train.

# %%
Y = np.zeros((4, NS, H)); SC = np.zeros((4, NS))
for i, s in enumerate(SERIES):
    p = train[train.series_id == s].sort_values("t").price.values
    for f in range(4):
        o = ORIG[s][f]; Y[f, i] = p[o:o + H]; SC[f, i] = series_scale(p[:o])
print("Y", Y.shape, "| SC per fold (median antar seri):", np.round(np.median(SC, 1), 1), "| origin series_01:", ORIG[SERIES[0]])

# %% [markdown]
# Fold T-4 hanya memiliki sekitar 433 jam histori (18 hari), sehingga model yang membutuhkan konteks panjang dirugikan pada fold itu. Skala per fold
# sedikit berubah karena histori terus bertambah.

# %% [markdown]
# ## 2. Preprocessing
#
# Metrik dan skema validasi ditetapkan sebelum pemodelan, lalu indeks hari diselaraskan antar seri.
#
# ### [2.1] Metrik dan skema validasi rolling origin
#
# `Lgrid` menghitung scaled pinball per fold, seri, dan jam, sedangkan `score` merangkumnya menjadi CV keseluruhan, **d1_7** (setara public),
# **d8_14** (setara private), simpangan baku d8_14 antar fold, dan coverage interval 80%. Sebagai uji kewajaran, prediksi sempurna harus bernilai 0.

# %%
def Lgrid(P):
    """Scaled pinball per (fold, series, hour) untuk 4 fold validasi; P berbentuk (>=4, 9, 336, 3)."""
    d = Y[..., None] - P[:4]; return np.maximum(Q * d, (Q - 1) * d).mean(-1) / SC[..., None]
def score(P):
    l = Lgrid(P); cov = ((Y >= P[:4, ..., 0]) & (Y <= P[:4, ..., 2])).mean()
    return dict(cv=l.mean(), d1_7=l[..., :168].mean(), d8_14=l[..., 168:].mean(), d8_sd=l[..., 168:].mean((1, 2)).std(ddof=1), cov80=cov)
print("prediksi sempurna:", Lgrid(np.repeat(np.concatenate([Y, Y[:1]])[..., None], 3, -1)).mean())

# %% [markdown]
# Prediksi sempurna bernilai 0,0, sehingga implementasi metrik sudah benar. Semua keputusan berikutnya dinilai terutama pada **d8_14**, karena
# bagian inilah yang menentukan peringkat private.

# %% [markdown]
# ### [2.2] Penyelarasan hari dan fitur dasar
#
# EDA [2.2] menunjukkan indeks `day_of_week` tidak sejajar antar seri. Untuk setiap seri, `SHIFT` memutar indeks hari sehingga pasangan dua hari
# dengan rata-rata `load_actual` terendah menjadi hari 5 dan 6 (akhir pekan). Fitur dasar per seri dibangun dari kolom yang sudah diketahui sebelumnya.
#
# | grup | fitur | catatan |
# |---|---|---|
# | `CAL` | `hour`, `adow` (hari yang diselaraskan), `weekend`, `holiday` | |
# | `FUND` | `wind`, `solar`, `renew`, `load`, `resid = load - renew` | `load` dan `resid` hanya untuk 3 seri |
# | `ROLL` | rata-rata bergulir 24 jam, rata-rata harian `renew`, `wind_ramp`, `solar_share` | inersia harian |
# | `LAG` | `lag336`, median 168 jam dan rata-rata jam yang sama selama 7 hari yang berakhir di t-336 | lag minimal 336 jam, sah untuk seluruh horizon |

# %%
def _weekday_shift():
    out = {}
    for s, g in train.groupby("series_id"):
        v = g.groupby("day_of_week").load_actual.mean().reindex(range(7)).values
        pair = np.array([v[d] + v[(d + 1) % 7] for d in range(7)])
        out[s] = (5 - int(pair.argmin())) % 7
    return out
SHIFT = _weekday_shift()
GROUPS = {"CAL": ["hour", "adow", "weekend", "holiday"], "FUND": ["wind", "solar", "renew", "load", "resid"],
          "ROLL": ["wind_24", "renew_24", "resid_24", "renew_d", "wind_ramp", "solar_share"],
          "LAG": ["lag336", "lag336_med168", "lag336_hmean"]}
def build_base(s):
    g = full[full.series_id == s].sort_values("t").reset_index(drop=True); X = pd.DataFrame(index=g.index)
    X["hour"] = g.hour_of_day; X["adow"] = (g.day_of_week + SHIFT[s]) % 7; X["weekend"] = (X.adow >= 5).astype(int); X["holiday"] = g.is_holiday
    X["wind"] = g.wind_forecast; X["solar"] = g.solar_forecast; X["renew"] = X.wind + X.solar; X["load"] = g.load_forecast; X["resid"] = X.load - X.renew
    for c in ("wind", "renew", "resid"):
        X[c + "_24"] = X[c].rolling(24, center=True, min_periods=1).mean()
    X["renew_d"] = X.renew.groupby(g.t // 24).transform("mean"); X["wind_ramp"] = X.wind.diff(3).fillna(0)
    X["solar_share"] = X.solar / X.renew.clip(lower=1.0)
    p = g.price
    X["lag336"] = p.shift(336); X["lag336_med168"] = p.shift(336).rolling(168, min_periods=24).median()
    X["lag336_hmean"] = pd.concat([p.shift(336 + 24 * j) for j in range(7)], axis=1).mean(axis=1)
    return g, X
BASE = {s: build_base(s) for s in SERIES}
print("SHIFT:", SHIFT); display(BASE[SERIES[0]][1].iloc[400:404].round(2))

# %% [markdown]
# Pergeseran hari berbeda di setiap seri, mulai dari 0 di seri 02 sampai 6 di seri 05 dan 07. Tanpa penyelarasan, "hari 5" di satu seri bisa berupa
# hari kerja di seri lain, sehingga model global akan mencampur pola yang berlawanan. Contoh baris seri 01 memperlihatkan fitur lag 336 jam yang sudah terisi.

# %% [markdown]
# ## 3. Feature Extraction
#
# Setiap model dasar memakai matriks fitur yang berbeda. Semua standardisasi, spline, dan profil dipasang **hanya** pada baris sebelum origin,
# lalu diterapkan ke 336 jam horizon.
#
# ### [3.1] Fitur per seri untuk LightGBM dan regresi kuantil spline
#
# `get_X` memilih grup fitur dan membuang kolom yang kosong, misalnya `load` pada 6 seri. `qr_design` membangun desain regresi kuantil linear yang berisi
# dummy jam dan hari, fitur fundamental yang distandardisasi, **spline kubik** dengan 5 knot pada driver, dan interaksi blok 6 jam dengan driver.
# Driver adalah beban residual jika tersedia, atau terbarukan bertanda negatif jika tidak.

# %%
def get_X(s, o, groups):
    g, X = BASE[s]; cols = [c for gr in groups for c in GROUPS[gr]]
    return g, X[[c for c in cols if X[c].notna().any()]]
def qr_design(s, o):
    g, X = get_X(s, o, ["CAL", "FUND", "ROLL", "LAG"])
    D = [pd.get_dummies(X.hour, prefix="h", drop_first=True, dtype=float), pd.get_dummies(X.adow, prefix="d", drop_first=True, dtype=float), X[["holiday"]].astype(float)]
    drv = (X.resid if "resid" in X else -X.renew).values
    F = X[[c for c in ("wind", "solar", "renew", "resid", "renew_24", "resid_24") if c in X]]
    D.append((F - F.iloc[:o].mean()) / F.iloc[:o].std())
    sp = SplineTransformer(n_knots=5, degree=3).fit(drv[:o, None])
    S = pd.DataFrame(sp.transform(drv[:, None]), index=X.index).add_prefix("sp_")
    blk = pd.get_dummies(X.hour // 6, prefix="b", dtype=float); dz = (drv - drv[:o].mean()) / drv[:o].std()
    D += [S, blk.mul(dz, axis=0).add_suffix("_x_drv")]
    return g, pd.concat(D, axis=1).fillna(0.0), drv
_g, _D, _ = qr_design(SERIES[0], ORIG[SERIES[0]][3]); print("desain QR series_01 fold T-1:", _D.shape)

# %% [markdown]
# ### [3.2] Fitur global `combo_2`
#
# `combo_2` adalah satu LightGBM untuk semua seri. Fitur fundamental **di-z-score per seri** dengan statistik histori saja agar skalanya sebanding
# antar seri, rata-rata bergulir memakai jendela **12 jam**, dan profil relatif per jam serta per hari dari histori (`prof_h`, `prof_d`) ditambahkan
# bersama `sid` (kode seri). Konfigurasi ini adalah pemenang ablasi preprocessing E002.

# %%
GS = {s: full[full.series_id == s].sort_values("t").reset_index(drop=True) for s in SERIES}
COMBO2 = dict(target="norm", dow="adow", hour="clock", load="official", scale="z", roll="c12")
FUND_COLS = ["wind", "solar", "renew", "load", "resid"]; ROLL_COLS = ["wind_24", "renew_24", "resid_24", "renew_d", "wind_ramp", "solar_share"]
def _roll(x, spec):
    w = {"c24": 24, "t24": 24, "c12": 12, "c48": 48}[spec]; return pd.Series(x).rolling(w, center=spec != "t24", min_periods=1).mean().values
def build_features(s, o, cfg=COMBO2):
    g = GS[s]; hour = g.hour_of_day.values; dow = (g.day_of_week.values + SHIFT[s]) % 7
    X = pd.DataFrame(dict(hour=hour, adow=dow, weekend=(dow >= 5).astype(int), holiday=g.is_holiday.values))
    X["wind"] = g.wind_forecast.values; X["solar"] = g.solar_forecast.values; X["renew"] = X.wind + X.solar
    X["load"] = g.load_forecast.values.astype(float); X["resid"] = X.load - X.renew
    X["wind_24"] = _roll(X.wind.values, cfg["roll"]); X["renew_24"] = _roll(X.renew.values, cfg["roll"]); X["resid_24"] = _roll(X.resid.values, cfg["roll"])
    X["renew_d"] = X.renew.groupby(g.t.values // 24).transform("mean").values; X["wind_ramp"] = X.wind.diff(3).fillna(0)
    X["solar_share"] = X.solar / X.renew.clip(lower=1.0)
    num = [c for c in X.columns if c in FUND_COLS + ROLL_COLS and c != "solar_share"]
    mu, sd = X.iloc[:o][num].mean(), X.iloc[:o][num].std().replace(0, 1.0); X[num] = (X[num] - mu) / sd
    p = g.price.values[:o]; r = p / np.median(p)
    X["prof_h"] = pd.Series(r).groupby(X.hour.values[:o]).median().reindex(X.hour.values).values
    X["prof_d"] = pd.Series(r).groupby(X.adow.values[:o]).median().reindex(X.adow.values).values
    return X
print("fitur combo_2:", list(build_features(SERIES[0], ORIG[SERIES[0]][3]).columns))

# %% [markdown]
# ### [3.3] Konteks univariat untuk Theta
#
# Theta hanya memakai harga masa lalu. Setiap pasangan seri dan origin menjadi satu deret dengan konteks maksimum 1.344 jam (8 minggu) sebelum origin.
# Pada fold T-4 konteksnya lebih pendek.

# %%
def theta_long():
    dfs = []
    for s in SERIES:
        p = train[train.series_id == s].sort_values("t").price.values.astype(float)
        for f in range(NF):
            o = ORIG[s][f]; a = max(0, o - CFG["theta_ctx"])
            dfs.append(pd.DataFrame({"unique_id": f"{s}|{f}", "ds": np.arange(a, o), "y": p[a:o]}))
    return pd.concat(dfs, ignore_index=True)
TDF = theta_long(); print("deret Theta:", TDF.unique_id.nunique(), "| baris:", len(TDF))

# %% [markdown]
# ## 4. Modeling
#
# Semua model dasar dilatih ulang pada 4 origin validasi dan TEST. Setiap model menghasilkan larik berukuran (5 fold, 9 seri, 336 jam, 3 kuantil)
# yang disimpan di `outputs/`, kemudian dikalibrasi dan digabung.
#
# ### [4.1] LightGBM per seri dan regresi kuantil spline
#
# - `lgb_cal_fund`: LightGBM dengan objektif kuantil, satu model per seri, kuantil, dan origin (400 pohon, learning rate 0,03, 15 daun), memakai fitur CAL dan FUND dengan target harga mentah.
# - `qr_cal_fund_spline`: `QuantileRegressor` linear (solver HiGHS, alpha 1e-4) pada desain [3.1].
#
# Setiap tugas (seri dan origin) dijalankan paralel dengan satu thread per model agar hasilnya deterministik.

# %%
LGB_BASE = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
def lgb_task(s, o, return_models=False):
    g, X = get_X(s, o, ["CAL", "FUND"]); y = g.price.values[:o]
    with threadpool_limits(1):
        ms = [lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_jobs=1, random_state=CFG["seed"], **LGB_BASE).fit(X.iloc[:o], y) for q in Q]
    P = np.column_stack([m.predict(X.iloc[o:o + H]) for m in ms])
    return (P, ms, X.iloc[o:o + H]) if return_models else P
def qr_task(s, o, return_models=False):
    g, D, drv = qr_design(s, o); y = g.price.values[:o]
    with threadpool_limits(1):
        ms = [QuantileRegressor(quantile=float(q), alpha=1e-4, solver="highs").fit(D.iloc[:o].values, y) for q in Q]
    P = np.column_stack([m.predict(D.iloc[o:o + H].values) for m in ms])
    return (P, ms, D, drv) if return_models else P
def run_member(fn, name):
    t0 = time.time(); tasks = [(i, s, f) for i, s in enumerate(SERIES) for f in range(NF)]
    res = Parallel(n_jobs=CFG["n_jobs"])(delayed(fn)(s, ORIG[s][f]) for i, s, f in tasks)
    P = np.full((NF, NS, H, 3), np.nan)
    for (i, s, f), r in zip(tasks, res): P[f, i] = r
    P = np.sort(P, -1); np.save(CFG["out_dir"] / f"{name}.npy", P); print(f"[{name}] {time.time() - t0:.0f}s"); return P
RAW = {"lgb_cal_fund": run_member(lgb_task, "lgb_cal_fund"), "qr_cal_fund_spline": run_member(qr_task, "qr_cal_fund_spline")}

# %% [markdown]
# ### [4.2] LightGBM global `combo_2`
#
# Untuk setiap origin, satu LightGBM kuantil dilatih pada gabungan 9 seri dengan target ternormalisasi `(y - median_hist) / skala_hist`.
# Prediksi dikembalikan ke skala harga per seri, lalu kuantil diurutkan agar q10 <= q50 <= q90.

# %%
def fit_global(f):
    trX, trY, teX, ctx = [], [], [], []
    for i, s in enumerate(SERIES):
        o = ORIG[s][f]; X = build_features(s, o); X.insert(X.columns.get_loc("prof_h"), "sid", i)
        y = GS[s].price.values[:o]; med, sc = np.median(y), series_scale(y)
        trX.append(X.iloc[:o]); trY.append((y - med) / sc); teX.append(X.iloc[o:o + H]); ctx.append((med, sc))
    cols = list(dict.fromkeys(c for x in trX for c in x.columns))
    Xtr = pd.concat(trX, ignore_index=True).reindex(columns=cols); Xte = pd.concat(teX, ignore_index=True).reindex(columns=cols)
    Xtr["sid"] = Xtr.sid.astype("category"); Xte["sid"] = pd.Categorical(Xte.sid, categories=Xtr.sid.cat.categories)
    P = np.column_stack([lgb.LGBMRegressor(objective="quantile", alpha=float(q), n_jobs=CFG["n_jobs"], random_state=CFG["seed"], **LGB_BASE)
                         .fit(Xtr, np.concatenate(trY)).predict(Xte) for q in Q]).reshape(NS, H, 3)
    return np.sort(np.stack([P[i] * ctx[i][1] + ctx[i][0] for i in range(NS)]), -1)
t0 = time.time(); RAW["combo_2"] = np.stack([fit_global(f) for f in range(NF)]); np.save(CFG["out_dir"] / "combo_2.npy", RAW["combo_2"]); print(f"[combo_2] {time.time() - t0:.0f}s")

# %% [markdown]
# ### [4.3] Lima varian Theta (statsforecast `AutoTheta`)
#
# Metode Theta memecah deret menjadi tren linear dan level yang dihaluskan secara eksponensial, setelah komponen musiman dibuang secara aditif.
# Lima varian dipakai: musim 24 jam, musim 168 jam, serta model STM, OTM, dan DOTM dengan musim 24 jam. Hanya **median**-nya yang dipakai,
# sebagai koreksi level pada bagian [4.6].

# %%
THETA_MODELS = {
    "theta24": lambda: AutoTheta(season_length=24, decomposition_type="additive", alias="Theta"),
    "theta168": lambda: AutoTheta(season_length=168, decomposition_type="additive", alias="Theta"),
    "ses_theta24_stm": lambda: AutoTheta(season_length=24, decomposition_type="additive", model="STM", alias="Theta"),
    "theta24_otm": lambda: AutoTheta(season_length=24, decomposition_type="additive", model="OTM", alias="Theta"),
    "theta24_dotm": lambda: AutoTheta(season_length=24, decomposition_type="additive", model="DOTM", alias="Theta"),
}
THETA = {}
for n, mk in THETA_MODELS.items():
    t0 = time.time(); P = np.full((NF, NS, H, 3), np.nan)
    fc = StatsForecast(models=[mk()], freq=1, n_jobs=-1).forecast(df=TDF, h=H, level=[80])
    fc = fc.reset_index() if "unique_id" not in fc.columns else fc
    for uid, g in fc.groupby("unique_id"):
        s, f = uid.split("|"); g = g.sort_values("ds")
        P[int(f), SERIES.index(s)] = np.stack([g["Theta-lo-80"].values, g["Theta"].values, g["Theta-hi-80"].values], -1)
    THETA[n] = np.sort(P, -1); np.save(CFG["out_dir"] / f"{n}.npy", THETA[n]); print(f"[{n}] {time.time() - t0:.0f}s")

# %% [markdown]
# ### [4.4] Foundation model zero-shot (GPU)
#
# | member | model | kovariat |
# |---|---|---|
# | `ticl_combo` | TabICLv2 (tabular in-context learning) dengan target asinh, fitur waktu, dan beban tetangga | fitur tabular per seri |
# | `c2_peer` | Chronos-2 | angin, surya, dan beban "tetangga" (beban seri 01, 04, 07 sebagai proxy untuk 6 seri tanpa beban) |
# | `c2_lfonly` | Chronos-2 | beban hanya untuk 3 seri yang memang memiliki `load_forecast` |
# | `tfm25_lfonly` | TimesFM-2.5 dengan XReg (regresi kovariat, lalu TimesFM pada residu) | sama dengan `c2_lfonly` |
# | `tsicl_lfonly` | TS-ICL v2 (EDF R&D, arXiv 2612.13610) | sama dengan `c2_lfonly` |
#
# Model-model ini **pretrained dan tidak di-fine-tune**. Melatih ulang di sini berarti menjalankan ulang inference in-context pada setiap origin,
# dengan konteks berupa histori sebelum origin saja. Seluruh kodenya ada di notebook ini dan dijalankan langsung di kernel yang sama, tanpa file
# atau skrip lain. Yang dibutuhkan hanya paket Python dan bobot pretrained yang diunduh otomatis dari Hugging Face.
# **Kepatuhan:** bobot pretrained tidak dilatih pada data harga listrik. Risiko TS-ICL v2 sudah diterima pemilik tim (COMPETITION.md bagian 7).
#
# Fitur kovariat dibangun per origin:
#
# - `load_proxy`: GBDT `load_actual ~ kalender + angin + surya`, dilatih ulang per origin hanya pada histori.
# - `load_peer`: beban asli untuk seri 01, 04, dan 07. Untuk 6 seri lainnya, beban diimputasi dengan GBDT dari `load_forecast` ketiga seri tersebut
#   pada `t` yang sama, juga dilatih ulang per origin hanya pada histori. `resid_peer = load_peer - renew`.
# - `time`: indeks waktu `t`, dipakai TabICL agar bisa memberi bobot lebih pada histori terbaru.

# %%
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
TSICL_PKGS = os.environ.get("TSICL_PKGS", "/marimo/tsicl_pkgs")   # lokasi paket tsicl jika dipasang dengan pip --target
if os.path.isdir(TSICL_PKGS) and TSICL_PKGS not in sys.path: sys.path.append(TSICL_PKGS)
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "tidak ada", "| torch", torch.__version__)

TAB_COLS = ["hour", "adow", "weekend", "holiday", "wind", "solar", "renew", "load", "resid", "wind_24", "renew_24", "resid_24",
            "renew_d", "wind_ramp", "solar_share", "load_proxy", "resid_proxy"]
COV_COLS = ["hour", "adow", "weekend", "holiday", "wind", "solar", "renew", "renew_24", "load_proxy", "resid_proxy"]
PROXY_IN = ["hour", "adow", "weekend", "holiday", "wind", "solar", "renew", "wind_24", "renew_24"]
COV_PEER = [c for c in COV_COLS if c not in ("load_proxy", "resid_proxy")] + ["load_peer", "resid_peer"]
LF_WIDE = full.pivot(index="t", columns="series_id", values="load_forecast")[LF]
def cov_lfonly(s):
    """Kovariat Chronos-2 / TimesFM / TS-ICL: beban hanya untuk seri yang memiliki load_forecast."""
    return COV_PEER if s in LF else [c for c in COV_PEER if c not in ("load_peer", "resid_peer")]
def peer_load(s, o):
    """load_forecast asli jika ada; selain itu imputasi GBDT dari load_forecast seri 01/04/07 pada t yang sama (dilatih pada baris < o)."""
    g, X = BASE[s]
    if s in LF:
        return X["load"].values.astype(float)
    P = LF_WIDE.reindex(g.t.values).reset_index(drop=True); P.columns = [f"lf_{c[-2:]}" for c in P.columns]
    Z = pd.concat([P, X[["hour", "adow", "weekend", "holiday"]]], axis=1)
    with threadpool_limits(1):
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, random_state=CFG["seed"]).fit(Z.iloc[:o], g.load_actual.values[:o])
    return m.predict(Z)
_FEAT_CACHE = {}
def fm_features(s, o):
    """Frame fitur seri s pada origin o untuk foundation model (proxy dan imputasi beban dilatih pada baris < o saja)."""
    if (s, o) not in _FEAT_CACHE:
        g, X = BASE[s]; X = X.copy()
        with threadpool_limits(1):
            m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=CFG["seed"])
            m.fit(X.loc[: o - 1, PROXY_IN], g.load_actual.values[:o])
        X["load_proxy"] = m.predict(X[PROXY_IN]); X["resid_proxy"] = X.load_proxy - X.renew
        X["load_peer"] = peer_load(s, o); X["resid_peer"] = X.load_peer - X.renew
        X["time"] = g.t.values.astype(float)
        _FEAT_CACHE[(s, o)] = X
    return _FEAT_CACHE[(s, o)]
def price(s):
    return BASE[s][0].price.values.astype("float64")
_X0 = fm_features(SERIES[1], ORIG[SERIES[1]][3])
print("contoh beban imputasi series_02 fold T-1 (5 jam pertama horizon):", _X0.load_peer.values[ORIG[SERIES[1]][3]:ORIG[SERIES[1]][3] + 5].round(1))

# %% [markdown]
# Fungsi inference untuk setiap model ada di sel berikut. Chronos-2 dipanggil per kelompok seri yang memiliki set kovariat yang sama, karena
# satu panggilan Chronos-2 membutuhkan kunci kovariat yang identik. TimesFM-2.5 memakai mode `xreg + timesfm`: regresi ridge pada kovariat, lalu
# TimesFM meramal residunya dengan konteks 2.048 jam. TS-ICL v2 memakai *test-time augmentation* ringan dan median sebagai estimator titik.
# TabICL dilatih in-context per seri dan origin pada target `asinh((y - median) / MAD)`, lalu kuantilnya dikembalikan dengan `sinh`.

# %%
def chronos2_direct(colfn):
    """Chronos-2, ramalan langsung 336 jam dengan kovariat masa lalu dan masa depan; kelompok per set kovariat."""
    from chronos import Chronos2Pipeline
    m = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cuda"); P = np.zeros((NF, NS, H, 3))
    for f in range(NF):
        ins = []
        for s in SERIES:
            o = ORIG[s][f]; cols = colfn(s); v = fm_features(s, o)[cols].values.T.astype("float32")
            ins.append(dict(target=price(s)[:o].astype("float32"), past_covariates={c: v[j, :o] for j, c in enumerate(cols)},
                            future_covariates={c: v[j, o:o + H] for j, c in enumerate(cols)}))
        keys = [tuple(sorted(d["past_covariates"])) for d in ins]
        for k in set(keys):
            idx = [i for i, kk in enumerate(keys) if kk == k]
            qs, _ = m.predict_quantiles([ins[i] for i in idx], prediction_length=H, quantile_levels=Q.tolist())
            for i, q in zip(idx, qs): P[f, i] = np.asarray(q.cpu(), dtype=float).reshape(-1, H, 3)[0]
    del m; return np.sort(P, -1)
def tabicl_combo(n_est=8):
    """TabICLv2 per seri dan origin: fitur tabular + beban tetangga + indeks waktu, target asinh."""
    from tabicl import TabICLRegressor
    cols = [c for c in TAB_COLS if c not in ("load_proxy", "resid_proxy")] + ["load_peer", "resid_peer", "time"]
    P = np.zeros((NF, NS, H, 3))
    for f in range(NF):
        for i, s in enumerate(SERIES):
            o = ORIG[s][f]; X = fm_features(s, o)[cols].copy(); p = price(s)[:o]
            med = np.median(p); mad = np.median(np.abs(p - med)) or np.std(p)
            Xb = X.loc[:, X.iloc[:o].notna().any()]; Xb = Xb.fillna(Xb.iloc[:o].median())
            m = TabICLRegressor(device="cuda", random_state=CFG["seed"], kv_cache=True, n_estimators=n_est)
            m.fit(Xb.iloc[:o].values, np.arcsinh((p - med) / mad))
            r = np.asarray(m.predict(Xb.iloc[o:o + H].values, output_type="quantiles", alphas=Q.tolist()), dtype=float).reshape(H, 3)
            P[f, i] = np.sinh(r) * mad + med
    return np.sort(P, -1)
def timesfm25_xreg(colfn, ctx=2048, ridge=1.0):
    """TimesFM-2.5 200M dengan XReg ('xreg + timesfm', ridge 1.0); kovariat yang tidak dimiliki suatu seri diisi nol."""
    import timesfm
    torch.set_float32_matmul_precision("high")
    m = timesfm.TimesFM_2p5_200M_torch.from_pretrained("google/timesfm-2.5-200m-pytorch")
    m.compile(timesfm.ForecastConfig(max_context=ctx, max_horizon=384, normalize_inputs=True, use_continuous_quantile_head=True,
                                     force_flip_invariance=True, infer_is_positive=False, fix_quantile_crossing=True, return_backcast=True))
    P = np.zeros((NF, NS, H, 3)); allc = sorted({c for s in SERIES for c in colfn(s)})
    for f in range(NF):
        ins, dyn = [], {}
        for s in SERIES:
            o = ORIG[s][f]; lo = max(0, o - ctx); F = fm_features(s, o); cs = colfn(s)
            ins.append(price(s)[lo:o].astype("float32"))
            for c in allc:
                v = np.nan_to_num(F[c].values.astype("float32")) if c in cs else np.zeros(len(F), dtype="float32")
                dyn.setdefault(c, []).append(v[lo:o + H])
        _, qt = m.forecast_with_covariates(inputs=ins, dynamic_numerical_covariates=dyn, xreg_mode="xreg + timesfm", ridge=ridge, force_on_cpu=False)
        qt = np.stack(qt) if isinstance(qt, list) else qt
        P[f] = np.asarray(qt)[:, -H:][..., [1, 5, 9]]
    del m; return np.sort(P, -1)
def tsicl_v2(colfn):
    """TS-ICL v2 zero-shot dengan kovariat masa depan yang diketahui; per kelompok set kovariat; tanpa clipping/pembulatan."""
    from tsicl import TSICL
    from huggingface_hub import hf_hub_download
    m = TSICL(model_path=hf_hub_download("taharnbl/TS-ICL", "tsicl-v2.ckpt"), allow_auto_download=False, precision=None)
    P = np.zeros((NF, NS, H, 3))
    for f in range(NF):
        ins = []
        for s in SERIES:
            o = ORIG[s][f]; cols = colfn(s); v = fm_features(s, o)[cols].values.T.astype("float32")
            ins.append(dict(target=price(s)[:o].astype("float32"), past_covariates={c: np.nan_to_num(v[j, :o]) for j, c in enumerate(cols)},
                            future_covariates={c: np.nan_to_num(v[j, o:o + H]) for j, c in enumerate(cols)}))
        keys = [tuple(sorted(d["past_covariates"])) for d in ins]
        for k in set(keys):
            idx = [i for i, kk in enumerate(keys) if kk == k]
            _, qt = m.forecast(inputs=[ins[i] for i in idx], prediction_length=H, quantile_levels=[0.1, 0.5, 0.9], device="cuda",
                               denormalize=True, point_estimator="median", tta="lite", clip_nonnegative=False, integer_round=False,
                               sign_flip=False, sort_quantiles=True, batch_size=16)
            qt = list(qt) if isinstance(qt, (list, tuple)) else [qt[j] for j in range(len(idx))] if len(idx) > 1 else [qt]
            for i, q in zip(idx, qt): P[f, i] = np.asarray(q.float().cpu() if hasattr(q, "cpu") else q, dtype=float).reshape(-1, 3)[-H:]
    del m; return np.sort(P, -1)

# %% [markdown]
# Kelima model dijalankan berurutan di kernel ini. Sebelum setiap model, generator acak torch dan presisi matmul dikembalikan ke keadaan awal
# proses Python yang baru, sehingga hasilnya tidak bergantung pada urutan. TimesFM dijalankan paling akhir karena mengubah presisi matmul secara global.
# Regresi kovariat TimesFM (XReg) memakai JAX; sel Import memaksa JAX berjalan di CPU agar presisinya sama dengan run asli.

# %%
FM_RUN = {"tsicl_lfonly": lambda: tsicl_v2(cov_lfonly), "c2_peer": lambda: chronos2_direct(lambda s: COV_PEER),
          "c2_lfonly": lambda: chronos2_direct(cov_lfonly), "ticl_combo": lambda: tabicl_combo(),
          "tfm25_lfonly": lambda: timesfm25_xreg(cov_lfonly)}
for n, fn in FM_RUN.items():
    torch.manual_seed(67280421310721); torch.set_float32_matmul_precision("highest")   # keadaan awal default torch
    t0 = time.time(); P = fn(); assert P.shape == (NF, NS, H, 3) and np.isfinite(P).all()
    RAW[n] = P; np.save(CFG["out_dir"] / f"{n}.npy", P); torch.cuda.empty_cache()
    print(f"[{n}] inference selesai dalam {time.time() - t0:.0f} detik")
FM = list(FM_RUN)
display(pd.DataFrame({n: score(np.sort(P, -1)) for n, P in RAW.items()}).T.round(4).rename_axis("member (mentah, sebelum kalibrasi)"))

# %% [markdown]
# Sebelum kalibrasi, TS-ICL v2 adalah model tunggal terbaik (CV 0,2233, d8_14 0,2450), disusul dua varian Chronos-2 (d8_14 0,268 dan 0,269).
# Model CPU lebih lemah jika berdiri sendiri (d8_14 0,278 sampai 0,309) dan intervalnya terlalu sempit, dengan coverage 80% hanya 48% sampai 60%.
# TimesFM-2.5 justru paling stabil antar fold (d8_sd 0,055). Interval yang terlalu sempit ini diperbaiki oleh kalibrasi pada bagian [4.5].

# %% [markdown]
# ### [4.5] Kalibrasi interval LOFO
#
# Lebar bawah (q50 - q10) dan lebar atas (q90 - q50) setiap member dikalikan faktor c dalam rentang 0,5 sampai 3,5. Untuk fold f, c dipilih pada
# **3 fold lainnya** (*leave-one-fold-out*) agar skor CV tetap jujur. Untuk TEST, c dipilih pada keempat fold. Median tidak diubah.

# %%
def q_loss(P, k):
    d = Y - P[:4, ..., k]; return (np.maximum(Q[k] * d, (Q[k] - 1) * d) / SC[..., None]).mean((1, 2))
GRID = np.linspace(0.5, 3.5, 31)
def calibrate(P, return_c=False):
    out = P.copy(); cs = np.zeros((NF, 2))
    for j, k in enumerate((0, 2)):
        tab = np.stack([q_loss(np.concatenate([P[..., :k], (P[..., 1] + c * (P[..., k] - P[..., 1]))[..., None], P[..., k + 1:]], -1), k) for c in GRID])
        for f in range(NF):
            fit = [g for g in range(4) if g != f]; c = GRID[int(np.argmin(tab[:, fit].mean(1)))]; cs[f, j] = c
            out[f, ..., k] = P[f, ..., 1] + c * (P[f, ..., k] - P[f, ..., 1])
    return (np.sort(out, -1), cs) if return_c else np.sort(out, -1)
MEM7 = ["lgb_cal_fund", "qr_cal_fund_spline", "combo_2", "c2_peer", "ticl_combo", "tfm25_lfonly", "c2_lfonly"]
CAL, CFAC = {}, {}
for m in MEM7: CAL[m], CFAC[m] = calibrate(RAW[m], True)
display(pd.DataFrame({m: dict(c_low_TEST=CFAC[m][-1, 0], c_up_TEST=CFAC[m][-1, 1], **score(CAL[m])) for m in MEM7}).T.round(4))

# %% [markdown]
# Model CPU membutuhkan pelebaran yang besar. Sisi bawah LightGBM dilebarkan 1,9 kali dan QR 1,6 kali, sehingga coverage LightGBM naik dari 48% ke 70%
# dan d8_14-nya membaik dari 0,3087 ke 0,2910. Foundation model hampir tidak diubah (c antara 0,8 dan 1,2). Setelah kalibrasi, `combo_2` menjadi member
# terbaik pada d8_14 (0,2686). Chronos-2 sedikit memburuk pada d8_14 (dari 0,269 ke 0,277) karena faktor yang dipilih dari 3 fold lain tidak selalu
# cocok untuk fold keempat. Itulah harga dari evaluasi LOFO yang jujur.

# %% [markdown]
# ### [4.6] Blend fam7, famX, famXT, dan famXT x0,8
#
# - **fam7** adalah rata-rata sederhana 7 member terkalibrasi. Bobot sama dipakai karena bobot hasil optimasi tidak stabil dengan hanya 4 fold.
# - **famX** = 0,5 * fam7 + 0,5 * TS-ICL v2 mentah, karena interval TS-ICL sudah terkalibrasi baik.
# - **famXT** memakai `q50_baru = 0,925 * q50_famX + 0,075 * rata-rata median 5 Theta`. Lebar interval famX dipertahankan, yaitu
#   q10_baru = q50_baru - (q50 - q10) dan q90_baru = q50_baru + (q90 - q50). Bobot 0,075 dipilih dengan nested LOFO di E024 (pilihan per fold 0,075, 0,1, 0,075, dan 0,075).
# - **famXT x0,8** mempersempit interval famXT 20% di sekitar median. Varian ini adalah pilihan final kedua, untuk berjaga-jaga jika minggu private lebih tenang.

# %%
def sharp(P, c):
    o = P.copy(); o[..., 0] = P[..., 1] + c * (P[..., 0] - P[..., 1]); o[..., 2] = P[..., 1] + c * (P[..., 2] - P[..., 1]); return np.sort(o, -1)
TH = list(THETA_MODELS)
TE = np.mean([THETA[n][..., 1] for n in TH], 0)
def tmix(P, w, te=TE):
    lo, up = P[..., 1] - P[..., 0], P[..., 2] - P[..., 1]; m = (1 - w) * P[..., 1] + w * te
    return np.sort(np.stack([m - lo, m, m + up], -1), -1)
def build(cal, ts, te, w=CFG["theta_w"], members=MEM7):
    f7 = np.sort(np.mean([cal[m] for m in members], 0), -1); fx = np.sort(0.5 * f7 + 0.5 * ts, -1); return f7, fx, tmix(fx, w, te)
TS = np.sort(RAW["tsicl_lfonly"], -1)
F7, FX, FXT = build(CAL, TS, TE); FXT08 = sharp(FXT, CFG["sharp_c"])
LADDER = {"fam7": F7, "TS-ICL v2": TS, "Theta (5 var.)": np.mean([THETA[n] for n in TH], 0), "famX": FX, "famXT (A)": FXT, "famXT x0.8 (B)": FXT08}
lad = pd.DataFrame({n: score(P) for n, P in LADDER.items()}).T
base8 = Lgrid(FX)[..., 168:].mean((1, 2))
lad["d8_delta_vs_famX"] = [(Lgrid(P)[..., 168:].mean((1, 2)) - base8).mean() for P in LADDER.values()]
lad["folds_better_than_famX"] = [int(((Lgrid(P)[..., 168:].mean((1, 2)) - base8) < 0).sum()) for P in LADDER.values()]
display(lad.round(4))
for n, P in [("famXT", FXT), ("famXT_sharp080", FXT08), ("fam7", F7), ("famX", FX)]: np.save(CFG["out_dir"] / f"{n}.npy", P)

# %% [markdown]
# Setiap tahap memperbaiki d8_14. fam7 mencapai 0,2552, lebih baik daripada member terbaiknya (0,2686). famX turun ke 0,2447, dan famXT turun lagi
# ke 0,2409, yaitu -0,0038 dibanding famX dan lebih baik pada **keempat fold**. CV keseluruhan famXT adalah 0,2175 dengan coverage 84%.
#
# Varian x0,8 menukar coverage (75%) dengan interval yang lebih tajam. d1_7-nya terbaik (0,1934), tetapi d8_14-nya lebih buruk (0,2422) dan hanya
# 2 dari 4 fold yang lebih baik daripada famX.
#
# Baris "Theta (5 var.)" bernilai 1,56 karena interval bawaan Theta sangat lebar (coverage 99,9%). Yang dipakai dari Theta hanya mediannya.

# %% [markdown]
# ## 5. Evaluation
#
# Bagian ini menilai famXT dari beberapa sisi (*post-analysis*), lalu menjelaskan apa yang menggerakkan prediksinya (*xAI*).
#
# ### [5.1] Skor d8_14 per fold
#
# Private LB setara dengan minggu kedua horizon. Model yang dicari adalah model yang unggul **secara konsisten** pada d8_14 di setiap fold,
# bukan hanya pada rata-ratanya.

# %%
rows = []
for n, P in LADDER.items():
    l = Lgrid(P)
    for f in range(4): rows.append(dict(model=n, fold=FOLDS[f], d1_7=l[f, :, :168].mean(), d8_14=l[f, :, 168:].mean()))
pf = pd.DataFrame(rows); display(pf.pivot(index="model", columns="fold", values="d8_14").round(4))
fig, ax = plt.subplots(figsize=(10, 4)); w = 0.13
for j, n in enumerate([n for n in LADDER if n != "Theta (5 var.)"]):
    v = pf[pf.model == n].d8_14.values; ax.bar(np.arange(4) + j * w, v, w, label=n)
ax.set_xticks(np.arange(4) + 2 * w, FOLDS[:4]); ax.set(ylabel="scaled pinball d8-14", title="d8-14 per fold"); ax.legend(fontsize=7, ncol=3)
savefig("post_folds")

# %% [markdown]
# famXT lebih baik daripada famX di keempat fold: 0,2060 dibanding 0,2117 (T-4), 0,3251 dibanding 0,3284 (T-3), 0,2574 dibanding 0,2615 (T-2),
# dan 0,1753 dibanding 0,1772 (T-1). Fold T-3 paling sulit (0,33) karena memuat lonjakan harga seri 07 (lihat [5.5]). Varian x0,8 menang di T-4 dan T-1,
# yaitu fold yang tenang, tetapi kalah di T-3 dan T-2. Pola ini menjadi alasan varian x0,8 dipakai sebagai pilihan kedua, bukan pengganti.

# %% [markdown]
# ### [5.2] Galat menurut hari horizon
#
# Kurva menampilkan loss rata-rata per hari ke-1 sampai ke-14. Area abu-abu adalah bagian private.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
for n in ["fam7", "famX", "famXT (A)", "famXT x0.8 (B)"]:
    ax.plot(np.arange(1, 15), Lgrid(LADDER[n]).reshape(4, NS, 14, 24).mean((0, 1, 3)), marker="o", ms=3, label=n)
ax.axvspan(7.5, 14.5, color="grey", alpha=0.1); ax.text(10, ax.get_ylim()[1] * 0.97, "private (hari 8-14)", ha="center", fontsize=8)
ax.set(xlabel="hari horizon", ylabel="scaled pinball"); ax.legend(); savefig("post_horizon")
dd = Lgrid(FXT).reshape(4, NS, 14, 24).mean((0, 1, 3)); print("famXT per hari:", dd.round(3))

# %% [markdown]
# Loss famXT naik dari 0,127 pada hari pertama menjadi 0,216 pada hari ke-14 (rata-rata d1_7 0,194 dan d8_14 0,241), karena ketidakpastian level
# bertambah seiring horizon. Selisih famXT terhadap fam7 paling besar pada minggu kedua, sesuai dengan tujuan koreksi level.

# %% [markdown]
# ### [5.3] Galat per seri dan fold
#
# Heatmap menampilkan loss d8_14 famXT. Karena semua seri berbobot sama, satu seri yang sulit dapat menggeser peringkat.

# %%
hm = Lgrid(FXT)[..., 168:].mean(-1)
fig, ax = plt.subplots(figsize=(9, 3.5)); im = ax.imshow(hm, cmap="magma_r", aspect="auto")
ax.set_xticks(range(NS), [s[-2:] for s in SERIES]); ax.set_yticks(range(4), FOLDS[:4]); plt.colorbar(im, ax=ax)
for f in range(4):
    for i in range(NS): ax.text(i, f, f"{hm[f, i]:.2f}", ha="center", va="center", fontsize=7, color="w" if hm[f, i] > hm.mean() else "k")
ax.set_title("famXT d8-14 scaled pinball (seri x fold)"); savefig("post_series_fold")
d_s = (Lgrid(FXT) - Lgrid(FX))[..., 168:].mean((0, 2))
display(pd.Series(d_s, index=[s[-2:] for s in SERIES]).round(4).rename("delta d8_14 famXT - famX").to_frame().T)

# %% [markdown]
# Koreksi Theta membantu 8 dari 9 seri. Efek terbesarnya ada di seri 02 (-0,0140) dan seri 03 (-0,0073), yaitu dua seri yang levelnya turun tajam
# menjelang akhir train (EDA [4.1]). Satu-satunya seri yang memburuk adalah seri 07 (+0,0036). Sel tergelap pada heatmap adalah seri 07 pada fold T-3,
# yang memuat lonjakan harga.

# %% [markdown]
# ### [5.4] Kalibrasi kuantil
#
# Tabel menampilkan proporsi harga aktual di bawah q10, q50, dan q90 (idealnya 10%, 50%, dan 90%), coverage interval 80%, serta lebar interval
# relatif terhadap skala. *Under-coverage* berarti interval terlalu sempit dan berisiko jika minggu private bergejolak.

# %%
cal_tab = pd.DataFrame({n: {"P(y<q10)": (Y < P[:4, ..., 0]).mean(), "P(y<q50)": (Y < P[:4, ..., 1]).mean(), "P(y<q90)": (Y < P[:4, ..., 2]).mean(),
                            "cov80": ((Y >= P[:4, ..., 0]) & (Y <= P[:4, ..., 2])).mean(),
                            "lebar rata2 / skala": ((P[:4, ..., 2] - P[:4, ..., 0]) / SC[..., None]).mean()} for n, P in LADDER.items()}).T
display(cal_tab.round(3))

# %% [markdown]
# famXT terkalibrasi dengan baik: 7,8% harga berada di bawah q10, 54,3% di bawah q50, dan 91,8% di bawah q90, dengan coverage 84%. Koreksi Theta
# menurunkan bias median dari 56,7% (famX) ke 54,3%, karena median famX cenderung terlalu tinggi saat level turun. Varian x0,8 memangkas lebar interval
# dari 2,18 menjadi 1,75 skala, dan coverage-nya turun ke 74,6%.

# %% [markdown]
# ### [5.5] Fan chart fold T-1 dan galat harian terbesar
#
# Grafik membandingkan interval q10 sampai q90 dan median famXT dengan harga aktual untuk 3 seri pada fold terakhir. Garis putus-putus menandai
# awal hari ke-8. Tabel mendaftar 8 kombinasi seri, fold, dan hari dengan loss tertinggi.

# %%
fig, axes = plt.subplots(3, 1, figsize=(14, 8), sharex=True)
for ax, i in zip(axes, [0, 4, 8]):
    x = np.arange(H); ax.fill_between(x, FXT[3, i, :, 0], FXT[3, i, :, 2], alpha=0.3, label="q10 sampai q90")
    ax.plot(x, FXT[3, i, :, 1], lw=1, label="q50"); ax.plot(x, Y[3, i], lw=0.8, color="k", label="aktual"); ax.axvline(168, ls="--", c="grey")
    ax.set_title(f"{SERIES[i]}, fold T-1", fontsize=9)
axes[0].legend(ncol=3, fontsize=8); savefig("post_fan_T1")
day = Lgrid(FXT).reshape(4, NS, 14, 24).mean(-1)
top = sorted([(day[f, i, d], FOLDS[f], SERIES[i], d + 1) for f in range(4) for i in range(NS) for d in range(14)], reverse=True)[:8]
display(pd.DataFrame(top, columns=["loss", "fold", "series", "hari_horizon"]).round(3))

# %% [markdown]
# Fan chart mengikuti siklus harian dengan baik dan sebagian besar harga aktual berada di dalam pita. Hari terburuk jauh di atas yang lain, yaitu seri 07
# fold T-3 hari ke-10 dengan loss 3,45 (sekitar 14 kali rata-rata). Hari itu berisi lonjakan harga yang tidak tampak di fundamental mana pun. Hari-hari
# terburuk berikutnya (0,88 sampai 1,09) tersebar di seri 03, 04, dan 06. Lonjakan seperti ini tidak dapat diprediksi dan menjadi sumber noise terbesar
# pada skor private.

# %% [markdown]
# ### [5.6] xAI: TreeSHAP member LightGBM
#
# Kontribusi SHAP setiap fitur terhadap prediksi q50 `lgb_cal_fund` dihitung pada horizon TEST secara eksak dengan `pred_contrib=True` milik LightGBM
# (TreeSHAP). Agar antar seri sebanding, nilai |SHAP| dibagi skala metrik seri.

# %%
fx_ = NF - 1; shap_rows, dep = [], {}
for i, s in enumerate(SERIES):
    P, ms, Xh = lgb_task(s, ORIG[s][fx_], return_models=True)
    contrib = ms[1].booster_.predict(Xh, pred_contrib=True)           # kolom terakhir = expected value
    sh = pd.DataFrame(contrib[:, :-1], columns=Xh.columns)
    sc = series_scale(train[train.series_id == s].sort_values("t").price.values[:ORIG[s][fx_]])
    shap_rows.append((sh.abs().mean() / sc).rename(s)); dep[s] = (Xh, sh)
shap_tab = pd.concat(shap_rows, axis=1).T
order = shap_tab.mean().sort_values(ascending=False).index
fig, ax = plt.subplots(figsize=(9, 4)); shap_tab[order].boxplot(ax=ax, rot=45); ax.set(ylabel="mean |SHAP| / skala seri", title=f"LightGBM q50, fold {FOLDS[fx_]}")
savefig("xai_lgb_shap")
display(shap_tab[order].round(3))

# %% [markdown]
# Pada 3 seri yang memiliki data beban, **beban residual** menjadi penggerak utama dengan rata-rata |SHAP| 1,70 skala di seri 01, 1,21 di seri 04, dan
# 0,70 di seri 07. Pada 6 seri lainnya, **terbarukan** dan **jam** memimpin (terbarukan 0,87 di seri 02 dan 0,74 di seri 08, sedangkan jam 0,33 sampai
# 0,55 skala). Di seri 07, surya (0,54) menggantikan terbarukan sebagai sinyal jam siang. `weekend` dan `holiday` hampir nol karena informasinya sudah
# tertangkap oleh `adow`.

# %% [markdown]
# ### [5.7] xAI: dependence plot SHAP
#
# Setiap titik mewakili satu jam horizon. Sumbu x adalah nilai fitur, sumbu y adalah kontribusinya terhadap q50, dan warna menunjukkan jam.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (s, feat) in zip(axes, [(SERIES[0], "resid" if "resid" in dep[SERIES[0]][0] else "renew"), (SERIES[4], "renew"), (SERIES[4], "hour")]):
    Xh, sh = dep[s]; ax.scatter(Xh[feat], sh[feat], s=6, c=Xh["hour"], cmap="twilight"); ax.set(title=f"{s}: SHAP({feat})", xlabel=feat, ylabel="kontribusi ke q50")
savefig("xai_lgb_dependence")

# %% [markdown]
# Kontribusi beban residual di seri 01 naik secara monoton dan makin curam pada nilai tinggi, mencerminkan bentuk kurva penawaran. Kontribusi terbarukan
# di seri 05 turun secara monoton (*merit order*). SHAP untuk jam membentuk profil harian dengan puncak pagi dan sore serta lembah siang. Artinya model
# mempelajari hubungan yang masuk akal secara ekonomi, bukan artefak data.

# %% [markdown]
# ### [5.8] xAI: efek driver pada regresi kuantil spline
#
# Kurva menampilkan respons parsial q10, q50, dan q90 dari `qr_cal_fund_spline` ketika driver diubah dari persentil 5 ke persentil 95, sementara
# fitur lain ditahan pada rata-rata horizon. Model linear dengan spline ini mudah ditafsirkan dan memperlihatkan bentuk tidak linear serta pelebaran interval.

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, i in zip(axes, [0, 4, 8]):
    s = SERIES[i]; o = ORIG[s][fx_]; P, ms, D, drv = qr_task(s, o, return_models=True)
    g, X = get_X(s, o, ["CAL", "FUND", "ROLL", "LAG"]); grid = np.quantile(drv[:o], np.linspace(0.05, 0.95, 25))
    sp = SplineTransformer(n_knots=5, degree=3).fit(drv[:o, None]); mu, sd = drv[:o].mean(), drv[:o].std()
    row = D.iloc[o:o + H].mean().copy(); curves = []
    for v in grid:
        r = row.copy(); r[[c for c in D.columns if c.startswith("sp_")]] = sp.transform([[v]])[0]
        for c in [c for c in D.columns if c.endswith("_x_drv")]: r[c] = (X.hour.iloc[o:o + H] // 6 == int(c.split("_")[1])).mean() * (v - mu) / sd
        drv_col = "resid" if "resid" in D.columns else "renew"; Fc = X[drv_col]
        r[drv_col] = ((v if drv_col == "resid" else -v) - Fc.iloc[:o].mean()) / Fc.iloc[:o].std()
        curves.append([m.predict(r.values[None])[0] for m in ms])
    curves = np.array(curves)
    for k, lab in enumerate(["q10", "q50", "q90"]): ax.plot(grid, curves[:, k], label=lab)
    ax.set(title=s, xlabel="driver (beban residual atau terbarukan bertanda negatif)", ylabel="harga"); ax.legend(fontsize=7)
savefig("xai_qr_driver")

# %% [markdown]
# Di seri 01, q50 naik dari sekitar 35 ke 186 ketika beban residual naik dari persentil 5 ke persentil 95, dan kemiringannya makin curam di ujung atas
# (bentuk *hockey stick* pada kurva penawaran). q90 melebar jauh lebih cepat (sampai sekitar 245) dibanding q10 (sekitar 130), sehingga risiko lonjakan
# berada di sisi atas. Seri 09 memperlihatkan pola yang sama, dengan q90 melonjak ke sekitar 610 saat terbarukan sangat rendah. Seri 05 hampir linear
# dengan interval yang sempit.

# %% [markdown]
# ### [5.9] xAI: siapa yang menggerakkan median akhir?
#
# Sebelum kuantil diurutkan, median famXT adalah kombinasi linear `q50 = 0,925 * (0,5 * rata-rata 7 member + 0,5 * TS-ICL) + 0,075 * Theta`.
# Bobot efektifnya adalah 0,066 untuk setiap member fam7, 0,4625 untuk TS-ICL, dan 0,075 untuk Theta. Tarikan member m didefinisikan sebagai
# bobot_m * (q50_m - q50_akhir), dirata-rata atas horizon TEST dan dibagi skala seri. Nilai positif berarti member tersebut menaikkan ramalan,
# dan jumlah tarikan semua member sama dengan 0.

# %%
fz = NF - 1; W = {m: 0.925 * 0.5 / 7 for m in MEM7}; W["tsicl_lfonly"] = 0.925 * 0.5; W["theta"] = CFG["theta_w"]
q50m = {m: CAL[m][fz, ..., 1] for m in MEM7}; q50m["tsicl_lfonly"] = TS[fz, ..., 1]; q50m["theta"] = TE[fz]
lin = sum(W[m] * q50m[m] for m in W)
pull = pd.DataFrame({m: (W[m] * (q50m[m] - lin)).mean(-1) / SC[-1] for m in W}, index=SERIES)
print("bobot efektif:", {m: round(w, 4) for m, w in W.items()}, "| selisih maks linear vs q50 akhir:", f"{np.abs(lin - FXT[fz, ..., 1]).max():.2e}")
fig, ax = plt.subplots(figsize=(12, 4)); pull.plot.bar(ax=ax, width=0.85); ax.set(ylabel="tarikan / skala seri", title=f"Tarikan member pada q50 famXT ({FOLDS[fz]})")
ax.legend(fontsize=7, ncol=3); savefig("xai_blend_pull"); display(pull.round(3))

# %% [markdown]
# Dekomposisi linear ini eksak, dengan selisih 2e-13 terhadap q50 akhir. Pada horizon TEST, TS-ICL menarik ramalan paling kuat karena bobotnya terbesar:
# +0,12 skala di seri 01 dan -0,06 di seri 05 dan 06. Theta menarik ke arah yang berlawanan pada seri yang sama (+0,11 di seri 06 dan +0,08 di seri 03),
# sehingga kedua model ini saling mengoreksi level. Ketujuh member fam7 masing-masing hanya menggeser paling banyak 0,06 skala.

# %% [markdown]
# ### [5.10] xAI: leave-one-member-out
#
# famXT dibangun ulang tanpa satu member (bobot member lain dinormalisasi ulang), lalu perubahan d8_14 CV diukur. **Nilai positif berarti member itu
# membantu**, karena menghapusnya memperburuk skor. `folds_worse` menunjukkan konsistensinya.

# %%
base = Lgrid(FXT)[..., 168:].mean((1, 2)); imp = []
for m in MEM7:
    _, _, P = build(CAL, TS, TE, members=[x for x in MEM7 if x != m]); d = Lgrid(P)[..., 168:].mean((1, 2)) - base
    imp.append(dict(member=m, delta_d8_if_removed=d.mean(), folds_worse=int((d > 0).sum())))
for lab, (ts_, te_, w_) in {"tsicl_lfonly": (None, TE, CFG["theta_w"]), "theta": (TS, TE, 0.0)}.items():
    if ts_ is None:
        f7 = np.sort(np.mean([CAL[m] for m in MEM7], 0), -1); P = tmix(f7, w_, te_)
    else:
        _, _, P = build(CAL, ts_, te_, w=w_)
    d = Lgrid(P)[..., 168:].mean((1, 2)) - base; imp.append(dict(member=lab, delta_d8_if_removed=d.mean(), folds_worse=int((d > 0).sum())))
imp = pd.DataFrame(imp).set_index("member").sort_values("delta_d8_if_removed", ascending=False); display(imp.round(4))
fig, ax = plt.subplots(figsize=(9, 3.5)); imp.delta_d8_if_removed.plot.barh(ax=ax); ax.set(xlabel="delta d8-14 jika dihapus (positif berarti member membantu)")
savefig("xai_lomo")

# %% [markdown]
# TS-ICL v2 adalah member terpenting: menghapusnya memperburuk d8_14 sebesar +0,0106 (3 dari 4 fold). Berikutnya Theta (+0,0038, **4 dari 4 fold**),
# lalu TimesFM-2.5 (+0,0010) dan `combo_2` (+0,0008). Member lainnya bernilai sekitar 0,0003 atau kurang, jauh di bawah noise fold. Hal ini tidak berarti
# mereka tidak berguna. Rata-rata 7 member tetap meredam varians, dan efek individunya memang kecil karena bobot masing-masing hanya 0,066.

# %% [markdown]
# ### [5.11] xAI: koreksi Theta, level atau bentuk?
#
# Pergeseran median akibat Theta dipecah menjadi komponen **level harian** (rata-rata per hari) dan **bentuk intra-hari** (sisanya). Masing-masing
# komponen lalu diterapkan sendiri ke famX dan diukur.

# %%
shift = CFG["theta_w"] * (TE - FX[..., 1])
lvl_s = shift.reshape(NF, NS, 14, 24).mean(-1, keepdims=True).repeat(24, -1).reshape(NF, NS, H); shp_s = shift - lvl_s
def apply_shift(P, sft): return np.sort(P + sft[..., None], -1)
comp = {}
for n, sft in [("level saja", lvl_s), ("bentuk saja", shp_s), ("penuh (famXT)", shift)]:
    d = Lgrid(apply_shift(FX, sft))[..., 168:].mean((1, 2)) - Lgrid(FX)[..., 168:].mean((1, 2))
    comp[n] = dict(delta_d8=d.mean(), sd=d.std(ddof=1), folds_better=int((d < 0).sum()))
display(pd.DataFrame(comp).T.round(4))

# %% [markdown]
# Hampir seluruh gain berasal dari **level**. Komponen level sendiri memberi -0,0036 (4 dari 4 fold), komponen bentuk -0,0000 (1 dari 4 fold), dan gabungan
# keduanya -0,0038. Theta tidak lebih pintar membaca pola jam. Keunggulannya adalah cepat menyesuaikan diri dengan level terkini beserta drift-nya,
# sedangkan member lain cenderung menarik ke level histori yang lebih panjang. Temuan ini sejalan dengan EDA [4.1], yang menunjukkan level bergeser
# sekitar 0,7 skala antar minggu.

# %% [markdown]
# ## 6. Submission
#
# Ramalan TEST famXT (A) dan famXT x0,8 (B) ditulis dengan format `id, price_q10, price_q50, price_q90` (3.024 baris, urutan id mengikuti test.csv).
# Setiap file diperiksa agar tidak ada NaN dan q10 <= q50 <= q90. Setelah itu file dibandingkan dengan file yang benar-benar dikirim ke Kaggle
# (`reference_submitted/`). File referensi ini hanya dipakai untuk verifikasi, bukan untuk membangun prediksi.

# %%
def write_sub(P, path):
    rows = []
    for i, s in enumerate(SERIES):
        t = np.sort(test[test.series_id == s].t.values); assert len(t) == H
        rows.append(pd.DataFrame(dict(id=[f"{s}_{x}" for x in t], price_q10=P[4, i, :, 0], price_q50=P[4, i, :, 1], price_q90=P[4, i, :, 2])))
    sub = pd.concat(rows, ignore_index=True).set_index("id").loc[test.id].reset_index()
    assert len(sub) == len(test) and sub.isna().sum().sum() == 0
    assert ((sub.price_q10 <= sub.price_q50) & (sub.price_q50 <= sub.price_q90)).all()
    sub.to_csv(path, index=False); return sub
if HAS_TEST:
    for name, P in [("sub_famXT.csv", FXT), ("sub_famXT_sharp080.csv", FXT08)]:
        sub = write_sub(P, CFG["out_dir"] / name); r = CFG["ref_dir"] / name
        if r.exists():
            R = pd.read_csv(r).set_index("id").loc[sub.id]; d = np.abs(sub.set_index("id").values - R.values)
            print(f"{name}: {len(sub)} baris | vs file yang dikirim: max|diff| {d.max():.4f}, mean|diff| {d.mean():.5f}, "
                  f"relatif thd level {d.mean() / np.abs(R.values).mean():.2e}")
    display(sub.head())
else:
    print("test.csv tidak ada, submission tidak ditulis (mode CV saja).")

# %% [markdown]
# Kedua file valid: 3.024 baris, tanpa NaN, dan kuantil berurutan. Selisihnya dengan file yang dikirim rata-rata 0,0095 (famXT) dan 0,0086 (x0,8),
# atau **6e-5 relatif** terhadap level harga, dengan maksimum 0,43. Seluruh selisih berasal dari TabICL di GPU yang tidak sepenuhnya deterministik,
# padahal bobotnya di blend hanya 0,066. Member lainnya identik dengan run asli, dan skor CV identik sampai 5 desimal (famXT 0,21750). Karena itu skor
# public run ini sama dengan yang tercatat, yaitu **0,21805 (A)** dan **0,21542 (B)**.

# %%
if HAS_TEST:
    fig, axes = plt.subplots(3, 3, figsize=(15, 8), sharex=True)
    for ax, i in zip(axes.ravel(), range(NS)):
        p = train[train.series_id == SERIES[i]].sort_values("t").price.values[-168:]
        ax.plot(np.arange(-168, 0), p, lw=0.7, c="k"); ax.fill_between(np.arange(H), FXT[4, i, :, 0], FXT[4, i, :, 2], alpha=0.3)
        ax.plot(np.arange(H), FXT[4, i, :, 1], lw=0.8); ax.set_title(SERIES[i], fontsize=9); ax.axvline(0, c="grey", ls="--")
    savefig("post_test_forecast")

# %% [markdown]
# Ramalan TEST (di kanan garis putus-putus) melanjutkan siklus harian dari minggu terakhir train (garis hitam), dan pitanya melebar pada seri dengan
# histori yang bergejolak (04 dan 09). Level awal horizon mengikuti level minggu terakhir, bukan rata-rata histori panjang. Inilah efek gabungan
# TS-ICL dan koreksi Theta.

# %% [markdown]
# # Kesimpulan dan batas interpretasi
#
# ### Ringkasan terhitung

# %%
display(lad.loc[["fam7", "famX", "famXT (A)", "famXT x0.8 (B)"], ["cv", "d1_7", "d8_14", "d8_sd", "cov80", "folds_better_than_famX"]].round(4))
print(f"selesai dalam {time.time() - T0:.0f}s; keluaran di {CFG['out_dir']}")

# %% [markdown]
# - **Pipeline:** tujuh member terkalibrasi LOFO membentuk fam7 (d8_14 0,2552). Setengahnya diganti TS-ICL v2 menjadi famX (0,2447), lalu mediannya
#   ditarik 7,5% ke Theta menjadi famXT (**0,2409**, lebih baik di 4 dari 4 fold). Varian x0,8 menajamkan interval untuk skenario minggu private yang tenang.
# - **Dari EDA ke desain:** level harga bergeser sekitar 0,7 skala antar minggu (EDA [4.1]), dan harga sangat dipengaruhi terbarukan serta beban residual
#   (EDA [3.1]). Karena itu model fundamental dan foundation model dengan kovariat digabung, lalu level dikoreksi dengan Theta.
# - **xAI:** LightGBM digerakkan oleh beban residual, terbarukan, dan jam dengan arah yang masuk akal secara ekonomi ([5.6] sampai [5.8]). TS-ICL dan Theta
#   adalah dua member terpenting ([5.10]), dan gain Theta hampir seluruhnya berasal dari level harian ([5.11]).
# - **Reproduksi:** semua member dilatih ulang dari data mentah, dan submission hasil run ini sama dengan file yang dikirim (selisih 6e-5 relatif).
#
# Catatan:
#
# - Hanya ada 4 fold dan 9 seri, sehingga selisih di bawah sekitar 0,002 berada di dalam noise fold. Member dengan efek sekitar 0,0003 pada [5.10]
#   tidak dapat dibedakan dari nol.
# - Bobot Theta (0,075) dan pilihan famX ditetapkan setelah melihat banyak kandidat (sekitar 25 varian di E024). Gain sebenarnya di private kemungkinan
#   sedikit lebih kecil dari 0,0038.
# - Foundation model tidak di-fine-tune (inference zero-shot). TabICL berbeda sekitar 5e-4 relatif antar run di GPU, sedangkan member lainnya deterministik.
# - Lonjakan harga seperti pada seri 07 fold T-3 (loss harian 3,45) tidak dapat diprediksi dari fitur yang tersedia dan menjadi sumber noise terbesar
#   pada skor private.
