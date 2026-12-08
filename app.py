import json
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# =========================================================
# Pemuatan model & data — TIDAK diubah logikanya
# =========================================================
BASE = Path(__file__).resolve().parent
bundle = joblib.load(BASE / "model" / "model_bundle.joblib")
reference = pd.read_csv(BASE / "data" / "reference_screening_data.csv")
LOG_DIR = BASE / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG = LOG_DIR / "prediction_log.csv"
model = bundle["model"]
features = bundle["features"]
threshold = float(bundle["threshold"])

# Feature importance global (hasil eksperimen asli, bukan dikarang).
# File opsional: jika tidak ditemukan, blok terkait disembunyikan.
PERM_PATH = BASE / "evaluation" / "permutation_importance.csv"
perm_importance = None
if PERM_PATH.exists():
    perm_importance = pd.read_csv(PERM_PATH).sort_values(
        "importance_mean", ascending=False
    )

# Ringkasan metrik test set dari notebook (hanya untuk ditampilkan).
# File opsional: jika tidak ditemukan, kartu metrik disembunyikan.
SUMMARY_PATH = BASE / "evaluation" / "evaluation_summary.json"
eval_summary = None
if SUMMARY_PATH.exists():
    try:
        eval_summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        eval_summary = None

LABEL_FITUR = {
    "age": "Usia", "sex": "Jenis kelamin", "cp": "Tipe nyeri dada",
    "trestbps": "Tekanan darah istirahat", "chol": "Kolesterol serum",
    "fbs": "Gula darah puasa >120 mg/dl",
}

# Teks untuk kode tipe nyeri dada (dipakai di form dan ringkasan hasil)
LABEL_CP = {
    1: "Nyeri dada tipikal (typical angina)",
    2: "Nyeri dada atipikal (atypical angina)",
    3: "Nyeri bukan akibat jantung (non-anginal pain)",
    4: "Tanpa gejala nyeri dada (asymptomatic)",
}

st.set_page_config(
    page_title="Skrining Awal Jantung",
    page_icon="🫀",
    layout="wide",
)

css_path = BASE / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def psi_numeric(reference_values, current_values, bins=10):
    ref = pd.to_numeric(pd.Series(reference_values), errors="coerce").dropna()
    cur = pd.to_numeric(pd.Series(current_values), errors="coerce").dropna()
    if len(ref) < 10 or len(cur) < 10:
        return np.nan
    edges = np.unique(ref.quantile(np.linspace(0, 1, bins + 1)).to_numpy())
    if len(edges) < 3:
        return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    rb = pd.cut(ref, edges, include_lowest=True)
    cb = pd.cut(cur, edges, include_lowest=True)
    cats = rb.cat.categories
    rp = rb.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    cp = cb.value_counts(normalize=True).reindex(cats, fill_value=0).clip(lower=1e-6)
    return float(((cp-rp) * np.log(cp/rp)).sum())


# =========================================================
# Helper tampilan (hanya HTML/CSS, tidak memengaruhi model)
# =========================================================
def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def section(title, hint=None):
    html(f'<div class="section-title">{title}</div>')
    if hint:
        html(f'<p class="section-hint">{hint}</p>')


def pct(value):
    """Posisi 0–100 untuk elemen skala, dibatasi agar tidak keluar track."""
    return min(max(value * 100, 0.0), 100.0)


# =========================================================
# Header + navigasi
# =========================================================
html(
    '<div class="app-header">'
    '<div class="app-logo">🫀</div>'
    '<div><p class="app-title">Prototipe Skrining Awal Indikasi Penyakit Jantung</p>'
    '<p class="app-subtitle">Simulasi edukatif berbasis Machine Learning — bukan alat diagnosis</p></div>'
    '</div>'
)
html(
    '<div class="disclaimer-box"><span class="disclaimer-icon">⚠️</span><div>'
    '<b>Prototipe akademik.</b> Bukan diagnosis atau pengganti dokter. '
    'Skor adalah probabilitas model terhadap label positif dataset UCI, bukan risiko klinis individual. '
    'Belum divalidasi untuk populasi Indonesia.</div></div>'
)

HALAMAN = ["🏠 Beranda", "🩺 Skrining & Hasil", "📘 Edukasi", "📊 Tentang & Monitoring"]
if "nav" not in st.session_state:
    st.session_state.nav = HALAMAN[0]


def buka_halaman(nama):
    st.session_state.nav = nama


halaman = st.radio(
    "Navigasi", HALAMAN, horizontal=True, key="nav", label_visibility="collapsed"
)

# =========================================================
# HALAMAN 1 — BERANDA
# =========================================================
if halaman == HALAMAN[0]:
    st.write("")
    col_hero, col_side = st.columns([1.35, 1], gap="large")
    with col_hero:
        html('<span class="hero-eyebrow">Skrining awal · ±1 menit</span>')
        html('<div class="hero-title">Kenali Kondisi Kesehatan Jantung Anda Lebih Awal</div>')
        html(
            '<p class="hero-subtitle">Isi enam data kesehatan dasar, lalu model Machine Learning '
            'akan memberi estimasi awal yang dapat menjadi bahan diskusi dengan tenaga medis.</p>'
        )
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            st.button(
                "Mulai Skrining  →", type="primary",
                on_click=buka_halaman, args=(HALAMAN[1],),
            )
        with col_btn2:
            st.button(
                "Pelajari Cara Kerjanya",
                on_click=buka_halaman, args=(HALAMAN[2],),
            )

    with col_side:
        if eval_summary:
            html(
                '<div class="model-card">'
                '<div class="model-card-title">Kinerja model pada data uji</div>'
                f'<div class="model-card-sub">{eval_summary.get("selected_model", "Model terpilih")} · '
                'UCI Heart Disease (4 cohort)</div>'
                '<div class="metric-grid">'
                f'<div class="metric-box"><div class="m-label">Recall</div><div class="m-value">{eval_summary["test_recall"]:.0%}</div></div>'
                f'<div class="metric-box"><div class="m-label">Precision</div><div class="m-value">{eval_summary["test_precision"]:.0%}</div></div>'
                f'<div class="metric-box"><div class="m-label">F1-score</div><div class="m-value">{eval_summary["test_f1"]:.2f}</div></div>'
                f'<div class="metric-box"><div class="m-label">ROC-AUC</div><div class="m-value">{eval_summary["test_roc_auc"]:.2f}</div></div>'
                '</div></div>'
            )
        else:
            html(
                '<div class="model-card"><div class="model-card-title">Tentang model</div>'
                '<div class="model-card-sub">Model klasifikasi yang dilatih pada dataset UCI Heart Disease.</div></div>'
            )

    section("Bagaimana cara kerjanya?")
    langkah = [
        ("1", "Isi data", "Usia, jenis kelamin, keluhan, dan hasil pemeriksaan dasar seperti tekanan darah dan kolesterol."),
        ("2", "Model memproses", "Model Machine Learning yang dilatih dari data UCI Heart Disease menghitung estimasi probabilitas."),
        ("3", "Lihat hasil", "Hasil ditampilkan dengan bahasa sederhana, disertai saran tindak lanjut umum — bukan diagnosis."),
    ]
    for kolom, (no, judul, isi) in zip(st.columns(3), langkah):
        with kolom:
            html(
                f'<div class="card"><div class="card-step">{no}</div>'
                f'<div class="card-title">{judul}</div><div class="card-text">{isi}</div></div>'
            )

    st.caption(
        "Prototipe ini dikembangkan untuk tugas akademik dan menggunakan dataset "
        "UCI Heart Disease (Cleveland, Hungary, Switzerland, VA Long Beach), yang berasal "
        "dari luar Indonesia dan belum tentu mewakili karakteristik populasi Indonesia."
    )

# =========================================================
# HALAMAN 2 — SKRINING & HASIL (form + hasil dalam satu alur)
# =========================================================
elif halaman == HALAMAN[1]:
    section("Form Skrining", "Isi data berikut dengan hasil pemeriksaan yang Anda miliki. Semua kolom wajib diisi.")

    with st.form("input_form"):
        html('<div class="form-step"><span>1</span>Informasi dasar</div>')
        col_a, col_b = st.columns(2)
        with col_a:
            age = st.number_input(
                "Usia (tahun)", 18, 100, 50,
                help="Rentang data referensi umumnya 29–77 tahun."
            )
        with col_b:
            sex_label = st.selectbox("Jenis kelamin", ["Perempuan", "Laki-laki"])

        html('<div class="form-step"><span>2</span>Keluhan & riwayat</div>')
        col_e, col_f = st.columns(2)
        with col_e:
            cp = st.selectbox(
                "Tipe nyeri dada", [1, 2, 3, 4],
                format_func=lambda x: LABEL_CP[x],
                help="Pilih sesuai keterangan dokter atau gejala yang paling mendekati kondisi Anda."
            )
        with col_f:
            fbs_label = st.selectbox(
                "Gula darah puasa di atas 120 mg/dl?", ["Tidak", "Ya"],
                help="Berdasarkan hasil tes gula darah setelah puasa, bila pernah diperiksa."
            )

        html('<div class="form-step"><span>3</span>Hasil pemeriksaan</div>')
        col_c, col_d = st.columns(2)
        with col_c:
            trestbps = st.number_input(
                "Tekanan darah istirahat (mmHg)", 60, 250, 130,
                help="Angka atas (sistolik) dari hasil pengukuran tekanan darah saat istirahat. Contoh: 120."
            )
        with col_d:
            chol = st.number_input(
                "Kolesterol total (mg/dl)", 80, 700, 220,
                help="Kadar kolesterol total dari hasil tes darah. Umumnya di bawah 200 mg/dl dianggap baik."
            )

        st.write("")
        submit = st.form_submit_button("Analisis Hasil Skrining", type="primary")

    if submit:
        row = {
            "age": float(age),
            "sex": 0.0 if sex_label == "Perempuan" else 1.0,
            "cp": float(cp),
            "trestbps": float(trestbps),
            "chol": float(chol),
            "fbs": 0.0 if fbs_label == "Tidak" else 1.0
        }
        x = pd.DataFrame([row], columns=features)

        with st.spinner("Model sedang menghitung estimasi..."):
            score = float(model.predict_proba(x)[0, 1])
        label = int(score >= threshold)

        jarak = score - threshold
        if jarak >= 0.15:
            warna, zona, badge_cls = "🔴", "Perlu perhatian segera", "badge-tinggi"
        elif jarak >= 0:
            warna, zona, badge_cls = "🟠", "Perlu perhatian", "badge-sedang-atas"
        elif jarak >= -0.15:
            warna, zona, badge_cls = "🟡", "Risiko rendah–sedang", "badge-sedang-bawah"
        else:
            warna, zona, badge_cls = "🟢", "Risiko rendah", "badge-rendah"

        # ---------- Kartu hasil utama ----------
        section("Hasil Skrining")
        zone_cls = badge_cls.replace("badge-", "zone-")
        ikon_zona = {"🔴": "!!", "🟠": "!", "🟡": "~", "🟢": "✓"}[warna]
        if label:
            pesan = ("Model memperkirakan adanya <b>indikasi yang perlu diperhatikan</b> "
                     "berdasarkan data yang dimasukkan.")
            catatan = ("Skor berada pada atau di atas ambang model. Ini <b>bukan diagnosis</b> — "
                       "konsultasikan kondisi kesehatan Anda kepada tenaga medis.")
        else:
            pesan = ("Model memperkirakan <b>belum ada indikasi kuat</b> "
                     "berdasarkan data yang dimasukkan.")
            catatan = ("Skor berada di bawah ambang model. Hasil ini <b>tidak menyingkirkan</b> "
                       "kemungkinan penyakit dan tidak boleh menjadi alasan menunda pemeriksaan medis.")

        html(
            f'<div class="result-card {zone_cls}">'
            '<div class="result-top">'
            f'<div><div class="result-label">Skor model</div><div class="result-score">{score:.1%}</div></div>'
            f'<span class="badge-risk {badge_cls}">{ikon_zona}&nbsp; {zona}</span>'
            '</div>'
            '<div class="scale">'
            '<div class="scale-track">'
            f'<div class="scale-threshold" style="left:{pct(threshold):.1f}%"></div>'
            f'<div class="scale-marker" style="left:{pct(score):.1f}%" title="Skor Anda"></div>'
            '</div>'
            '<div class="scale-labels">'
            '<span class="s-min">0%</span>'
            f'<span class="s-thr" style="left:{pct(threshold):.1f}%">Ambang {threshold:.0%}</span>'
            '<span class="s-max">100%</span>'
            '</div></div>'
            f'<p class="result-message">{pesan}</p>'
            f'<p class="result-note">{catatan}</p>'
            '</div>'
        )

        with st.expander("Apa arti hasil ini? (penjelasan & keterbatasan)"):
            st.markdown(
                "- **Apa arti skor ini?** Skor adalah perkiraan probabilitas dari model statistik, "
                "dihitung dari pola pada data historis UCI Heart Disease — bukan hasil pemeriksaan medis langsung.\n"
                "- **Apa arti garis putus-putus?** Itu ambang (threshold) model. Skor di kanan garis dianggap "
                "perlu diperhatikan, skor di kiri garis dianggap belum ada indikasi kuat.\n"
                "- **Apa yang memengaruhi hasil?** Kombinasi dari seluruh data yang Anda masukkan, "
                "dengan bobot pengaruh yang berbeda-beda (lihat bagian *Faktor yang Berpengaruh* di bawah).\n"
                "- **Apa keterbatasannya?** Model dilatih dari data pasien di luar Indonesia, berjumlah terbatas, "
                "dan tidak mencakup seluruh faktor risiko penyakit jantung.\n"
                "- **Mengapa ini bukan diagnosis?** Diagnosis memerlukan pemeriksaan klinis langsung oleh tenaga medis, "
                "termasuk riwayat kesehatan lengkap dan pemeriksaan fisik yang tidak dapat digantikan oleh skor statistik."
            )

        # ---------- Perbandingan dengan data referensi ----------
        section(
            "Data Anda Dibandingkan Data Referensi",
            "Area biru menunjukkan rentang umum (50% data di tengah, persentil 25–75). Titik gelap adalah nilai Anda.",
        )
        label_map_numerik = {"age": "Usia", "trestbps": "Tekanan darah istirahat", "chol": "Kolesterol serum"}
        satuan = {"age": "tahun", "trestbps": "mmHg", "chol": "mg/dl"}
        variabel_luar_rentang = []
        for kol, label_tampil in label_map_numerik.items():
            nilai = row[kol]
            ref_series = pd.to_numeric(reference[kol], errors="coerce").dropna()
            if len(ref_series) >= 10:
                p25, p75 = ref_series.quantile([0.25, 0.75])
                if nilai < p25:
                    posisi, pill = "Di bawah rentang umum", "pill-out"
                    variabel_luar_rentang.append(label_tampil)
                elif nilai > p75:
                    posisi, pill = "Di atas rentang umum", "pill-out"
                    variabel_luar_rentang.append(label_tampil)
                else:
                    posisi, pill = "Dalam rentang umum", "pill-in"
                # Batas sumbu tampilan (persentil 1–99, diperlebar bila nilai Anda di luarnya)
                lo = min(float(ref_series.quantile(0.01)), nilai)
                hi = max(float(ref_series.quantile(0.99)), nilai)
                span = (hi - lo) or 1.0
                pos = lambda v: (v - lo) / span * 100
                html(
                    '<div class="range-row">'
                    f'<div class="range-head"><span class="range-name">{label_tampil}</span>'
                    f'<span class="range-value">{nilai:.0f} {satuan[kol]}</span></div>'
                    '<div class="range-track">'
                    f'<div class="range-band" style="left:{pos(p25):.1f}%; width:{pos(p75) - pos(p25):.1f}%"></div>'
                    f'<div class="range-dot" style="left:{pos(nilai):.1f}%"></div>'
                    '</div>'
                    f'<div class="range-foot"><span>Rentang umum: {p25:.0f} – {p75:.0f} {satuan[kol]}</span>'
                    f'<span class="pill {pill}">{posisi}</span></div>'
                    '</div>'
                )
            else:
                html(
                    '<div class="range-row">'
                    f'<div class="range-head"><span class="range-name">{label_tampil}</span>'
                    f'<span class="range-value">{nilai:.0f} {satuan[kol]}</span></div>'
                    '<div class="range-foot"><span>Data referensi kurang</span>'
                    '<span class="pill pill-na">-</span></div></div>'
                )

        html(
            '<div class="chip-row">'
            f'<span class="chip">Jenis kelamin: <b>{sex_label}</b></span>'
            f'<span class="chip">Tipe nyeri dada: <b>{LABEL_CP[cp]}</b></span>'
            f'<span class="chip">Gula darah puasa &gt;120: <b>{fbs_label}</b></span>'
            '</div>'
        )

        # ---------- Faktor berpengaruh (global) ----------
        if perm_importance is not None:
            section(
                "Faktor yang Berpengaruh pada Model (Global)",
                "Tingkat pengaruh rata-rata tiap variabel terhadap model secara keseluruhan (permutation importance), "
                "diukur dari seluruh data uji — <b>bukan kontribusi personal Anda</b>.",
            )
            maks = max(float(perm_importance["importance_mean"].max()), 1e-9)
            baris = ""
            for _, r in perm_importance.iterrows():
                nama = LABEL_FITUR.get(r["feature"], r["feature"])
                nilai_imp = float(r["importance_mean"])
                lebar = max(nilai_imp, 0.0) / maks * 100
                baris += (
                    '<div class="imp-row">'
                    f'<span class="imp-name">{nama}</span>'
                    f'<div class="imp-track"><div class="imp-fill" style="width:{lebar:.1f}%"></div></div>'
                    f'<span class="imp-val">{nilai_imp:.3f}</span>'
                    '</div>'
                )
            html(f'<div class="card">{baris}</div>')

        with st.expander("Detail teknis (data mentah yang dikirim ke model)"):
            st.dataframe(x, hide_index=True)

        # ---------- Saran ----------
        section("Saran Tindak Lanjut")
        saran_umum = {
            "🔴": "Skor berada jauh di atas ambang. Pertimbangkan untuk segera memeriksakan diri ke tenaga medis/fasilitas kesehatan terdekat guna evaluasi lebih lanjut.",
            "🟠": "Skor berada sedikit di atas ambang. Disarankan menjadwalkan pemeriksaan kesehatan dalam waktu dekat.",
            "🟡": "Skor berada sedikit di bawah ambang. Tetap pantau kondisi secara berkala dan jaga pola hidup sehat.",
            "🟢": "Skor berada jauh di bawah ambang. Pertahankan pola hidup sehat dan lakukan pemeriksaan rutin sesuai anjuran umum.",
        }
        html(f'<div class="advice-main">{saran_umum[warna]}</div>')
        saran_lain = [
            "Lakukan pemeriksaan kesehatan secara berkala, terutama tekanan darah dan kolesterol.",
            "Jaga pola makan seimbang dan lakukan aktivitas fisik sesuai kondisi tubuh.",
            "Berkonsultasilah dengan tenaga kesehatan apabila memiliki keluhan atau kekhawatiran.",
        ]
        if variabel_luar_rentang:
            daftar = ", ".join(variabel_luar_rentang)
            saran_lain.append(
                f"Variabel berikut berada di luar rentang umum pada data referensi: <b>{daftar}</b>. "
                "Ini bukan indikasi medis tertentu — hanya perbandingan statistik dengan data historis. "
                "Diskusikan nilai ini dengan tenaga medis jika ingin memastikan maknanya."
            )
        html('<div class="card"><ul class="advice-list">' + "".join(f"<li>{s}</li>" for s in saran_lain) + "</ul></div>")
        st.caption(
            "Saran di atas bersifat umum dan edukatif, bukan rencana perawatan. "
            "Keputusan medis tetap harus melalui konsultasi dengan tenaga kesehatan. "
            "Ingin mencoba data lain? Ubah isian form di atas lalu tekan Analisis Hasil Skrining kembali."
        )

        log = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **row, "model_probability": score,
            "threshold": threshold, "predicted_label": label
        }
        pd.DataFrame([log]).to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
        st.success("Prediksi demo dicatat untuk monitoring, tanpa identitas pribadi.")

# =========================================================
# HALAMAN 3 — EDUKASI
# =========================================================
elif halaman == HALAMAN[2]:
    section("Edukasi Kesehatan Jantung", "Ringkasan umum untuk membantu memahami istilah dan konteks skrining ini.")

    with st.expander("Apa itu penyakit jantung?", expanded=True):
        st.write(
            "Penyakit jantung mencakup berbagai kondisi yang memengaruhi fungsi jantung, "
            "termasuk penyempitan atau penyumbatan pembuluh darah jantung (penyakit jantung koroner). "
            "Gejalanya bervariasi dan tidak selalu muncul pada tahap awal."
        )
    with st.expander("Faktor risiko umum penyakit jantung"):
        st.write(
            "Beberapa faktor yang umumnya dikaitkan dengan risiko penyakit jantung antara lain: usia, "
            "tekanan darah tinggi, kadar kolesterol tinggi, kadar gula darah tinggi, kurang aktivitas fisik, "
            "pola makan tidak seimbang, serta riwayat keluarga."
        )
    with st.expander("Mengapa pemeriksaan kesehatan berkala itu penting?"):
        st.write(
            "Banyak faktor risiko penyakit jantung tidak menimbulkan gejala pada tahap awal. "
            "Pemeriksaan berkala membantu mendeteksi perubahan sejak dini, sehingga langkah pencegahan "
            "dapat dilakukan lebih awal."
        )
    with st.expander("Arti istilah pada form skrining"):
        st.write(
            "- **Tipe nyeri dada**: kategori gejala nyeri dada yang pernah dialami, dari yang bersifat khas "
            "jantung hingga tanpa gejala sama sekali.\n"
            "- **Tekanan darah istirahat**: angka sistolik (angka atas) hasil pengukuran tekanan darah saat tubuh "
            "dalam keadaan tenang.\n"
            "- **Kolesterol serum**: kadar kolesterol total dalam darah, diukur melalui tes laboratorium.\n"
            "- **Gula darah puasa**: kadar gula darah setelah berpuasa beberapa jam, dibandingkan dengan ambang 120 mg/dl."
        )
    with st.expander("Bagaimana cara kerja Machine Learning dalam skrining ini?"):
        st.write(
            "Model mempelajari pola dari ribuan data pasien sebelumnya (dataset UCI Heart Disease), lalu digunakan "
            "untuk memperkirakan probabilitas kemunculan pola serupa pada data baru. Model ini **tidak memeriksa** "
            "kondisi tubuh secara langsung — ia hanya membandingkan pola angka dengan apa yang pernah dipelajarinya."
        )

    st.write("")
    col_cta, _ = st.columns([1, 2])
    with col_cta:
        st.button("Coba Skrining Sekarang  →", type="primary", on_click=buka_halaman, args=(HALAMAN[1],))

# =========================================================
# HALAMAN 4 — TENTANG & MONITORING
# =========================================================
else:
    col_tentang, col_monitor = st.columns([1, 1], gap="large")

    with col_tentang:
        section("Tentang Aplikasi")
        st.markdown(
            "**Tujuan pengembangan**: proyek akademik untuk Ujian Akhir Semester (UAS) Praktikum "
            "Kecerdasan Buatan, membangun sistem skrining awal berbasis Machine Learning dari ujung ke ujung.\n\n"
            "**Metode**: model klasifikasi Machine Learning yang dilatih pada data historis.\n\n"
            "**Sumber dataset**: UCI Machine Learning Repository — Heart Disease dataset "
            "(Cleveland, Hungary, Switzerland, VA Long Beach).  \n"
            "[archive.ics.uci.edu/dataset/45/heart+disease](https://archive.ics.uci.edu/dataset/45/heart+disease)\n\n"
            "**Batasan penelitian**:\n"
            "- Data berasal dari fasilitas klinis di luar Indonesia dan tidak dapat dianggap mewakili populasi Indonesia.\n"
            "- Ukuran dataset relatif kecil dan komposisinya tidak seimbang antarkelompok.\n"
            "- Model belum divalidasi secara eksternal menggunakan data lokal yang sah dan berizin.\n\n"
            "**Disclaimer medis**: aplikasi ini adalah prototipe akademik, bukan alat diagnosis, "
            "dan tidak boleh menjadi dasar keputusan klinis secara mandiri."
        )

    with col_monitor:
        section("Monitoring")
        if LOG.exists():
            logs = pd.read_csv(LOG)
            m1, m2 = st.columns(2)
            m1.metric("Prediksi tercatat", len(logs))
            m2.metric("Rata-rata skor", f"{logs.model_probability.mean():.1%}")
            if "predicted_label" in logs:
                st.metric("Proporsi hasil di atas ambang", f"{logs.predicted_label.mean():.0%}")

            drift = []
            for feature in ["age", "trestbps", "chol"]:
                value = psi_numeric(reference[feature], logs[feature])
                interpretation = (
                    "Belum cukup data" if pd.isna(value)
                    else "Perubahan kecil" if value < 0.10
                    else "Perubahan sedang" if value < 0.20
                    else "Perubahan besar — perlu ditinjau"
                )
                drift.append({"feature": feature, "PSI": value, "interpretation": interpretation})

            html('<div class="section-title" style="font-size:1.05rem;margin-top:1.2rem">Pergeseran data input (PSI)</div>')
            drift_tampil = pd.DataFrame(drift).rename(
                columns={"feature": "Variabel", "PSI": "PSI", "interpretation": "Interpretasi"}
            )
            drift_tampil["Variabel"] = drift_tampil["Variabel"].map(LABEL_FITUR).fillna(drift_tampil["Variabel"])
            drift_tampil["PSI"] = drift_tampil["PSI"].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
            st.dataframe(drift_tampil, hide_index=True)
            st.caption("PSI < 0,10 = perubahan kecil · 0,10–0,20 = sedang · > 0,20 = besar. "
                       "Batas PSI merupakan heuristik monitoring, bukan ambang klinis. "
                       "PSI baru dihitung setelah minimal 10 prediksi tercatat.")
            with st.expander("Lihat log prediksi terbaru"):
                st.dataframe(logs.tail(20), hide_index=True)
        else:
            st.info("Belum ada log. Jalankan prediksi demo terlebih dahulu di halaman Skrining & Hasil.")

html(
    '<div class="footer-note">Dataset UCI berasal dari cohort historis di luar Indonesia. '
    'Prototipe akademik — UAS Praktikum Kecerdasan Buatan.</div>'
)
