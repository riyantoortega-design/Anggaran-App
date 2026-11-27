import streamlit as st
import pandas as pd
import pickle
import altair as alt
import Orange

st.title("Dashboard Analitik DJPb")

# Sidebar Filter
st.sidebar.header("Menu Filter")
opsi = st.sidebar.selectbox("Pilih Model:", ["Klasifikasi", "Regresi"])

data = pd.read_csv("data/02_realisasi_anggaran_klasifikasi.csv")

tab_prediksi, tab_visualisasi = st.tabs(["Menu Prediksi", "Visualisasi"])
with tab_prediksi:
    st.header("Prediksi Realisasi 95%")
    st.markdown("Masukkan data input berikut dan klik tombol untuk melihat hasil prediksi.")

    col1, col2 = st.columns(2)
    with col1:
        jumlah_spm = st.number_input(
            "Jumlah SPM",
            min_value=1,
            max_value=200,
            value=10,
            step=1,
            format="%d",
        )
        revisi_dipa = st.number_input(
            "Revisi DIPA",
            min_value=0,
            max_value=5,
            value=1,
            step=1,
            format="%d",
        )
        deviasi_rpd_persen = st.number_input(
            "Deviasi RPD (%)",
            min_value=0.00,
            max_value=30.00,
            value=5.50,
            format="%.2f",
        )
    with col2:
        skor_ikpa = st.number_input(
            "Skor IKPA",
            min_value=70.00,
            max_value=100.00,
            value=85.00,
            format="%.2f",
        )
        tipe_satker = st.selectbox(
            "Tipe Satker",
            ["Dekonsentrasi", "Kantor Daerah", "Kantor Pusat", "Tugas Pembantuan"],
        )

    if st.button("OK", type="primary", use_container_width=True):
        tipe_values = [
            "Dekonsentrasi",
            "Kantor Daerah",
            "Kantor Pusat",
            "Tugas Pembantuan",
        ]
        tipe_features = []
        for value in tipe_values:
            category_share = (data["tipe_satker"] == value).mean()
            encoded_value = float(tipe_satker == value)
            category_std = (category_share * (1 - category_share)) ** 0.5
            tipe_features.append(
                (encoded_value - category_share) / category_std
            )

        continuous_columns = [
            "jumlah_spm",
            "revisi_dipa",
            "deviasi_rpd_persen",
            "skor_ikpa",
        ]
        raw_values = [
            jumlah_spm,
            revisi_dipa,
            deviasi_rpd_persen,
            skor_ikpa,
        ]
        standardized_values = [
            (value - data[column].mean()) / data[column].std(ddof=0)
            for value, column in zip(raw_values, continuous_columns)
        ]
        input_features = standardized_values + tipe_features

        with open("models/Best_model.pkcls", "rb") as model_file:
            model = pickle.load(model_file)

        probabilities = model.skl_model.predict_proba([input_features])[0]
        class_labels = model.domain.class_var.values
        predicted_class = model.skl_model.predict([input_features])[0]
        predicted_label = class_labels[
            model.skl_model.classes_.tolist().index(predicted_class)
        ]
        predicted_probability = probabilities[
            model.skl_model.classes_.tolist().index(predicted_class)
        ]

        st.success(
            f"Hasil prediksi: {predicted_label} "
            f"(keyakinan {predicted_probability:.1%})"
        )
        input_summary = pd.DataFrame(
            [
                {
                    "Jumlah SPM": jumlah_spm,
                    "Revisi DIPA": revisi_dipa,
                    "Deviasi RPD (%)": deviasi_rpd_persen,
                    "Skor IKPA": skor_ikpa,
                    "Tipe Satker": tipe_satker,
                }
            ]
        )
        st.dataframe(input_summary, hide_index=True, use_container_width=True)
with tab_visualisasi:
    st.header("Visualisasi Bubble Plot")
    st.markdown(
        "Grafik bubble menunjukkan skor IKPA terhadap deviasi RPD, dengan warna berdasarkan kolom `realisasi_tercapai_95persen`."
    )

    chart = (
        alt.Chart(data)
        .mark_circle(opacity=0.7, size=100)
        .encode(
            x=alt.X(
                "skor_ikpa",
                title="Skor IKPA",
                scale=alt.Scale(domain=[70, 100]),
            ),
            y=alt.Y("deviasi_rpd_persen", title="Deviasi RPD (%)"),
            color=alt.Color(
                "realisasi_tercapai_95persen:N",
                title="Realisasi Tercapai 95%",
                scale=alt.Scale(range=["red", "yellow"]),
            ),
            tooltip=[
                "kode_satker",
                "tipe_satker",
                "skor_ikpa",
                "deviasi_rpd_persen",
                "realisasi_tercapai_95persen",
            ],
        )
        .properties(width=900, height=550)
        .interactive()
    )
    st.altair_chart(chart, width=900)

    st.subheader("Distribusi Seluruh Skor IKPA")
    histogram = (
        alt.Chart(data)
        .mark_bar(color="blue")
        .encode(
            x=alt.X(
                "skor_ikpa:Q",
                bin=alt.Bin(maxbins=20),
                title="Skor IKPA",
            ),
            y=alt.Y("count():Q", title="Jumlah"),
            tooltip=[alt.Tooltip("count():Q", title="Jumlah")],
        )
        .properties(width=900, height=350)
    )
    st.altair_chart(histogram, width=900)

    st.subheader("Sebaran Rata-rata IKPA per Provinsi")
    st.caption("Warna menunjukkan rata-rata skor IKPA; ukuran titik menunjukkan jumlah satker.")

    province_coordinates = {
        "Aceh": (4.6951, 96.7494),
        "Sumatera Utara": (2.1154, 99.5451),
        "Sumatera Barat": (-0.7399, 100.8000),
        "Riau": (0.2933, 101.7068),
        "Kepulauan Riau": (3.9457, 108.1429),
        "Jambi": (-1.4852, 102.4381),
        "Sumatera Selatan": (-3.3194, 103.9144),
        "Kepulauan Bangka Belitung": (-2.7411, 106.4406),
        "Bengkulu": (-3.5778, 102.3464),
        "Lampung": (-4.5586, 105.4068),
        "DKI Jakarta": (-6.2088, 106.8456),
        "Banten": (-6.4058, 106.0640),
        "Jawa Barat": (-6.9034, 107.5731),
        "Jawa Tengah": (-7.1510, 110.1403),
        "DI Yogyakarta": (-7.7956, 110.3695),
        "Jawa Timur": (-7.5361, 112.2384),
        "Bali": (-8.4095, 115.1889),
        "Nusa Tenggara Barat": (-8.6529, 117.3616),
        "Nusa Tenggara Timur": (-8.6574, 121.0794),
        "Kalimantan Barat": (-0.2788, 111.4753),
        "Kalimantan Tengah": (-1.6815, 113.3824),
        "Kalimantan Selatan": (-3.0926, 115.2838),
        "Kalimantan Timur": (0.5387, 116.4194),
        "Kalimantan Utara": (3.0731, 116.0413),
        "Sulawesi Utara": (0.6247, 123.9750),
        "Gorontalo": (0.6999, 122.4467),
        "Sulawesi Tengah": (-1.4300, 121.4456),
        "Sulawesi Barat": (-2.8441, 119.2321),
        "Sulawesi Selatan": (-3.6688, 119.9741),
        "Sulawesi Tenggara": (-4.1449, 122.1746),
        "Maluku": (-3.2385, 130.1453),
        "Maluku Utara": (1.5709, 127.8088),
        "Papua": (-4.2699, 138.0804),
        "Papua Barat": (-1.3361, 133.1747),
        "Papua Barat Daya": (-1.4000, 132.5000),
        "Papua Tengah": (-3.9000, 136.4000),
        "Papua Pegunungan": (-4.1000, 139.5000),
        "Papua Selatan": (-6.5000, 139.5000),
    }

    map_data = (
        data.groupby("provinsi", as_index=False)
        .agg(
            rata_rata_ikpa=("skor_ikpa", "mean"),
            jumlah_satker=("kode_satker", "count"),
        )
    )
    map_data["latitude"] = map_data["provinsi"].map(
        lambda province: province_coordinates.get(province, (None, None))[0]
    )
    map_data["longitude"] = map_data["provinsi"].map(
        lambda province: province_coordinates.get(province, (None, None))[1]
    )
    unmapped_provinces = map_data.loc[map_data["latitude"].isna(), "provinsi"]
    if not unmapped_provinces.empty:
        st.warning(
            "Koordinat belum tersedia untuk: "
            + ", ".join(sorted(unmapped_provinces.tolist()))
        )

    map_points = map_data.dropna(subset=["latitude", "longitude"]).copy()
    if not map_points.empty:
        score_range = (
            map_points["rata_rata_ikpa"].max()
            - map_points["rata_rata_ikpa"].min()
        )
        score_position = (
            (map_points["rata_rata_ikpa"] - map_points["rata_rata_ikpa"].min())
            / score_range
            if score_range
            else pd.Series(0.5, index=map_points.index)
        )
        map_points["warna"] = score_position.map(
            lambda value: f"#{int(255 * (1 - value)):02x}{int(190 * value):02x}00"
        )
        st.map(
            map_points,
            latitude="latitude",
            longitude="longitude",
            color="warna",
            size="jumlah_satker",
        )

    st.subheader("Daftar Rata-rata IKPA per Provinsi")
    province_summary = (
        map_data[["provinsi", "rata_rata_ikpa", "jumlah_satker"]]
        .sort_values("rata_rata_ikpa", ascending=False)
        .rename(
            columns={
                "provinsi": "Provinsi",
                "rata_rata_ikpa": "Rata-rata IKPA",
                "jumlah_satker": "Jumlah Satker",
            }
        )
        .round({"Rata-rata IKPA": 2})
    )
    st.dataframe(province_summary, hide_index=True, use_container_width=True)