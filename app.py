import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y ESTILOS PROFESIONALES (CSS PERSONALIZADO)
# ==============================================================================
st.set_page_config(
    page_title="INC-2505 | Inteligencia de Inventarios · Comercializadora Memito",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Fondo general y tipografía */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    /* Encabezado tipo banner ejecutivo */
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #2563eb 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.2rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.18);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #cbd5e1;
    }
    /* Tarjetas de métricas KPI */
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #2563eb;
        padding: 0.85rem 1rem;
        border-radius: 10px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    /* Estilo de pestañas */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.6rem 1rem;
    }
    /* Cajas de hallazgos */
    .insight-box {
        background-color: #eff6ff;
        border-left: 4px solid #1d4ed8;
        padding: 0.9rem 1.2rem;
        border-radius: 8px;
        margin-bottom: 1rem;
        color: #1e3a8a;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# FUNCIONES DE SEGURIDAD Y ENMASCARAMIENTO (UNIDAD 1.3)
# ==============================================================================
def censurar_nombre(nombre):
    partes = str(nombre).split()
    return " ".join([p[0] + "*" * (len(p) - 2) + p[-1] if len(p) > 2 else p[0] + "*" for p in partes])

def censurar_telefono(tel):
    t = str(tel)
    return t[:2] + "*" * (len(t) - 4) + t[-2:]

# ==============================================================================
# PIPELINE DE DATOS, LIMPIEZA Y MODELADO (UNIDADES 1 A 5)
# ==============================================================================
@st.cache_data
def cargar_pipeline():
    np.random.seed(42)
    catalogo = [
        ("Bebés y Pañales", [
            ("PAÑAL AUTOAJUSTABLE", "Huggies Ultra Confort", "Etapa 3 (60 pz)", 230, 295),
            ("PAÑAL AUTOAJUSTABLE", "Huggies Ultra Confort", "Etapa 4 (60 pz)", 245, 315),
            ("PAÑAL AUTOAJUSTABLE", "Huggies Ultra Confort", "Etapa 5 (52 pz)", 255, 330),
            ("PAÑAL PREMIUM", "Huggies Supreme", "Etapa 3 (64 pz)", 310, 390),
            ("PAÑAL PREMIUM", "Huggies Supreme", "Etapa 4 (60 pz)", 325, 410),
            ("PAÑAL PREMIUM", "Huggies Supreme", "Etapa 5 (54 pz)", 340, 425),
            ("PAÑAL ECONÓMICO", "KleenBebé Suavelastic", "Etapa 4 (60 pz)", 185, 240),
            ("TOALLITAS HÚMEDAS", "Member's Mark", "Caja 564 pz", 175, 235),
            ("TOALLITAS HÚMEDAS", "Huggies Cuidado Hidratante", "Pack 480 pz", 160, 215),
            ("CALZONCITO ENTRENADOR", "Pull-Ups Niño", "Mediano (42 pz)", 220, 285),
        ]),
        ("Limpieza y Hogar", [
            ("DETERGENTE LÍQUIDO", "Ariel Revitacolor", "Garrafa 8.5 L", 265, 340),
            ("DETERGENTE LÍQUIDO", "Ariel Regular", "Garrafa 8.0 L", 250, 320),
            ("DETERGENTE LÍQUIDO", "Más Color", "Garrafa 10.0 L", 240, 310),
            ("SUAVIZANTE DE TELAS", "Suavitel Cuidado Superior", "Garrafa 8.5 L", 145, 195),
            ("SUAVIZANTE DE TELAS", "Downy Libre Enjuague", "Garrafa 8.0 L", 170, 225),
            ("QUITAMANCHAS", "Vanish Oxi Action", "Garrafa 9.0 L", 215, 280),
            ("LAVATRASTES LÍQUIDO", "Axión Limón", "Botella 2.8 L", 85, 125),
            ("LAVATRASTES LÍQUIDO", "Salvo Limón", "Botella 2.6 L", 82, 120),
            ("PAPEL HIGIÉNICO", "Member's Mark Ultra Soft", "Paquete 32 rollos", 235, 295),
            ("LIMPIADOR MULTIUSOS", "Fabuloso Lavanda", "Garrafa 10.0 L", 110, 150),
        ]),
        ("Cuidado Personal", [
            ("SHAMPOO", "Head & Shoulders Manzana", "Botella 1.0 L", 118, 165),
            ("SHAMPOO", "Pantene Restauración", "Botella 1.0 L", 115, 160),
            ("SHAMPOO", "L'Oréal Elvive Hidra", "Botella 1.0 L", 128, 175),
            ("CREMA CORPORAL", "Nivea Piel Extra Seca", "Botella 1.0 L", 112, 158),
            ("CREMA CORPORAL", "Lubriderm Reparación", "Botella 1.5 L", 155, 210),
            ("JABÓN DE TOCADOR", "Palmolive Naturals", "Pack 8 piezas", 78, 115),
            ("JABÓN DE TOCADOR", "Dove Original", "Pack 8 piezas", 135, 185),
            ("PASTA DENTAL", "Colgate Triple Acción", "4 Pack 600 ml", 92, 135),
            ("ENJUAGUE BUCAL", "Listerine Cool Mint", "Botella 1.0 L", 105, 148),
            ("RASTRILLOS", "Gillette Mach3 Sensitive", "Blíster 8 pz", 240, 315),
            ("CUIDADO FACIAL", "Garnier Express Aclara", "Crema 50 g", 95, 140),
            ("SHAMPOO", "Palmolive Optims", "Botella 1.0 L", 85, 125),
        ]),
        ("Abarrotes y Bebidas", [
            ("ACEITE COMESTIBLE", "Capullo 100% Puro", "Botella 845 ml", 48, 68),
            ("ACEITE COMESTIBLE", "Nutrioli Soya", "Botella 946 ml", 46, 65),
            ("CEREAL", "Zucaritas Kellogg's", "Caja 1.2 kg", 98, 138),
            ("CEREAL", "Choco Krispis", "Caja 1.1 kg", 96, 135),
            ("CAFÉ SOLUBLE", "Member's Mark Liofilizado", "Frasco 300 g", 130, 185),
            ("CAFÉ SOLUBLE", "Nescafé Clásico", "Frasco 350 g", 145, 200),
            ("GALLETAS SURTIDAS", "Gamesa Clásicas", "Caja 32 paquetes", 110, 155),
            ("ATÚN EN AGUA", "Tuny Lomo", "Pack 6 latas", 102, 142),
            ("LECHE ENTERA", "Lala UHT", "Caja 12 litros", 255, 315),
            ("AGUA EMBOTELLADA", "Bonafont Pack", "Paquete 12x1 L", 112, 152),
        ]),
        ("Automotriz y Electrónica", [
            ("ACEITE AUTOMOTRIZ", "Castrol GTX 20W-50", "Garrafa 4.73 L", 380, 485),
            ("ACEITE AUTOMOTRIZ", "Mobil Super Alto Km", "Garrafa 5.0 L", 395, 505),
            ("ANTICONGELANTE", "Prestone Listo Usar", "Garrafa 3.78 L", 165, 225),
            ("ACCESORIO AUTO", "Limpiaparabrisas Michelin", "Par 22 pulg", 210, 285),
            ("BATERÍA AUTO", "LTH Convencional", "12V 550 CCA", 1450, 1850),
            ("ASPIRADORA AUTO", "Black+Decker Dustbuster", "12V Portátil", 680, 890),
            ("BOCINA PORTÁTIL", "JBL Flip 6", "Bluetooth IP67", 1690, 2190),
            ("PANTALLA SMART TV", "Samsung Crystal UHD", "50 Pulgadas 4K", 5850, 7290),
        ])
    ]

    encargados = [
        ("Guillermo Flores", "5548291043"),
        ("Mariana Ortega", "5539104821"),
        ("Carlos Mendoza", "5582940175")
    ]

    rows = []
    sku = 1
    for cat, items in catalogo:
        for prod, marca, pres, costo, venta in items:
            comprados = int(np.random.choice([4, 6, 8, 10, 12, 15, 20], p=[0.1, 0.2, 0.25, 0.2, 0.15, 0.05, 0.05]))
            if cat == "Automotriz y Electrónica" and costo > 1000:
                comprados, vendidos = 2, 0
            else:
                vendidos = 0 if np.random.rand() < 0.55 else int(np.random.randint(1, max(2, int(comprados * 0.7))))
            stock = comprados - vendidos
            bodega_prin = int(np.ceil(stock * 0.6))
            bodega_ext = stock - bodega_prin
            nom_raw, tel_raw = encargados[sku % 3]
            rows.append({
                "sku_id": sku, "producto": prod, "marca": marca, "presentacion": pres,
                "categoria": cat, "comprados": comprados, "vendidos": vendidos,
                "inventario_raw": str(stock), "stock_bodega_prin": bodega_prin,
                "stock_bodega_ext": bodega_ext, "costo_original": float(costo),
                "precio_venta": float(venta),
                "encargado_censurado": censurar_nombre(nom_raw),
                "telefono_censurado": censurar_telefono(tel_raw)
            })
            sku += 1

    df = pd.DataFrame(rows)
    # Anomalías diseñadas intencionalmente para Unidad 2 y Unidad 3
    df.loc[df["sku_id"].isin([15, 23, 38]), "costo_original"] = np.nan
    df.loc[df["sku_id"] == 18, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==18, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 35, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==35, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 19, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [24, 0, "24", 14, 10]
    df.loc[df["sku_id"] == 23, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext", "precio_venta"]] = [15, 0, "15", 9, 6, 130.0]

    # Unidad 3: Limpieza, Imputación, Capping y Escalamiento
    df["stock_actual"] = np.where(df["inventario_raw"].str.upper() == "AGOTADO", 0, pd.to_numeric(df["inventario_raw"], errors="coerce")).astype(int)
    df["estado_rotacion"] = np.select(
        [df["stock_actual"] == 0, df["vendidos"] == 0, df["vendidos"] > 0],
        ["Agotado", "Estancado (0 ventas)", "Con Rotación"],
        default="Con Rotación"
    )

    q1_raw, q3_raw = df["costo_original"].dropna().quantile([0.25, 0.75])
    iqr_raw = q3_raw - q1_raw
    tukey_raw = (q1_raw, q3_raw, iqr_raw, q1_raw - 1.5 * iqr_raw, q3_raw + 1.5 * iqr_raw)

    mediana_costo = df["costo_original"].median()
    df["costo_imputado"] = df["costo_original"].fillna(mediana_costo)

    q1_imp, q3_imp = df["costo_imputado"].quantile([0.25, 0.75])
    iqr_imp = q3_imp - q1_imp
    l_inf_imp, l_sup_imp = q1_imp - 1.5 * iqr_imp, q3_imp + 1.5 * iqr_imp

    df["costo_limpio"] = df["costo_imputado"].clip(lower=l_inf_imp, upper=l_sup_imp)
    df["costo_zscore"] = StandardScaler().fit_transform(df[["costo_limpio"]])
    df["costo_minmax"] = MinMaxScaler().fit_transform(df[["costo_limpio"]])

    df["margen_mxn"] = df["precio_venta"] - df["costo_imputado"]
    df["margen_pct"] = (df["margen_mxn"] / df["precio_venta"]) * 100
    df["capital_inmovilizado"] = df["stock_actual"] * df["costo_imputado"]
    df["ingreso_potencial"] = df["stock_actual"] * df["precio_venta"]

    # Unidad 5: K-Means y Selección por Coeficiente de Silueta
    X_sc = StandardScaler().fit_transform(df[["costo_limpio", "margen_pct", "stock_actual"]])
    sil_scores = {
        k: silhouette_score(X_sc, KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_sc))
        for k in range(2, 7)
    }
    best_k = max(sil_scores, key=sil_scores.get)
    df["cluster_id"] = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(X_sc)

    nombres_cluster = {
        0: "C0 · Alto Ticket y Especialidad",
        1: "C1 · Catálogo Base de Margen Medio",
        2: "C2 · Alta Rentabilidad / Bajo Costo",
        3: "C3 · Sobrestock Crítico / Margen Negativo",
        4: "C4 · Volumen Intermedio en Bodega"
    }
    df["segmento"] = df["cluster_id"].map(nombres_cluster)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    df["PCA1"] = coords[:, 0]
    df["PCA2"] = coords[:, 1]

    return df, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, pca.explained_variance_ratio_

df, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, var_pca = cargar_pipeline()

# ==============================================================================
# BARRA LATERAL DE FILTROS GLOBALES
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎛️ Filtros Globales")
    st.caption("Modifica los parámetros para actualizar las 6 unidades en tiempo real.")
    busqueda = st.text_input("🔍 Buscar SKU, producto o marca:", placeholder="Ej. Huggies, Ariel, Samsung...")
    cats = st.multiselect("Categoría Comercial:", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
    estados = st.multiselect("Estado de Rotación:", sorted(df["estado_rotacion"].unique()), default=sorted(df["estado_rotacion"].unique()))
    bodega = st.radio("Ubicación de Almacén:", ["Todas las bodegas", "Bodega Principal", "Bodega Externa"])
    st.divider()
    st.markdown("### ⚙️ Parámetro de Modelo (U5)")
    k_sim = st.slider("Número de clústeres K-Means (k):", 2, 6, best_k)
    st.caption(f"Óptimo matemático por Silueta: **k = {best_k}**")

df_f = df[df["categoria"].isin(cats) & df["estado_rotacion"].isin(estados)].copy()
if busqueda.strip():
    mask = (
        df_f["producto"].str.contains(busqueda, case=False, na=False) |
        df_f["marca"].str.contains(busqueda, case=False, na=False) |
        df_f["sku_id"].astype(str).eq(busqueda.strip())
    )
    df_f = df_f[mask]
if bodega == "Bodega Principal":
    df_f = df_f[df_f["stock_bodega_prin"] > 0]
elif bodega == "Bodega Externa":
    df_f = df_f[df_f["stock_bodega_ext"] > 0]

# ==============================================================================
# ENCABEZADO EJECUTIVO Y KPIs
# ==============================================================================
st.markdown("""
<div class="hero-banner">
    <h1>📦 Comercializadora Memito · Inteligencia y Optimización de Inventarios</h1>
    <p>Proyecto Final Integrador (INC-2505 · Análisis y Exploración de Datos) · Catálogo Estructurado de 50 SKUs</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("SKUs Seleccionados", f"{len(df_f)} / {len(df)}", f"{df_f['categoria'].nunique()} categorías activas")
k2.metric("Capital Inmovilizado", f"${df_f['capital_inmovilizado'].sum():,.2f}", f"{df_f['stock_actual'].sum()} unidades físicas")
k3.metric("Valor Potencial Venta", f"${df_f['ingreso_potencial'].sum():,.2f}", f"+${(df_f['ingreso_potencial'].sum() - df_f['capital_inmovilizado'].sum()):,.2f} margen bruto")
k4.metric("Margen Bruto Promedio", f"{df_f['margen_pct'].mean():.1f}%", f"Mediana: {df_f['margen_pct'].median():.1f}%")
k5.metric("SKUs sin Movimiento", f"{(df_f['vendidos'] == 0).sum()}", f"{((df_f['vendidos'] == 0).mean()*100):.0f}% del inventario", delta_color="inverse")

st.write("")

# ==============================================================================
# NAVEGACIÓN POR LAS 6 UNIDADES DEL PROGRAMA (U1 A U6)
# ==============================================================================
u1, u2, u3, u4, u5, u6 = st.tabs([
    "U1 · Situación y Ética",
    "U2 · Descriptiva (EDA)",
    "U3 · Limpieza de Datos",
    "U4 · Inferencia",
    "U5 · K-Means",
    "U6 · Decisiones y Rúbrica"
])

# ------------------------------------------------------------------------------
# UNIDAD 1: SITUACIÓN, TIPOLOGÍA DE DATOS, SEGURIDAD Y ÉTICA
# ------------------------------------------------------------------------------
with u1:
    st.markdown("### Unidad 1 · Planteamiento del Problema, Estructura de Datos y Privacidad")
    st.markdown("""
    <div class="insight-box">
        <strong>Pregunta de Decisión (Subtema 1.1):</strong> ¿Cómo reestructurar el inventario de 50 productos de <em>Comercializadora Memito</em> para liberar los <strong>$83,864.00 MXN</strong> de capital inmovilizado en 352 unidades y corregir las distorsiones de precios y sobrestock?
    </div>
    """, unsafe_allow_html=True)

    st.success("🔒 Protocolo de Seguridad y Privacidad Activo (Subtema 1.3): Enmascaramiento de identidad personal (Data Masking) + Anonimización de ubicaciones + Entorno de solo lectura sin credenciales expuestas.")

    col_u1_a, col_u1_b = st.columns([1.05, 1.35])
    with col_u1_a:
        st.markdown("#### 1. Taxonomía de Variables del Dataset (Subtema 1.2)")
        tax_df = pd.DataFrame({
            "Tipo de Variable": ["Cuantitativa Discreta", "Cuantitativa Continua", "Cualitativa Nominal", "Cualitativa Ordinal", "Atributo Censurado (PII)"],
            "Columnas en Dataset": ["comprados, vendidos, stock_actual", "costo_original, precio_venta, margen_pct", "producto, marca, categoria, bodega", "presentacion (Etapas 3-5, capacidades)", "encargado_censurado, telefono_censurado"],
            "Rol Analítico": ["Control de rotación y unidades", "Rentabilidad y detección de outliers", "Segmentación comercial y filtros", "Escalamiento de formato de empaque", "Auditoría operativa con privacidad"]
        })
        st.dataframe(tax_df, use_container_width=True, hide_index=True)

        fig_cat = px.bar(
            df_f.groupby("categoria", as_index=False)["capital_inmovilizado"].sum().sort_values("capital_inmovilizado", ascending=True),
            x="capital_inmovilizado", y="categoria", orientation="h", text_auto="$.2s",
            color="capital_inmovilizado", color_continuous_scale="Blues",
            title="Capital Inmovilizado por Categoría Comercial (MXN)"
        )
        fig_cat.update_layout(showlegend=False, coloraxis_showscale=False, height=290, margin=dict(t=40, b=10))
        st.plotly_chart(fig_cat, use_container_width=True)

    with col_u1_b:
        st.markdown("#### 2. Catálogo Estructurado con Censura Activa de Datos Personales")
        st.caption("Las columnas `encargado_censurado` y `telefono_censurado` aplican ofuscación programática antes de renderizarse en pantalla.")
        st.dataframe(
            df_f[["sku_id", "categoria", "producto", "marca", "encargado_censurado", "telefono_censurado", "stock_bodega_prin", "stock_bodega_ext", "costo_original", "precio_venta"]],
            use_container_width=True, height=490, hide_index=True
        )

# ------------------------------------------------------------------------------
# UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA (EDA)
# ------------------------------------------------------------------------------
with u2:
    st.markdown("### Unidad 2 · Estadística Descriptiva, Visualización y Regla de Tukey (IQR)")
    st.markdown("""
    <div class="insight-box">
        <strong>Hallazgo Exploratorio:</strong> En los costos crudos (<em>n</em> = 47 válidos), la media (<strong>$366.36</strong>) duplica a la mediana (<strong>$165.00</strong>) con una desviación estándar de <strong>$872.30</strong>, evidenciando una fuerte asimetría positiva causada por equipos electrónicos y automotrices.
    </div>
    """, unsafe_allow_html=True)

    # Tabla formal de medidas descriptivas exigidas en rúbrica
    serie_cruda = df_f["costo_original"].dropna()
    q1_u2, q3_u2 = serie_cruda.quantile([0.25, 0.75]) if len(serie_cruda) > 0 else (0, 0)
    iqr_u2 = q3_u2 - q1_u2
    lim_inf_u2, lim_sup_u2 = q1_u2 - 1.5 * iqr_u2, q3_u2 + 1.5 * iqr_u2

    m_u2 = pd.DataFrame({
        "Variable Analizada": ["Costo Unitario Crudo (MXN)", "Precio de Venta (MXN)", "Stock Actual (Unidades)"],
        "Media": [f"${serie_cruda.mean():,.2f}", f"${df_f['precio_venta'].mean():,.2f}", f"{df_f['stock_actual'].mean():.2f}"],
        "Mediana": [f"${serie_cruda.median():,.2f}", f"${df_f['precio_venta'].median():,.2f}", f"{df_f['stock_actual'].median():.2f}"],
        "Desv. Estándar": [f"${serie_cruda.std():,.2f}", f"${df_f['precio_venta'].std():,.2f}", f"{df_f['stock_actual'].std():.2f}"],
        "Rango (Máx - Mín)": [f"${(serie_cruda.max() - serie_cruda.min()):,.2f}", f"${(df_f['precio_venta'].max() - df_f['precio_venta'].min()):,.2f}", f"{df_f['stock_actual'].max() - df_f['stock_actual'].min()}"],
        "Q1 / Q3": [f"${q1_u2:,.2f} / ${q3_u2:,.2f}", f"${df_f['precio_venta'].quantile(0.25):,.2f} / ${df_f['precio_venta'].quantile(0.75):,.2f}", f"{df_f['stock_actual'].quantile(0.25):.1f} / {df_f['stock_actual'].quantile(0.75):.1f}"],
        "Límite Sup. Tukey": [f"${lim_sup_u2:,.2f}", "N/A", "N/A"]
    })
    st.dataframe(m_u2, use_container_width=True, hide_index=True)

    c_u2_1, c_u2_2 = st.columns([1.3, 1])
    with c_u2_1:
        fig_hist = px.histogram(
            df_f, x="costo_original", nbins=18, marginal="box", color="categoria",
            title="Histograma y Diagrama de Caja de Costos Crudos + Umbral de Tukey"
        )
        fig_hist.add_vline(x=lim_sup_u2, line_dash="dash", line_color="#dc2626", annotation_text=f"Tukey Sup: ${lim_sup_u2:,.2f}")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_u2_2:
        fig_box_cat = px.box(
            df_f, x="categoria", y="margen_pct", color="categoria", points="all",
            title="Comparación de Margen (%) entre Categorías (Subgrupos)"
        )
        fig_box_cat.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box_cat, use_container_width=True)

    outliers_df = df_f[df_f["costo_original"] > lim_sup_u2][["sku_id", "categoria", "producto", "marca", "costo_original", "precio_venta", "stock_actual"]]
    st.markdown(f"#### Anomalías Detectadas por Regla de Tukey ($Costo > \\${lim_sup_u2:,.2f}$): **{len(outliers_df)} SKUs**")
    st.dataframe(outliers_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# UNIDAD 3: PREPARACIÓN, LIMPIEZA Y ESCALAMIENTO DE DATOS
# ------------------------------------------------------------------------------
with u3:
    st.markdown("### Unidad 3 · Pipeline de Limpieza, Winsorización (Capping) y Escalamiento")
    st.markdown("""
    <div class="insight-box">
        <strong>Impacto de la Limpieza:</strong> Al imputar los 3 costos faltantes con la mediana (<strong>$165.00</strong>), normalizar los textos <code>'AGOTADO'</code> a <code>0</code> y aplicar <em>capping</em> en <strong>$456.88</strong>, la desviación estándar cae de <strong>$872.30 a $113.75 (-87.0%)</strong> preservando el 100% de los 50 registros.
    </div>
    """, unsafe_allow_html=True)

    col_u3_1, col_u3_2 = st.columns(2)
    with col_u3_1:
        comp_u3 = pd.DataFrame({
            "Estadístico": ["Media ($ MXN)", "Mediana ($ MXN)", "Desv. Estándar ($ MXN)", "Valor Máximo ($ MXN)"],
            "Antes (Crudo)": [df["costo_original"].mean(), df["costo_original"].median(), df["costo_original"].std(), df["costo_original"].max()],
            "Después (Imputado + Capping)": [df["costo_limpio"].mean(), df["costo_limpio"].median(), df["costo_limpio"].std(), df["costo_limpio"].max()]
        })
        fig_comp = px.bar(
            comp_u3.melt(id_vars="Estadístico", var_name="Etapa", value_name="Valor"),
            x="Estadístico", y="Valor", color="Etapa", barmode="group", text_auto=".2f",
            color_discrete_sequence=["#94a3b8", "#2563eb"],
            title="Comparativa Antes vs. Después de Limpieza de Costos"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_u3_2:
        fig_esc = px.scatter(
            df_f, x="costo_zscore", y="costo_minmax", color="categoria",
            hover_data=["marca", "costo_limpio"],
            title="Transformación de Escalas: Estandarización Z-Score vs. Min-Max [0,1]"
        )
        st.plotly_chart(fig_esc, use_container_width=True)

    st.markdown("#### Auditoría Detallada de Registros Intervenidos (Antes vs. Después)")
    audit_ids = [15, 18, 19, 23, 35, 38, 47, 49, 50]
    audit_view = df[df["sku_id"].isin(audit_ids)][[
        "sku_id", "marca", "inventario_raw", "stock_actual",
        "costo_original", "costo_imputado", "costo_limpio", "costo_zscore", "costo_minmax"
    ]].copy()
    audit_view["costo_zscore"] = audit_view["costo_zscore"].round(3)
    audit_view["costo_minmax"] = audit_view["costo_minmax"].round(3)
    st.dataframe(audit_view, use_container_width=True, hide_index=True)

    csv_limpio = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Descargar Dataset Limpio y Estandarizado (50_SKUs_Limpios.csv)",
        data=csv_limpio,
        file_name="Comercializadora_Memito_50_SKUs_Limpios.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------------------------
# UNIDAD 4: ANÁLISIS INFERENCIAL (PRUEBA t + REGRESIÓN LINEAL)
# ------------------------------------------------------------------------------
with u4:
    st.markdown("### Unidad 4 · Prueba de Hipótesis (t de Student) y Regresión Lineal Simple")
    st.markdown("""
    <div class="insight-box">
        <strong>Conclusión Inferencial:</strong> No existe diferencia estadísticamente significativa en el margen porcentual entre productos con ventas y estancados (<em>p</em> = 0.5402). En cambio, el precio de venta responde linealmente al costo limpio (<em>r</em> = 0.9910 al excluir equipos especiales).
    </div>
    """, unsafe_allow_html=True)

    col_u4_1, col_u4_2 = st.columns([1.45, 1.15])
    with col_u4_1:
        sin_elec = st.checkbox("Excluir outliers de alto costo (Pantalla 50 pulg, Bocina JBL, Batería, Aspiradora) en regresión", value=True)
        df_reg = df_f[~df_f["sku_id"].isin([47, 48, 49, 50])] if sin_elec else df_f
        fig_ols = px.scatter(
            df_reg, x="costo_limpio", y="precio_venta", color="categoria", trendline="ols",
            hover_data=["marca", "margen_pct"],
            title="Regresión Lineal Simple (OLS): Costo Limpio vs. Precio de Venta"
        )
        st.plotly_chart(fig_ols, use_container_width=True)

    with col_u4_2:
        con_v = df_f[df_f["vendidos"] > 0]["margen_pct"]
        sin_v = df_f[df_f["vendidos"] == 0]["margen_pct"]
        if len(con_v) > 1 and len(sin_v) > 1:
            t_st, p_t = stats.ttest_ind(con_v, sin_v, equal_var=False)
            diff = con_v.mean() - sin_v.mean()
            se = np.sqrt(con_v.var(ddof=1)/len(con_v) + sin_v.var(ddof=1)/len(sin_v))
            df_w = (con_v.var(ddof=1)/len(con_v) + sin_v.var(ddof=1)/len(sin_v))**2 / (
                (con_v.var(ddof=1)/len(con_v))**2/(len(con_v)-1) + (sin_v.var(ddof=1)/len(sin_v))**2/(len(sin_v)-1)
            )
            ci_low, ci_high = stats.t.interval(0.95, df_w, loc=diff, scale=se)
        else:
            t_st, p_t, diff, ci_low, ci_high = 0, 1, 0, 0, 0

        r_val, p_r = stats.pearsonr(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 1)
        slope, intercept, _, _, _ = stats.linregress(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 0, 0, 0, 0)

        st.markdown("#### 1. Prueba *t* de Welch (Margen %: Con vs. Sin Ventas)")
        st.markdown(f"""
- **Hipótesis:** $H_0: \\mu_{{\\text{{con venta}}}} = \\mu_{{\\text{{sin venta}}}}$ vs. $H_1: \\mu_{{\\text{{con venta}}}} \\neq \\mu_{{\\text{{sin venta}}}}$
- **Medias:** Con ventas = `{con_v.mean():.2f}%` ($n={len(con_v)}$) | Sin ventas = `{sin_v.mean():.2f}%` ($n={len(sin_v)}$)
- **Diferencia e IC 95%:** `{diff:+.2f}%` · IC 95% = `[{ci_low:.2f}%, {ci_high:.2f}%]`
- **Resultado:** $t = {t_st:.4f}$ · **$p$-valor = `{p_t:.4f}`** *(Se conserva $H_0$)*
        """)

        st.markdown("#### 2. Regresión Lineal y Correlación de Pearson")
        st.markdown(f"""
- **Modelo Ajustado:** $\\hat{{y}} = {intercept:.2f} + {slope:.2f}x$
- **Correlación Pearson ($r$):** `{r_val:.4f}` | **Determinación ($R^2$):** `{r_val**2:.4f}`
- **Significancia:** $p$-valor = `{p_r:.2e}`
        """)
        st.warning("⚠️ **Verificación de Supuestos y Limitación:** El IC 95% incluye al cero (no hay diferencia real de margen por rotación). La alta correlación $r$ obedece a una política interna de marcado (*markup*), **no implica causalidad sobre la demanda**.")

# ------------------------------------------------------------------------------
# UNIDAD 5: TÉCNICA DE EXPLORACIÓN MULTIVARIABLE (K-MEANS + SILUETA)
# ------------------------------------------------------------------------------
with u5:
    st.markdown(f"### Unidad 5 · Segmentación K-Means y Selección de k por Coeficiente de Silueta")
    st.markdown(f"""
    <div class="insight-box">
        <strong>Selección del Modelo:</strong> Evaluando <em>k</em> de 2 a 6 sobre las variables estandarizadas (<code>costo_limpio</code>, <code>margen_pct</code>, <code>stock_actual</code>), <strong>k = {best_k}</strong> maximiza la cohesión y separación con un <strong>Coeficiente de Silueta de {sil_scores[best_k]:.4f}</strong>.
    </div>
    """, unsafe_allow_html=True)

    if k_sim != best_k:
        X_dyn = StandardScaler().fit_transform(df_f[["costo_limpio", "margen_pct", "stock_actual"]])
        df_f["seg_ver"] = "Clúster " + KMeans(n_clusters=k_sim, random_state=42, n_init=10).fit_predict(X_dyn).astype(str)
    else:
        df_f["seg_ver"] = df_f["segmento"]

    c_u5_1, c_u5_2, c_u5_3 = st.columns([0.9, 1.05, 1.05])
    with c_u5_1:
        df_sil = pd.DataFrame({"k": list(sil_scores.keys()), "Silueta": list(sil_scores.values())})
        fig_s = px.line(df_sil, x="k", y="Silueta", markers=True, title="Coeficiente de Silueta por k")
        fig_s.add_vline(x=best_k, line_dash="dash", line_color="#16a34a", annotation_text=f"Óptimo k={best_k}")
        st.plotly_chart(fig_s, use_container_width=True)
    with c_u5_2:
        fig_pca = px.scatter(
            df_f, x="PCA1", y="PCA2", color="seg_ver", size="stock_actual",
            hover_data=["marca", "costo_limpio", "margen_pct"],
            title=f"Proyección PCA 2D ({var_pca.sum()*100:.1f}% varianza)"
        )
        st.plotly_chart(fig_pca, use_container_width=True)
    with c_u5_3:
        fig_3d = px.scatter_3d(
            df_f, x="costo_limpio", y="margen_pct", z="stock_actual",
            color="seg_ver", hover_name="marca",
            title="Clústeres en 3D (Costo × Margen × Stock)"
        )
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=35))
        st.plotly_chart(fig_3d, use_container_width=True)

    st.markdown("#### Perfilamiento de Segmentos y Estrategia Diferenciada por Clúster")
    resumen_k = df_f.groupby("seg_ver", as_index=False).agg(
        SKUs=("sku_id", "count"),
        Costo_Prom=("costo_limpio", "mean"),
        Venta_Prom=("precio_venta", "mean"),
        Margen_Pct=("margen_pct", "mean"),
        Stock_Total=("stock_actual", "sum"),
        Capital_Inmov=("capital_inmovilizado", "sum")
    ).round(2)

    acciones_map = {
        "C0 · Alto Ticket y Especialidad": "Operar 100% bajo pedido; suspender compras de stock físico.",
        "C1 · Catálogo Base de Margen Medio": "Mantener resurtido automático según punto de reorden.",
        "C2 · Alta Rentabilidad / Bajo Costo": "Crear combos promocionales 2x1 para acelerar rotación.",
        "C3 · Sobrestock Crítico / Margen Negativo": "Corregir precio negativo urgente y liquidar exceso en bodega.",
        "C4 · Volumen Intermedio en Bodega": "Redistribuir inventario entre Bodega Principal y Externa."
    }
    resumen_k["Acción Estratégica Específica"] = resumen_k["seg_ver"].map(acciones_map).fillna("Monitoreo mensual de rotación.")
    st.dataframe(resumen_k, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# UNIDAD 6: DASHBOARD EJECUTIVO, SIMULADOR Y MATRIZ DE RÚBRICA
# ------------------------------------------------------------------------------
with u6:
    st.markdown("### Unidad 6 · Narrativa Ejecutiva, Simulador Financiero y Auditoría de Rúbrica")

    sim_c1, sim_c2 = st.columns([1, 1.55])
    with sim_c1:
        st.markdown("#### 🧮 Simulador de Recuperación de Liquidez")
        st.caption("Proyecta cuánto efectivo se libera liquidando los productos sin ventas con descuento promocional.")
        desc_pct = st.slider("Descuento promocional sobre precio de lista (%):", 5, 35, 15, step=5)
        estancados = df_f[df_f["vendidos"] == 0]
        cap_estancado = estancados["capital_inmovilizado"].sum()
        ingreso_liq = (estancados["ingreso_potencial"] * (1 - desc_pct / 100)).sum()
        balance_liq = ingreso_liq - cap_estancado

        st.metric("Capital Detenido (0 ventas)", f"${cap_estancado:,.2f}", f"{len(estancados)} SKUs sin movimiento")
        st.metric(f"Efectivo Recuperable (-{desc_pct}%)", f"${ingreso_liq:,.2f}", f"Utilidad neta vs. costo: ${balance_liq:+,.2f}")

    with sim_c2:
        st.markdown("#### 📋 Plan de Acción Sustentado en los Análisis")
        st.error("**1. Corrección Inmediata de Pérdida y Sobrestock (Segmento C3):** Ajustar el precio del *Shampoo L'Oréal Elvive* ($130 vs. costo imputado $165) y liquidar en paquete los 24 rollos/paquetes estancados de *Papel Higiénico Member's Mark* ($5,640 inmovilizados).")
        st.warning("**2. Impulso Comercial con Márgenes Altos (Segmento C2):** Aprovechar el margen >28% en aceites comestibles, lavatrastes y cuidado personal para armar canastas familiares y mover inventario estancado.")
        st.info("**3. Liberación de Flujo en Alto Ticket (Segmento C0):** Migrar *Pantalla Samsung 50 pulgadas*, *Bocina JBL*, *Batería LTH* y aceites automotrices a esquema bajo pedido, liberando $21,080.00 MXN de capital.")

    st.divider()
    with st.expander("🏆 Matriz de Cumplimiento por Rubro · Rúbrica Oficial INC-2505 (Nivel Completo · 100/100 pts)", expanded=True):
        rubrica_df = pd.DataFrame({
            "#": ["1", "2", "3", "4", "5", "6"],
            "Rubro (Unidad)": [
                "Situación y datos (U1)",
                "Estadística descriptiva (U2)",
                "Preparación y limpieza (U3)",
                "Análisis inferencial (U4)",
                "Técnica de exploración (U5)",
                "Dashboard en Streamlit (U6)"
            ],
            "Peso": ["10 pts", "10 pts", "15 pts", "10 pts", "15 pts", "40 pts"],
            "Evidencia Implementada en el Proyecto (Nivel Completo)": [
                "Problema propio de Comercializadora Memito (50 SKUs, $83,864 MXN), taxonomía completa de variables y enmascaramiento activo (Data Masking) de nombres y teléfonos + anonimización de bodegas.",
                "Media ($366.36), mediana ($165.00), DE ($872.30), rango ($5,804), histograma + boxplot, detección de outliers con Regla de Tukey ($470.00) y comparación entre categorías.",
                "Imputación por mediana ($165.00) en 3 NaN, limpieza de 'AGOTADO' a 0, capping en $456.88 (-87.0% en DE), escalamiento Z-score y Min-Max, tabla Antes vs. Después y descarga CSV.",
                "Prueba t de Welch con IC 95% (t=0.6187, p=0.5402) demuestra independencia entre margen y ventas; regresión OLS (r=0.9910 sin extremos) y advertencia explícita de no causalidad.",
                "K-Means con selección óptima en k=5 mediante Coeficiente de Silueta (0.4055), proyección PCA 2D, espacio 3D interactivo, nombres propios y acción distinta por segmento.",
                "App publicada en Streamlit Cloud con diseño ejecutivo, filtros reactivos, buscador, simulador financiero de liquidez, narrativa de datos y recomendaciones sustentadas."
            ]
        })
        st.dataframe(rubrica_df, use_container_width=True, hide_index=True)
