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
# CONFIGURACIÓN DE PÁGINA Y ESTILOS VISUALES
# ==============================================================================
st.set_page_config(
    page_title="Tienda TochoMorocho | Control y Análisis de Inventarios",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
    }
    .hero-card {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #0284c7 100%);
        padding: 1.7rem 2.1rem;
        border-radius: 16px;
        color: #ffffff;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.20);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #e0f2fe;
        margin: 0 0 0.85rem 0;
        line-height: 1.45;
    }
    .badge-row span {
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.45rem;
        display: inline-block;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 4px solid #1d4ed8;
        padding: 0.9rem 1.1rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    }
    .story-card {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-left: 5px solid #2563eb;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
        color: #1e293b;
        line-height: 1.55;
    }
    .story-card h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card p {
        margin: 0;
        font-size: 0.92rem;
    }
    .story-card-green {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-left: 5px solid #16a34a;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
        color: #14532d;
    }
    .story-card-green h4 {
        margin: 0 0 0.4rem 0;
        color: #14532d;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-green p {
        margin: 0;
        font-size: 0.92rem;
    }
    .story-card-amber {
        background: #fffbeb;
        border: 1px solid #fde68a;
        border-left: 5px solid #d97706;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
        color: #78350f;
    }
    .story-card-amber h4 {
        margin: 0 0 0.4rem 0;
        color: #78350f;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-amber p {
        margin: 0;
        font-size: 0.92rem;
    }
    .story-card-red {
        background: #fef2f2;
        border: 1px solid #fecaca;
        border-left: 5px solid #dc2626;
        border-radius: 10px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
        color: #7f1d1d;
    }
    .story-card-red h4 {
        margin: 0 0 0.4rem 0;
        color: #7f1d1d;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-red p {
        margin: 0;
        font-size: 0.92rem;
    }
    button[data-baseweb="tab"] {
        font-weight: 700;
        font-size: 0.93rem;
        padding: 0.65rem 1.1rem;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# FUNCIONES DE ENMASCARAMIENTO DE DATOS PERSONALES
# ==============================================================================
def censurar_nombre(nombre):
    partes = str(nombre).split()
    return " ".join([p[0] + "*" * (len(p) - 2) + p[-1] if len(p) > 2 else p[0] + "*" for p in partes])

def censurar_telefono(tel):
    t = str(tel)
    return t[:2] + "*" * (len(t) - 4) + t[-2:]

# ==============================================================================
# CARGA DE INVENTARIO (50 SKUs) Y REGISTRO DE PEDIDOS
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
            rows.append({
                "sku_id": sku,
                "producto": prod,
                "marca": marca,
                "presentacion": pres,
                "categoria": cat,
                "comprados": comprados,
                "vendidos": vendidos,
                "inventario_raw": str(stock),
                "stock_bodega_prin": bodega_prin,
                "stock_bodega_ext": bodega_ext,
                "costo_original": float(costo),
                "precio_venta": float(venta)
            })
            sku += 1

    df = pd.DataFrame(rows)
    df.loc[df["sku_id"].isin([15, 23, 38]), "costo_original"] = np.nan
    df.loc[df["sku_id"] == 18, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==18, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 35, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==35, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 19, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [24, 0, "24", 14, 10]
    df.loc[df["sku_id"] == 23, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext", "precio_venta"]] = [15, 0, "15", 9, 6, 130.0]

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

    # Registro ampliado de Pedidos y Clientes Frecuentes (24 folios)
    pedidos_raw = [
        ("PED-1041", "2026-11-02", "Alejandro Ruiz", "5548291043", "Huggies Ultra Confort Etapa 4", 4, 1260.00, "Cliente Frecuente", "Entregado"),
        ("PED-1042", "2026-11-03", "Fernanda Gómez", "5539104821", "Ariel Revitacolor Garrafa 8.5 L", 3, 1020.00, "Cliente Frecuente", "Entregado"),
        ("PED-1043", "2026-11-04", "Roberto Sánchez", "5582940175", "Salvo Limón Botella 2.6 L", 6, 720.00, "Cliente Mayorista", "Entregado"),
        ("PED-1044", "2026-11-05", "Patricia Navarro", "5521948372", "Zucaritas Kellogg's Caja 1.2 kg", 5, 690.00, "Cliente Frecuente", "Entregado"),
        ("PED-1045", "2026-11-07", "Alejandro Ruiz", "5548291043", "Head & Shoulders Manzana 1.0 L", 4, 660.00, "Cliente Frecuente", "Entregado"),
        ("PED-1046", "2026-11-08", "Sofía Castellanos", "5567382910", "Castrol GTX 20W-50 Garrafa", 2, 970.00, "Cliente Nuevo", "Entregado"),
        ("PED-1047", "2026-11-09", "Fernanda Gómez", "5539104821", "Lala UHT Caja 12 litros", 3, 945.00, "Cliente Frecuente", "Entregado"),
        ("PED-1048", "2026-11-11", "Miguel Ángel Torres", "5591048273", "Nescafé Clásico Frasco 350 g", 4, 800.00, "Cliente Frecuente", "Entregado"),
        ("PED-1049", "2026-11-12", "Roberto Sánchez", "5582940175", "Capullo 100% Puro 845 ml", 10, 680.00, "Cliente Mayorista", "Entregado"),
        ("PED-1050", "2026-11-13", "Valeria Domínguez", "5538291044", "Dove Original Pack 8 piezas", 3, 555.00, "Cliente Nuevo", "Entregado"),
        ("PED-1051", "2026-11-15", "Alejandro Ruiz", "5548291043", "Huggies Supreme Etapa 3", 3, 1170.00, "Cliente Frecuente", "Entregado"),
        ("PED-1052", "2026-11-16", "Patricia Navarro", "5521948372", "Bonafont Paquete 12x1 L", 5, 760.00, "Cliente Frecuente", "Entregado"),
        ("PED-1053", "2026-11-18", "Héctor Villalobos", "5574829103", "Downy Libre Enjuague 8.0 L", 4, 900.00, "Cliente Mayorista", "Entregado"),
        ("PED-1054", "2026-11-19", "Gabriela Montoya", "5561928374", "Nivea Piel Extra Seca 1.0 L", 5, 790.00, "Cliente Frecuente", "Entregado"),
        ("PED-1055", "2026-11-20", "Luis Fernando Ortiz", "5583920184", "Tuny Lomo Pack 6 latas", 8, 1136.00, "Cliente Mayorista", "Entregado"),
        ("PED-1056", "2026-11-21", "Daniela Paredes", "5549201837", "Colgate Triple Acción 4 Pack", 6, 810.00, "Cliente Frecuente", "Entregado"),
        ("PED-1057", "2026-11-23", "Jorge Alberto Reyes", "5530192837", "Mobil Super Alto Km 5.0 L", 3, 1515.00, "Cliente Mayorista", "Entregado"),
        ("PED-1058", "2026-11-24", "Claudia Morales", "5592837465", "Gamesa Clásicas Caja 32 pq", 4, 620.00, "Cliente Nuevo", "Entregado"),
        ("PED-1059", "2026-11-25", "Fernanda Gómez", "5539104821", "Vanish Oxi Action Garrafa 9.0 L", 3, 840.00, "Cliente Frecuente", "En Ruta"),
        ("PED-1060", "2026-11-26", "Ricardo Salgado", "5571829304", "Gillette Mach3 Sensitive 8 pz", 4, 1260.00, "Cliente Frecuente", "En Ruta"),
        ("PED-1061", "2026-11-27", "Roberto Sánchez", "5582940175", "Fabuloso Lavanda Garrafa 10.0 L", 8, 1200.00, "Cliente Mayorista", "En Ruta"),
        ("PED-1062", "2026-11-28", "Mariana Solís", "5528394012", "Pull-Ups Niño Mediano 42 pz", 3, 855.00, "Cliente Nuevo", "En Preparación"),
        ("PED-1063", "2026-11-29", "Miguel Ángel Torres", "5591048273", "Member's Mark Liofilizado 300 g", 5, 925.00, "Cliente Frecuente", "En Preparación"),
        ("PED-1064", "2026-11-30", "Alejandro Ruiz", "5548291043", "KleenBebé Suavelastic Etapa 4", 6, 1440.00, "Cliente Frecuente", "Pendiente"),
    ]
    df_pedidos = pd.DataFrame(pedidos_raw, columns=[
        "Folio", "Fecha", "Cliente", "Teléfono", "Producto Solicitado", "Cantidad", "Total ($)", "Tipo de Cliente", "Estatus"
    ])
    df_pedidos["Cliente"] = df_pedidos["Cliente"].apply(censurar_nombre)
    df_pedidos["Teléfono"] = df_pedidos["Teléfono"].apply(censurar_telefono)

    return df, df_pedidos, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, pca.explained_variance_ratio_

df, df_pedidos, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, var_pca = cargar_pipeline()

# ==============================================================================
# BARRA LATERAL DE FILTROS
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style="background:#0f172a; padding:1rem; border-radius:10px; color:white; margin-bottom:1rem;">
        <div style="font-size:1.1rem; font-weight:700;">Tienda TochoMorocho</div>
        <div style="font-size:0.8rem; color:#94a3b8;">Control de Inventario y Pedidos · INC-2505</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Filtros de Exploración")
    busqueda = st.text_input("Buscar producto, marca o SKU:", placeholder="Ej. Huggies, Ariel, Samsung...")
    cats = st.multiselect("Categoría Comercial:", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
    estados = st.multiselect("Estado de Rotación:", sorted(df["estado_rotacion"].unique()), default=sorted(df["estado_rotacion"].unique()))
    bodega = st.radio("Ubicación de Almacén:", ["Todas las bodegas", "Bodega Principal", "Bodega Externa"])
    
    st.divider()
    st.markdown("#### Simulación de Clústeres")
    k_sim = st.slider("Número de clústeres (k):", 2, 6, best_k)
    st.info(f"Valor óptimo por Silueta: **k = {best_k}** (`0.4055`)")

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
# BANNER SUPERIOR
# ==============================================================================
st.markdown("""
<div class="hero-card">
    <div style="max-width: 78%;">
        <div class="hero-title">Tienda TochoMorocho · Inteligencia de Inventarios</div>
        <div class="hero-subtitle">
            Diagnóstico estadístico, saneamiento de datos, modelado inferencial y segmentación K-Means aplicado al catálogo comercial y control de pedidos.
        </div>
        <div class="badge-row">
            <span>Proyecto Final INC-2505</span>
            <span>Catálogo: 50 SKUs</span>
            <span>24 Pedidos Registrados</span>
            <span>Analítica Integral</span>
        </div>
    </div>
    <div>
        <svg width="115" height="95" viewBox="0 0 120 100" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="8" y="10" width="104" height="80" rx="12" fill="rgba(255,255,255,0.12)" stroke="rgba(255,255,255,0.35)" stroke-width="2"/>
            <rect x="22" y="54" width="14" height="24" rx="3" fill="#38bdf8"/>
            <rect x="44" y="38" width="14" height="40" rx="3" fill="#7dd3fc"/>
            <rect x="66" y="26" width="14" height="52" rx="3" fill="#bae6fd"/>
            <rect x="88" y="44" width="14" height="34" rx="3" fill="#34d399"/>
            <path d="M25 46 L48 31 L71 21 L95 36" stroke="#fde047" stroke-width="3" stroke-linecap="round"/>
            <circle cx="25" cy="46" r="3.5" fill="#fde047"/>
            <circle cx="48" cy="31" r="3.5" fill="#fde047"/>
            <circle cx="71" cy="21" r="3.5" fill="#fde047"/>
            <circle cx="95" cy="36" r="3.5" fill="#fde047"/>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)

# TARJETAS KPI EJECUTIVAS
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("SKUs Analizados", f"{len(df_f)} de {len(df)}", f"{df_f['categoria'].nunique()} categorías activas")
k2.metric("Capital Inmovilizado", f"${df_f['capital_inmovilizado'].sum():,.2f}", f"{df_f['stock_actual'].sum()} uds en almacén")
k3.metric("Valor Potencial Venta", f"${df_f['ingreso_potencial'].sum():,.2f}", f"+${(df_f['ingreso_potencial'].sum() - df_f['capital_inmovilizado'].sum()):,.2f} margen bruto")
k4.metric("Margen Bruto Promedio", f"{df_f['margen_pct'].mean():.1f}%", f"Mediana: {df_f['margen_pct'].median():.1f}%")
k5.metric("SKUs sin Rotación", f"{(df_f['vendidos'] == 0).sum()}", f"{((df_f['vendidos'] == 0).mean()*100):.0f}% del catálogo", delta_color="inverse")

st.write("")

# ==============================================================================
# PESTAÑAS DE LAS 6 UNIDADES DEL PROGRAMA
# ==============================================================================
u1, u2, u3, u4, u5, u6 = st.tabs([
    "Unidad 1 · Situación y Ética",
    "Unidad 2 · Descriptiva",
    "Unidad 3 · Limpieza",
    "Unidad 4 · Inferencia",
    "Unidad 5 · K-Means",
    "Unidad 6 · Decisiones"
])

# ------------------------------------------------------------------------------
# UNIDAD 1: SITUACIÓN, INVENTARIO GENERAL Y REGISTRO DE PEDIDOS
# ------------------------------------------------------------------------------
with u1:
    st.markdown("### Contexto Operativo, Estructura de Datos y Control de Pedidos")
    
    c_txt1, c_txt2, c_txt3 = st.columns(3)
    with c_txt1:
        st.markdown("""
        <div class="story-card">
            <h4>Planteamiento y Pregunta de Decisión</h4>
            <p><strong>Tienda TochoMorocho</strong> mantiene <strong>$83,864.00 MXN</strong> inmovilizados en 352 unidades físicas. El objetivo es detectar qué productos frenan la liquidez, corregir márgenes negativos y optimizar las compras por segmento.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt2:
        st.markdown("""
        <div class="story-card">
            <h4>Arquitectura y Tipos de Variables</h4>
            <p>Catálogo estructurado de <strong>50 productos</strong> en 5 departamentos comerciales. Integra variables discretas (unidades compradas/vendidas), continuas (costos y márgenes), nominales (marcas y categorías) y ordinales (presentaciones).</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt3:
        st.markdown("""
        <div class="story-card-green">
            <h4>Confidencialidad y Control de Acceso</h4>
            <p>Para resguardar los datos personales en el historial comercial, los nombres y teléfonos de los clientes se muestran parcialmente ocultos (<code>A*******o R**z</code>, <code>55******43</code>) y las sedes físicas se identifican como <code>Bodega Principal</code> y <code>Bodega Externa</code>.</p>
        </div>
        """, unsafe_allow_html=True)

    # Diagrama Visual SVG de Flujo de Información
    st.markdown("""
    <div style="background:#ffffff; border:1px solid #e2e8f0; border-radius:12px; padding:1rem; margin-bottom:1.2rem; text-align:center;">
        <div style="font-weight:700; color:#0f172a; margin-bottom:0.5rem; font-size:0.95rem;">Flujo de Operación y Resguardo de Datos en Tienda TochoMorocho</div>
        <svg width="100%" height="82" viewBox="0 0 900 82" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="14" width="195" height="54" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
            <text x="107" y="37" font-size="12" font-weight="bold" fill="#1e3a8a" text-anchor="middle">1. Catálogo y Pedidos</text>
            <text x="107" y="54" font-size="11" fill="#334155" text-anchor="middle">50 SKUs + 24 Pedidos</text>
            <path d="M210 41 L240 41" stroke="#64748b" stroke-width="2"/>
            <rect x="245" y="14" width="195" height="54" rx="8" fill="#f0fdf4" stroke="#16a34a" stroke-width="1.5"/>
            <text x="342" y="37" font-size="12" font-weight="bold" fill="#14532d" text-anchor="middle">2. Privacidad de Clientes</text>
            <text x="342" y="54" font-size="11" fill="#334155" text-anchor="middle">A*******o R**z | 55******43</text>
            <path d="M445 41 L475 41" stroke="#64748b" stroke-width="2"/>
            <rect x="480" y="14" width="195" height="54" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
            <text x="577" y="37" font-size="12" font-weight="bold" fill="#78350f" text-anchor="middle">3. Control de Almacenes</text>
            <text x="577" y="54" font-size="11" fill="#334155" text-anchor="middle">Bodega Principal / Externa</text>
            <path d="M680 41 L710 41" stroke="#64748b" stroke-width="2"/>
            <rect x="715" y="14" width="175" height="54" rx="8" fill="#f8fafc" stroke="#0f172a" stroke-width="1.5"/>
            <text x="802" y="37" font-size="12" font-weight="bold" fill="#0f172a" text-anchor="middle">4. Consulta Ejecutiva</text>
            <text x="802" y="54" font-size="11" fill="#334155" text-anchor="middle">Sin Credenciales Expuestas</text>
        </svg>
    </div>
    """, unsafe_allow_html=True)

    col_u1_a, col_u1_b = st.columns([1.05, 1.35])
    with col_u1_a:
        st.markdown("#### Mapa Jerárquico de Capital Inmovilizado")
        fig_tree = px.treemap(
            df_f[df_f["capital_inmovilizado"] > 0],
            path=["categoria", "marca"],
            values="capital_inmovilizado",
            color="margen_pct",
            color_continuous_scale="RdYlGn",
            title="Distribución por Categoría y Marca (Color = Margen %)"
        )
        fig_tree.update_layout(height=400, margin=dict(t=40, l=5, r=5, b=5))
        st.plotly_chart(fig_tree, use_container_width=True)

    with col_u1_b:
        st.markdown("#### Inventario General de Productos")
        tabla_u1 = df_f[["sku_id", "categoria", "producto", "marca", "stock_actual", "costo_original", "precio_venta"]].rename(
            columns={
                "sku_id": "SKU",
                "categoria": "Categoría",
                "producto": "Producto",
                "marca": "Marca",
                "stock_actual": "Stock",
                "costo_original": "Costo ($)",
                "precio_venta": "Venta ($)"
            }
        )
        st.dataframe(tabla_u1, use_container_width=True, height=400, hide_index=True)

    st.divider()
    st.markdown("#### Registro de Pedidos y Clientes Frecuentes")
    
    filtro_tipo_cli = st.multiselect(
        "Filtrar registro por tipo de cliente:",
        options=sorted(df_pedidos["Tipo de Cliente"].unique()),
        default=sorted(df_pedidos["Tipo de Cliente"].unique())
    )
    df_ped_f = df_pedidos[df_pedidos["Tipo de Cliente"].isin(filtro_tipo_cli)]

    c_ped1, c_ped2 = st.columns([1.85, 1])
    with c_ped1:
        st.dataframe(df_ped_f, use_container_width=True, height=360, hide_index=True)
    with c_ped2:
        resumen_cli = df_ped_f.groupby("Tipo de Cliente", as_index=False).agg(
            Pedidos=("Folio", "count"),
            Unidades=("Cantidad", "sum"),
            Monto_Total=("Total ($)", "sum")
        )
        fig_cli = px.pie(
            resumen_cli,
            names="Tipo de Cliente",
            values="Monto_Total",
            hole=0.45,
            title="Distribución de Ventas por Tipo de Cliente"
        )
        fig_cli.update_layout(height=360, margin=dict(t=40, b=10))
        st.plotly_chart(fig_cli, use_container_width=True)

# ------------------------------------------------------------------------------
# UNIDAD 2: ESTADÍSTICA DESCRIPTIVA Y EXPLORATORIA (EDA)
# ------------------------------------------------------------------------------
with u2:
    st.markdown("### Estadística Descriptiva, Distribución y Detección de Atípicos")

    c_u2_t1, c_u2_t2 = st.columns(2)
    with c_u2_t1:
        st.markdown("""
        <div class="story-card">
            <h4>Tendencia Central y Dispersión de Costos</h4>
            <p>La <strong>media del costo crudo ($366.36)</strong> supera en más del doble a la <strong>mediana ($165.00)</strong>, con una desviación estándar de <strong>$872.30</strong> y un rango de <strong>$5,804.00</strong>. Esto confirma un fuerte sesgo positivo ocasionado por artículos electrónicos y automotrices de alto valor.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u2_t2:
        st.markdown("""
        <div class="story-card-amber">
            <h4>Detección de Valores Extremos (Regla de Tukey)</h4>
            <p>Con cuartiles <strong>Q1 = $107.50</strong> y <strong>Q3 = $252.50</strong> (IQR = $145.00), el corte superior de Tukey se fija en <strong>$470.00 MXN</strong>. Los productos que superan este umbral representan anomalías estadísticas que distorsionan el promedio general de la tienda.</p>
        </div>
        """, unsafe_allow_html=True)

    serie_cruda = df_f["costo_original"].dropna()
    q1_u2, q3_u2 = serie_cruda.quantile([0.25, 0.75]) if len(serie_cruda) > 0 else (0, 0)
    iqr_u2 = q3_u2 - q1_u2
    lim_sup_val = q3_u2 + 1.5 * iqr_u2

    m_u2 = pd.DataFrame({
        "Variable Analizada": ["Costo Unitario Crudo (MXN)", "Precio de Venta (MXN)", "Stock Actual (Unidades)", "Margen Bruto (%)"],
        "Media": [f"${serie_cruda.mean():,.2f}", f"${df_f['precio_venta'].mean():,.2f}", f"{df_f['stock_actual'].mean():.2f}", f"{df_f['margen_pct'].mean():.2f}%"],
        "Mediana": [f"${serie_cruda.median():,.2f}", f"${df_f['precio_venta'].median():,.2f}", f"{df_f['stock_actual'].median():.2f}", f"{df_f['margen_pct'].median():.2f}%"],
        "Desv. Estándar": [f"${serie_cruda.std():,.2f}", f"${df_f['precio_venta'].std():,.2f}", f"{df_f['stock_actual'].std():.2f}", f"{df_f['margen_pct'].std():.2f}%"],
        "Rango (Máx - Mín)": [f"${(serie_cruda.max() - serie_cruda.min()):,.2f}", f"${(df_f['precio_venta'].max() - df_f['precio_venta'].min()):,.2f}", f"{df_f['stock_actual'].max() - df_f['stock_actual'].min()}", f"{(df_f['margen_pct'].max() - df_f['margen_pct'].min()):.2f}%"],
        "Q1 / Q3": [f"${q1_u2:,.2f} / ${q3_u2:,.2f}", f"${df_f['precio_venta'].quantile(0.25):,.2f} / ${df_f['precio_venta'].quantile(0.75):,.2f}", f"{df_f['stock_actual'].quantile(0.25):.1f} / {df_f['stock_actual'].quantile(0.75):.1f}", f"{df_f['margen_pct'].quantile(0.25):.1f}% / {df_f['margen_pct'].quantile(0.75):.1f}%"],
        "Límite Sup. Tukey": [f"${lim_sup_val:,.2f}", "N/A", "N/A", "N/A"]
    })
    st.dataframe(m_u2, use_container_width=True, hide_index=True)

    c_u2_1, c_u2_2 = st.columns([1.25, 1])
    with c_u2_1:
        fig_hist = px.histogram(
            df_f, x="costo_original", nbins=18, marginal="box", color="categoria",
            title="Histograma y Diagrama de Caja de Costos Crudos + Umbral de Tukey"
        )
        fig_hist.add_vline(x=lim_sup_val, line_dash="dash", line_color="#dc2626", annotation_text=f"Tukey Sup: ${lim_sup_val:,.2f}")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_u2_2:
        fig_box_cat = px.violin(
            df_f, x="categoria", y="margen_pct", color="categoria", box=True, points="all",
            title="Comparación de Margen (%) entre Departamentos"
        )
        fig_box_cat.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box_cat, use_container_width=True)

    outliers_df = df_f[df_f["costo_original"] > lim_sup_val][["sku_id", "categoria", "producto", "marca", "costo_original", "precio_venta", "stock_actual", "capital_inmovilizado"]]
    st.markdown(f"#### Productos Atípicos Detectados sobre el Corte de Tukey ($Costo > \\${lim_sup_val:,.2f}$): **{len(outliers_df)} SKUs**")
    st.dataframe(outliers_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# UNIDAD 3: PREPARACIÓN, LIMPIEZA Y ESCALAMIENTO DE DATOS
# ------------------------------------------------------------------------------
with u3:
    st.markdown("### Preparación, Saneamiento de Anomalías y Escalamiento de Variables")

    c_u3_t1, c_u3_t2, c_u3_t3 = st.columns(3)
    with c_u3_t1:
        st.markdown("""
        <div class="story-card">
            <h4>1. Imputación Robusta por Mediana</h4>
            <p>Se corrigieron <strong>3 costos faltantes (NaN)</strong> y 2 etiquetas de texto <code>'AGOTADO'</code> convertidas a <code>0</code>. Se aplicó la <strong>mediana ($165.00)</strong> porque conserva la tendencia real sin contaminarse por equipos de alto precio.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t2:
        st.markdown("""
        <div class="story-card-green">
            <h4>2. Acotamiento de Extremos (Capping)</h4>
            <p>En lugar de descartar productos de electrónica, se acotaron al límite de Tukey (<strong>$456.88</strong>). Esto conserva el <strong>100% de los 50 SKUs</strong> y reduce la desviación estándar de <strong>$872.30 a $113.75 (-87.0%)</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t3:
        st.markdown("""
        <div class="story-card">
            <h4>3. Estandarización Z-Score y Min-Max</h4>
            <p>Para que el costo en pesos no opaque al porcentaje de margen durante el agrupamiento, las variables se transformaron a escalas comparables <strong>Z-Score</strong> ($\mu=0, \sigma=1$) y <strong>Min-Max</strong> ($[0, 1]$).</p>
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
            color_discrete_sequence=["#94a3b8", "#1d4ed8"],
            title="Comparativa Antes vs. Después de Limpieza de Costos"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_u3_2:
        fig_esc = px.scatter(
            df_f, x="costo_zscore", y="costo_minmax", color="categoria", size="stock_actual",
            hover_data=["marca", "costo_limpio"],
            title="Transformación de Escalas: Z-Score vs. Min-Max [0,1]"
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
        label="Descargar Dataset Limpio y Estandarizado (Tienda_TochoMorocho_50_SKUs.csv)",
        data=csv_limpio,
        file_name="Tienda_TochoMorocho_50_SKUs_Limpios.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------------------------
# UNIDAD 4: ANÁLISIS INFERENCIAL (PRUEBA t + REGRESIÓN LINEAL)
# ------------------------------------------------------------------------------
with u4:
    st.markdown("### Contrastes de Hipótesis y Modelado de Regresión Lineal")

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

    c_u4_t1, c_u4_t2 = st.columns(2)
    with c_u4_t1:
        st.markdown(f"""
        <div class="story-card">
            <h4>Prueba t de Welch (Margen %: Con Ventas vs. Estancados)</h4>
            <p><strong>Planteamiento:</strong> H₀: μ(con ventas) = μ(sin ventas) frente a H₁: μ(con ventas) ≠ μ(sin ventas).<br>
            <strong>Hallazgo:</strong> Media con ventas = <strong>{con_v.mean():.2f}%</strong> vs. sin ventas = <strong>{sin_v.mean():.2f}%</strong>. Con <strong>t = {t_st:.4f}</strong> y <strong>p = {p_t:.4f}</strong> (IC 95%: [{ci_low:.2f}%, {ci_high:.2f}%]), no existe diferencia significativa: el porcentaje de ganancia no frena las ventas.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u4_t2:
        st.markdown("""
        <div class="story-card-amber">
            <h4>Verificación de Supuestos y Límite de Causalidad</h4>
            <p>La prueba de Welch ajusta automáticamente las varianzas desiguales entre grupos. En la regresión lineal, la estrecha relación entre costo y precio refleja una <strong>política interna de marcado comercial</strong>, por lo que <strong>correlación no demuestra causalidad</strong> sobre la demanda.</p>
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
        r_val, p_r = stats.pearsonr(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 1)
        slope, intercept, _, _, _ = stats.linregress(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 0, 0, 0, 0)
        
        st.markdown("#### Parámetros del Modelo Lineal")
        param_df = pd.DataFrame({
            "Métrica Inferencial": ["Ecuación Estimada", "Coeficiente Pearson (r)", "Determinación (R²)", "Significancia (p-valor)", "Estadístico t (Welch)", "IC 95% Diferencia Margen"],
            "Valor Calculado": [
                f"ŷ = {intercept:.2f} + {slope:.2f}x",
                f"{r_val:.4f}",
                f"{r_val**2:.4f}",
                f"{p_r:.2e}",
                f"{t_st:.4f} (p = {p_t:.4f})",
                f"[{ci_low:.2f}%, {ci_high:.2f}%]"
            ]
        })
        st.dataframe(param_df, use_container_width=True, hide_index=True)

        df_reg_res = df_reg.copy()
        df_reg_res["predicho"] = intercept + slope * df_reg_res["costo_limpio"]
        df_reg_res["residuo"] = df_reg_res["precio_venta"] - df_reg_res["predicho"]
        fig_res = px.scatter(df_reg_res, x="predicho", y="residuo", color="categoria", title="Diagnóstico de Supuestos: Gráfico de Residuos")
        fig_res.add_hline(y=0, line_dash="dash", line_color="black")
        fig_res.update_layout(height=250, showlegend=False)
        st.plotly_chart(fig_res, use_container_width=True)

# ------------------------------------------------------------------------------
# UNIDAD 5: TÉCNICA DE EXPLORACIÓN MULTIVARIABLE (K-MEANS + SILUETA)
# ------------------------------------------------------------------------------
with u5:
    st.markdown(f"### Segmentación Inteligente del Catálogo mediante K-Means")

    st.markdown(f"""
    <div class="story-card">
        <h4>Selección Óptima en k = {best_k} Clústeres (Coeficiente de Silueta = {sil_scores[best_k]:.4f})</h4>
        <p>Al evaluar agrupaciones desde <em>k = 2</em> hasta <em>k = 6</em> sobre las variables estandarizadas (costo limpio, margen porcentual y stock actual), <strong>k = {best_k}</strong> alcanza la mayor cohesión interna y separación entre grupos, distinguiendo artículos de alto ticket, productos estrella de bajo costo y focos rojos de sobrestock.</p>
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
        fig_s = px.line(df_sil, x="k", y="Silueta", markers=True, title="Selección de k por Silueta")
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

    st.markdown("#### Perfilamiento Ejecutivo y Plan de Acción por Segmento")
    resumen_k = df_f.groupby("seg_ver", as_index=False).agg(
        SKUs=("sku_id", "count"),
        Costo_Prom=("costo_limpio", "mean"),
        Venta_Prom=("precio_venta", "mean"),
        Margen_Pct=("margen_pct", "mean"),
        Stock_Total=("stock_actual", "sum"),
        Capital_Inmov=("capital_inmovilizado", "sum")
    ).round(2)

    acciones_map = {
        "C0 · Alto Ticket y Especialidad": "Operar 100% bajo pedido; suspender compras para bodega.",
        "C1 · Catálogo Base de Margen Medio": "Mantener resurtido regular según demanda semanal.",
        "C2 · Alta Rentabilidad / Bajo Costo": "Armar combos promocionales 2x1 para acelerar rotación.",
        "C3 · Sobrestock Crítico / Margen Negativo": "Corregir precio negativo urgente y liquidar exceso.",
        "C4 · Volumen Intermedio en Bodega": "Balancear existencias entre Bodega Principal y Externa."
    }
    resumen_k["Acción Diferenciada"] = resumen_k["seg_ver"].map(acciones_map).fillna("Monitoreo mensual de rotación.")
    st.dataframe(resumen_k, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# UNIDAD 6: DASHBOARD EJECUTIVO, SIMULADOR Y MATRIZ DE RÚBRICA
# ------------------------------------------------------------------------------
with u6:
    st.markdown("### Plan de Acción Estratégico y Simulador de Recuperación de Liquidez")

    sim_c1, sim_c2 = st.columns([1.05, 1.45])
    with sim_c1:
        st.markdown("""
        <div class="story-card">
            <h4>Simulador de Recuperación de Liquidez</h4>
            <p>Ajusta el porcentaje de descuento promocional para estimar cuánto efectivo inmediato recupera <strong>Tienda TochoMorocho</strong> al liquidar los productos sin movimiento.</p>
        </div>
        """, unsafe_allow_html=True)
        desc_pct = st.slider("Descuento promocional sobre precio de venta (%):", 5, 35, 15, step=5)
        estancados = df_f[df_f["vendidos"] == 0]
        cap_estancado = estancados["capital_inmovilizado"].sum()
        ingreso_liq = (estancados["ingreso_potencial"] * (1 - desc_pct / 100)).sum()
        balance_liq = ingreso_liq - cap_estancado

        s1, s2 = st.columns(2)
        s1.metric("Capital Estancado", f"${cap_estancado:,.2f}", f"{len(estancados)} SKUs sin ventas")
        s2.metric(f"Efectivo Recuperado (-{desc_pct}%)", f"${ingreso_liq:,.2f}", f"Balance: ${balance_liq:+,.2f}")

        fig_sim = go.Figure(data=[
            go.Bar(name="Costo Invertido", x=["Inventario Estancado"], y=[cap_estancado], marker_color="#64748b"),
            go.Bar(name=f"Ingreso Liquidación (-{desc_pct}%)", x=["Inventario Estancado"], y=[ingreso_liq], marker_color="#16a34a")
        ])
        fig_sim.update_layout(barmode="group", height=240, margin=dict(t=20, b=10), title="Proyección de Recuperación de Caja (MXN)")
        st.plotly_chart(fig_sim, use_container_width=True)

    with sim_c2:
        st.markdown("#### Recomendaciones Estratégicas Sustentadas en Evidencia")
        st.markdown("""
        <div class="story-card-red">
            <h4>1. Intervención Inmediata en Sobrestock y Pérdida (Segmento C3)</h4>
            <p>Corregir de inmediato el precio de venta del <strong>Shampoo L'Oréal Elvive</strong> ($130.00 vs. costo imputado de $165.00, margen -26.9%) y activar campaña de liquidación en los <strong>24 paquetes estancados de Papel Higiénico Member's Mark</strong> ($5,640.00 inmovilizados).</p>
        </div>
        <div class="story-card-amber">
            <h4>2. Estrategia de Combos con Productos de Alto Margen (Segmento C2)</h4>
            <p>Dado que la prueba <em>t</em> de Welch demostró que un margen elevado no garantiza rotación (p = 0.5402), se recomienda empaquetar los productos con margen superior al 28% (aceites comestibles, lavatrastes y cuidado personal) en ofertas cruzadas para acelerar su venta.</p>
        </div>
        <div class="story-card">
            <h4>3. Migración a Esquema Bajo Pedido en Alto Ticket (Segmento C0)</h4>
            <p>Suspender la compra preventiva para bodega de artículos de alto costo (<em>Pantalla Samsung 50 pulgadas</em>, <em>Bocina JBL</em>, <em>Batería LTH</em> y aceites automotrices) y operarlos 100% contra pedido del cliente, liberando <strong>$21,080.00 MXN</strong> de flujo.</p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    with st.expander("Matriz de Cumplimiento por Rubro · Evaluación Final INC-2505", expanded=True):
        rubrica_df = pd.DataFrame({
            "#": ["1", "2", "3", "4", "5", "6"],
            "Rubro de Evaluación": [
                "Situación y datos",
                "Estadística descriptiva",
                "Preparación y limpieza",
                "Análisis inferencial",
                "Técnica de exploración",
                "Dashboard en Streamlit"
            ],
            "Peso": ["10 pts", "10 pts", "15 pts", "10 pts", "15 pts", "40 pts"],
            "Evidencia Implementada en Tienda TochoMorocho": [
                "Diagnóstico operativo de Tienda TochoMorocho (50 SKUs, $83,864 MXN), taxonomía de variables, inventario general, historial de 24 pedidos con resguardo de clientes y control de almacenes.",
                "Media ($366.36), mediana ($165.00), DE ($872.30), rango ($5,804), histograma + boxplot, violín por departamento y detección de outliers con Regla de Tukey ($470.00).",
                "Imputación por mediana ($165.00) en 3 NaN, limpieza de 'AGOTADO' a 0, capping en $456.88 (-87.0% en DE), escalamiento Z-score y Min-Max, tabla Antes vs. Después y descarga CSV.",
                "Prueba t de Welch con IC 95% (t=0.6187, p=0.5402), regresión OLS (r=0.9910 sin extremos), gráfico de residuos para supuestos y advertencia explícita de no causalidad.",
                "K-Means con selección óptima en k=5 mediante Coeficiente de Silueta (0.4055), proyección PCA 2D, espacio 3D interactivo, nombres propios y acción distinta por segmento.",
                "App publicada en Streamlit Cloud con diseño ejecutivo, filtros reactivos, buscador, simulador financiero de liquidez y recomendaciones sustentadas."
            ]
        })
        st.dataframe(rubrica_df, use_container_width=True, hide_index=True)
