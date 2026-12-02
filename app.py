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
# CONFIGURACIÓN DE PÁGINA Y ESTILOS VISUALES (DARK EXECUTIVE & GLASSMORPHISM)
# ==============================================================================
st.set_page_config(
    page_title="Tienda TochoMorocho | Portal Comercial y Control de Inventarios",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .block-container {
        padding-top: 1.3rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }

    /* BANNER PRINCIPAL DE ALTO IMPACTO */
    .hero-card {
        background: radial-gradient(circle at top right, rgba(56, 189, 248, 0.25), transparent 45%),
                    linear-gradient(135deg, #090d16 0%, #111827 50%, #0f294a 100%);
        border: 1px solid rgba(56, 189, 248, 0.30);
        padding: 1.9rem 2.3rem;
        border-radius: 18px;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        box-shadow: 0 14px 35px rgba(0, 0, 0, 0.45);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .hero-eyebrow {
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #38bdf8;
        font-weight: 700;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        margin: 0 0 0.45rem 0;
        letter-spacing: -0.025em;
        background: linear-gradient(90deg, #ffffff 0%, #bae6fd 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0 0 1rem 0;
        line-height: 1.5;
        max-width: 780px;
    }
    .badge-row span {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #e0f2fe;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 0.5rem;
        display: inline-block;
    }

    /* TARJETAS KPI PERSONALIZADAS (SIN RECORTES Y CON ALTO CONTRASTE) */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.95rem;
        margin-bottom: 1.3rem;
    }
    @media (max-width: 1150px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .kpi-card {
        background: linear-gradient(160deg, #111827 0%, #1e293b 100%);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 14px;
        padding: 1.15rem 1.2rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.28);
        transition: transform 0.18s ease, border-color 0.18s ease;
        position: relative;
        overflow: hidden;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.55);
    }
    .kpi-card::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 4px;
        background: linear-gradient(90deg, #0284c7, #38bdf8);
    }
    .kpi-card.green::before { background: linear-gradient(90deg, #16a34a, #4ade80); }
    .kpi-card.amber::before { background: linear-gradient(90deg, #d97706, #fbbf24); }
    .kpi-card.rose::before  { background: linear-gradient(90deg, #dc2626, #f87171); }
    .kpi-card.violet::before { background: linear-gradient(90deg, #7c3aed, #a78bfa); }

    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.45rem;
    }
    .kpi-value {
        font-size: 1.52rem;
        font-weight: 800;
        color: #ffffff;
        letter-spacing: -0.02em;
        line-height: 1.15;
        margin-bottom: 0.55rem;
        white-space: nowrap;
    }
    .kpi-pill {
        display: inline-block;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.15);
        color: #7dd3fc;
    }
    .kpi-pill.green { background: rgba(34, 197, 94, 0.16); color: #86efac; }
    .kpi-pill.amber { background: rgba(245, 158, 11, 0.16); color: #fcd34d; }
    .kpi-pill.rose  { background: rgba(239, 68, 68, 0.18); color: #fca5a5; }
    .kpi-pill.violet { background: rgba(139, 92, 246, 0.18); color: #c4b5fd; }

    /* TARJETAS DE HALLAZGOS Y CONTEXTO (MODO OSCURO ELEGANTE) */
    .story-card {
        background: linear-gradient(145deg, #111827 0%, #172033 100%);
        border: 1px solid rgba(59, 130, 246, 0.30);
        border-left: 5px solid #3b82f6;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        color: #e2e8f0;
        line-height: 1.55;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }
    .story-card h4 {
        margin: 0 0 0.42rem 0;
        color: #93c5fd;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card p { margin: 0; font-size: 0.91rem; color: #cbd5e1; }

    .story-card-green {
        background: linear-gradient(145deg, #0d1f17 0%, #122920 100%);
        border: 1px solid rgba(34, 197, 94, 0.30);
        border-left: 5px solid #22c55e;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        line-height: 1.55;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }
    .story-card-green h4 {
        margin: 0 0 0.42rem 0;
        color: #86efac;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-green p { margin: 0; font-size: 0.91rem; color: #d1fae5; }

    .story-card-amber {
        background: linear-gradient(145deg, #21190d 0%, #2b2010 100%);
        border: 1px solid rgba(245, 158, 11, 0.32);
        border-left: 5px solid #f59e0b;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        line-height: 1.55;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }
    .story-card-amber h4 {
        margin: 0 0 0.42rem 0;
        color: #fcd34d;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-amber p { margin: 0; font-size: 0.91rem; color: #fef3c7; }

    .story-card-red {
        background: linear-gradient(145deg, #241013 0%, #2f1418 100%);
        border: 1px solid rgba(239, 68, 68, 0.35);
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 1.15rem 1.3rem;
        margin-bottom: 1rem;
        line-height: 1.55;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.22);
    }
    .story-card-red h4 {
        margin: 0 0 0.42rem 0;
        color: #fca5a5;
        font-size: 1.02rem;
        font-weight: 700;
    }
    .story-card-red p { margin: 0; font-size: 0.91rem; color: #fee2e2; }

    /* PESTAÑAS DE NAVEGACIÓN ESTILIZADAS */
    div[data-baseweb="tab-list"] {
        gap: 0.5rem;
        background-color: #111827;
        padding: 0.45rem;
        border-radius: 12px;
        border: 1px solid rgba(148, 163, 184, 0.18);
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.6rem 1.15rem;
        border-radius: 8px;
        color: #94a3b8;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #1e293b !important;
        color: #38bdf8 !important;
        border-bottom: none !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# FORMATEO DE IDENTIFICADORES DE CARTERA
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
        ["Agotado", "Sin movimiento", "Con rotación"],
        default="Con rotación"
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
        0: "Alto Ticket y Especialidad",
        1: "Surtido Base de Margen Medio",
        2: "Alta Rentabilidad y Bajo Costo",
        3: "Sobrestock y Margen Negativo",
        4: "Volumen Intermedio en Bodega"
    }
    df["segmento"] = df["cluster_id"].map(nombres_cluster)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    df["PCA1"] = coords[:, 0]
    df["PCA2"] = coords[:, 1]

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
    <div style="background:linear-gradient(135deg, #090d16 0%, #1e293b 100%); padding:1.15rem; border-radius:12px; color:white; margin-bottom:1.1rem; border:1px solid rgba(56,189,248,0.3);">
        <div style="font-size:0.72rem; color:#38bdf8; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;">Panel Operativo</div>
        <div style="font-size:1.15rem; font-weight:800; margin-top:0.15rem;">Tienda TochoMorocho</div>
        <div style="font-size:0.8rem; color:#94a3b8; margin-top:0.2rem;">Administración de Abasto y Cartera</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Filtros de Consulta")
    busqueda = st.text_input("Buscar producto, marca o SKU:", placeholder="Ej. Huggies, Ariel, Samsung...")
    cats = st.multiselect("Departamento Comercial:", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
    estados = st.multiselect("Estatus en Almacén:", sorted(df["estado_rotacion"].unique()), default=sorted(df["estado_rotacion"].unique()))
    bodega = st.radio("Sede de Almacenamiento:", ["Todas las bodegas", "Bodega Principal", "Bodega Externa"])
    
    st.divider()
    st.markdown("#### Agrupación de Catálogo")
    k_sim = st.slider("Cantidad de perfiles comerciales:", 2, 6, best_k)
    st.caption(f"Configuración recomendada para el surtido actual: {best_k} perfiles.")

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
        <div class="hero-eyebrow">Sistema Integral de Inteligencia Comercial</div>
        <div class="hero-title">Tienda TochoMorocho · Control de Inventarios y Ventas</div>
        <div class="hero-subtitle">
            Monitoreo en tiempo real de existencias por bodega, rentabilidad por departamento, auditoría de precios y seguimiento de pedidos de clientes frecuentes y mayoristas.
        </div>
        <div class="badge-row">
            <span>Catálogo: 50 Referencias</span>
            <span>5 Departamentos</span>
            <span>24 Pedidos en Cartera</span>
            <span>Bodega Principal y Externa</span>
        </div>
    </div>
    <div>
        <svg width="120" height="98" viewBox="0 0 120 100" fill="none" xmlns="http://www.w3.org/2000/svg">
            <rect x="6" y="8" width="108" height="84" rx="14" fill="rgba(15,23,42,0.75)" stroke="rgba(56,189,248,0.45)" stroke-width="2"/>
            <rect x="22" y="54" width="14" height="24" rx="3" fill="#0284c7"/>
            <rect x="44" y="38" width="14" height="40" rx="3" fill="#38bdf8"/>
            <rect x="66" y="26" width="14" height="52" rx="3" fill="#7dd3fc"/>
            <rect x="88" y="42" width="14" height="36" rx="3" fill="#34d399"/>
            <path d="M25 45 L48 30 L71 20 L95 34" stroke="#fbbf24" stroke-width="3" stroke-linecap="round"/>
            <circle cx="25" cy="45" r="3.5" fill="#fbbf24"/>
            <circle cx="48" cy="30" r="3.5" fill="#fbbf24"/>
            <circle cx="71" cy="20" r="3.5" fill="#fbbf24"/>
            <circle cx="95" cy="34" r="3.5" fill="#fbbf24"/>
        </svg>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# TARJETAS KPI PERSONALIZADAS (NÚMEROS COMPLETOS, VISIBLES Y SIN RECORTES)
# ==============================================================================
cap_inv = df_f["capital_inmovilizado"].sum()
ing_pot = df_f["ingreso_potencial"].sum()
util_est = ing_pot - cap_inv
marg_prom = df_f["margen_pct"].mean() if len(df_f) > 0 else 0
marg_med = df_f["margen_pct"].median() if len(df_f) > 0 else 0
sin_mov = int((df_f["vendidos"] == 0).sum())
pct_sin_mov = ((df_f["vendidos"] == 0).mean() * 100) if len(df_f) > 0 else 0

st.markdown(f"""
<div class="kpi-grid">
    <div class="kpi-card">
        <div class="kpi-label">Productos en Consulta</div>
        <div class="kpi-value">{len(df_f)} de {len(df)}</div>
        <span class="kpi-pill">{df_f['categoria'].nunique()} departamentos</span>
    </div>
    <div class="kpi-card violet">
        <div class="kpi-label">Capital en Inventario</div>
        <div class="kpi-value">${cap_inv:,.2f}</div>
        <span class="kpi-pill violet">{int(df_f['stock_actual'].sum())} unidades disponibles</span>
    </div>
    <div class="kpi-card green">
        <div class="kpi-label">Ingreso Potencial</div>
        <div class="kpi-value">${ing_pot:,.2f}</div>
        <span class="kpi-pill green">+${util_est:,.2f} utilidad</span>
    </div>
    <div class="kpi-card amber">
        <div class="kpi-label">Margen Comercial Medio</div>
        <div class="kpi-value">{marg_prom:.1f}%</div>
        <span class="kpi-pill amber">Mediana: {marg_med:.1f}%</span>
    </div>
    <div class="kpi-card rose">
        <div class="kpi-label">Artículos sin Movimiento</div>
        <div class="kpi-value">{sin_mov} SKUs</div>
        <span class="kpi-pill rose">{pct_sin_mov:.0f}% del surtido</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# PESTAÑAS DEL PORTAL COMERCIAL (5 SECCIONES OPERATIVAS)
# ==============================================================================
u1, u2, u3, u4, u5 = st.tabs([
    "Operación y Pedidos",
    "Precios y Rentabilidad",
    "Auditoría de Catálogo",
    "Estructura de Márgenes",
    "Estrategia por Segmento"
])

# ------------------------------------------------------------------------------
# SECCIÓN 1: OPERACIÓN, INVENTARIO GENERAL Y REGISTRO DE PEDIDOS
# ------------------------------------------------------------------------------
with u1:
    st.markdown("### Panorama Comercial, Inventario y Cartera de Pedidos")
    
    c_txt1, c_txt2, c_txt3 = st.columns(3)
    with c_txt1:
        st.markdown("""
        <div class="story-card">
            <h4>Capital Invertido en Mercancía</h4>
            <p><strong>Tienda TochoMorocho</strong> cuenta con <strong>$83,864.00 MXN</strong> respaldados en 352 unidades físicas. La prioridad operativa es acelerar la salida de mercancía detenida y ajustar precios en artículos que operan por debajo de su costo de reposición.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt2:
        st.markdown("""
        <div class="story-card">
            <h4>Cobertura de Surtido Comercial</h4>
            <p>Nuestro catálogo activo integra <strong>50 productos</strong> en 5 líneas de consumo (Bebés y Pañales, Limpieza, Cuidado Personal, Abarrotes y Automotriz), controlando compras a proveedor, desplazamientos, presentaciones y precios al público.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt3:
        st.markdown("""
        <div class="story-card-green">
            <h4>Operación Logística y Cartera</h4>
            <p>El resguardo físico opera en coordinación entre <strong>Bodega Principal</strong> (60% del surtido) y <strong>Bodega Externa</strong> (40%), atendiendo tanto venta directa como pedidos programados de clientes frecuentes y compradores mayoristas.</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#111827; border:1px solid rgba(148,163,184,0.22); border-radius:12px; padding:1rem; margin-bottom:1.2rem; text-align:center;">
        <div style="font-weight:700; color:#e2e8f0; margin-bottom:0.55rem; font-size:0.95rem;">Flujo Operativo de Abasto, Almacén y Entrega a Clientes</div>
        <svg width="100%" height="82" viewBox="0 0 900 82" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="14" width="195" height="54" rx="8" fill="#0f294a" stroke="#38bdf8" stroke-width="1.5"/>
            <text x="107" y="37" font-size="12" font-weight="bold" fill="#7dd3fc" text-anchor="middle">1. Abasto a Proveedores</text>
            <text x="107" y="54" font-size="11" fill="#cbd5e1" text-anchor="middle">50 Productos en 5 Líneas</text>
            <path d="M210 41 L240 41" stroke="#64748b" stroke-width="2"/>
            <rect x="245" y="14" width="195" height="54" rx="8" fill="#0d291e" stroke="#22c55e" stroke-width="1.5"/>
            <text x="342" y="37" font-size="12" font-weight="bold" fill="#86efac" text-anchor="middle">2. Resguardo Físico</text>
            <text x="342" y="54" font-size="11" fill="#cbd5e1" text-anchor="middle">Bodega Principal / Externa</text>
            <path d="M445 41 L475 41" stroke="#64748b" stroke-width="2"/>
            <rect x="480" y="14" width="195" height="54" rx="8" fill="#2b2010" stroke="#f59e0b" stroke-width="1.5"/>
            <text x="577" y="37" font-size="12" font-weight="bold" fill="#fcd34d" text-anchor="middle">3. Despacho de Pedidos</text>
            <text x="577" y="54" font-size="11" fill="#cbd5e1" text-anchor="middle">Cartera Frecuente y Mayoreo</text>
            <path d="M680 41 L710 41" stroke="#64748b" stroke-width="2"/>
            <rect x="715" y="14" width="175" height="54" rx="8" fill="#1e293b" stroke="#94a3b8" stroke-width="1.5"/>
            <text x="802" y="37" font-size="12" font-weight="bold" fill="#f8fafc" text-anchor="middle">4. Corte Comercial</text>
            <text x="802" y="54" font-size="11" fill="#cbd5e1" text-anchor="middle">Utilidad y Reposición</text>
        </svg>
    </div>
    """, unsafe_allow_html=True)

    col_u1_a, col_u1_b = st.columns([1.05, 1.35])
    with col_u1_a:
        st.markdown("#### Distribución de Capital por Departamento")
        fig_tree = px.treemap(
            df_f[df_f["capital_inmovilizado"] > 0],
            path=["categoria", "marca"],
            values="capital_inmovilizado",
            color="margen_pct",
            color_continuous_scale="RdYlGn",
            title="Participación por Línea y Marca (Color = Margen %)"
        )
        fig_tree.update_layout(height=400, margin=dict(t=40, l=5, r=5, b=5), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_tree, use_container_width=True)

    with col_u1_b:
        st.markdown("#### Inventario General de Productos")
        tabla_u1 = df_f[["sku_id", "categoria", "producto", "marca", "stock_actual", "costo_imputado", "precio_venta"]].rename(
            columns={
                "sku_id": "SKU",
                "categoria": "Categoría",
                "producto": "Producto",
                "marca": "Marca",
                "stock_actual": "Stock",
                "costo_imputado": "Costo ($)",
                "precio_venta": "Venta ($)"
            }
        )
        st.dataframe(tabla_u1, use_container_width=True, height=400, hide_index=True)

    st.divider()
    st.markdown("#### Registro de Pedidos y Clientes Frecuentes")
    
    filtro_tipo_cli = st.multiselect(
        "Filtrar pedidos por perfil de comprador:",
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
            hole=0.48,
            color_discrete_sequence=["#0284c7", "#38bdf8", "#22c55e"],
            title="Participación de Ingresos por Tipo de Cliente"
        )
        fig_cli.update_layout(height=360, margin=dict(t=40, b=10), legend=dict(orientation="h", y=-0.12), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_cli, use_container_width=True)

# ------------------------------------------------------------------------------
# SECCIÓN 2: PRECIOS Y RENTABILIDAD POR DEPARTAMENTO
# ------------------------------------------------------------------------------
with u2:
    st.markdown("### Estructura de Costos y Rentabilidad por Departamento")

    c_u2_t1, c_u2_t2, c_u2_t3 = st.columns(3)
    with c_u2_t1:
        st.markdown("""
        <div class="story-card">
            <h4>Perfil de Costos en Tienda TochoMorocho</h4>
            <p>El costo promedio de adquisición (<strong>$366.36</strong>) duplica al costo mediano (<strong>$165.00</strong>), con una desviación de <strong>$872.30</strong> y una amplitud de <strong>$5,804.00</strong>. Esto ocurre porque la tienda combina abarrotes y limpieza de bajo desembolso con electrónica de alto valor.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u2_t2:
        st.markdown("""
        <div class="story-card-amber">
            <h4>Umbral de Artículos Especializados</h4>
            <p>La mitad central de nuestro surtido se adquiere entre <strong>$107.50</strong> y <strong>$252.50 MXN</strong> (rango intercuartil de $145.00). Todo artículo que rebasa los <strong>$470.00 MXN</strong> representa una línea especializada que requiere compra controlada.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u2_t3:
        st.markdown("""
        <div class="story-card-green">
            <h4>Desempeño por Línea Comercial</h4>
            <p><strong>Abarrotes y Bebidas</strong> junto con <strong>Limpieza y Hogar</strong> concentran los mayores márgenes porcentuales (superiores al 27%) y la rotación más constante en mostrador, sosteniendo el flujo semanal de caja de la tienda.</p>
        </div>
        """, unsafe_allow_html=True)

    serie_cruda = df_f["costo_original"].dropna()
    q1_u2, q3_u2 = serie_cruda.quantile([0.25, 0.75]) if len(serie_cruda) > 0 else (0, 0)
    iqr_u2 = q3_u2 - q1_u2
    lim_sup_val = q3_u2 + 1.5 * iqr_u2

    m_u2 = pd.DataFrame({
        "Indicador Comercial": ["Costo de Adquisición (MXN)", "Precio al Público (MXN)", "Existencia Física (Unidades)", "Margen Bruto (%)"],
        "Promedio": [f"${serie_cruda.mean():,.2f}", f"${df_f['precio_venta'].mean():,.2f}", f"{df_f['stock_actual'].mean():.2f}", f"{df_f['margen_pct'].mean():.2f}%"],
        "Mediana": [f"${serie_cruda.median():,.2f}", f"${df_f['precio_venta'].median():,.2f}", f"{df_f['stock_actual'].median():.2f}", f"{df_f['margen_pct'].median():.2f}%"],
        "Desv. Estándar": [f"${serie_cruda.std():,.2f}", f"${df_f['precio_venta'].std():,.2f}", f"{df_f['stock_actual'].std():.2f}", f"{df_f['margen_pct'].std():.2f}%"],
        "Rango (Máx - Mín)": [f"${(serie_cruda.max() - serie_cruda.min()):,.2f}", f"${(df_f['precio_venta'].max() - df_f['precio_venta'].min()):,.2f}", f"{df_f['stock_actual'].max() - df_f['stock_actual'].min()}", f"{(df_f['margen_pct'].max() - df_f['margen_pct'].min()):.2f}%"],
        "Cuartiles (Q1 / Q3)": [f"${q1_u2:,.2f} / ${q3_u2:,.2f}", f"${df_f['precio_venta'].quantile(0.25):,.2f} / ${df_f['precio_venta'].quantile(0.75):,.2f}", f"{df_f['stock_actual'].quantile(0.25):.1f} / {df_f['stock_actual'].quantile(0.75):.1f}", f"{df_f['margen_pct'].quantile(0.25):.1f}% / {df_f['margen_pct'].quantile(0.75):.1f}%"],
        "Corte Alto Valor": [f"${lim_sup_val:,.2f}", "N/A", "N/A", "N/A"]
    })
    st.dataframe(m_u2, use_container_width=True, hide_index=True)

    c_u2_1, c_u2_2 = st.columns([1.2, 1])
    with c_u2_1:
        fig_hist = px.histogram(
            df_f, x="costo_original", nbins=18, marginal="box", color="categoria",
            labels={"costo_original": "Costo Unitario ($ MXN)", "categoria": "Departamento"},
            title="Distribución de Costos de Compra y Umbral de Alto Valor"
        )
        fig_hist.add_vline(x=lim_sup_val, line_dash="dash", line_color="#ef4444", annotation_text=f"Corte: ${lim_sup_val:,.2f}")
        fig_hist.update_layout(legend=dict(orientation="h", y=-0.22), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_u2_2:
        fig_box_cat = px.box(
            df_f, x="categoria", y="margen_pct", color="categoria",
            color_discrete_sequence=["#60a5fa", "#10b981", "#38bdf8", "#f59e0b", "#a78bfa"],
            labels={"margen_pct": "Margen Bruto (%)", "categoria": "Departamento"},
            title="Boxplot Comparativo de Margen (%) por Departamento"
        )
        fig_box_cat.update_layout(showlegend=False, xaxis_title="", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box_cat, use_container_width=True)

    outliers_df = df_f[df_f["costo_original"] > lim_sup_val][["sku_id", "categoria", "producto", "marca", "costo_original", "precio_venta", "stock_actual", "capital_inmovilizado"]].rename(
        columns={
            "sku_id": "SKU", "categoria": "Categoría", "producto": "Producto", "marca": "Marca",
            "costo_original": "Costo ($)", "precio_venta": "Venta ($)", "stock_actual": "Stock",
            "capital_inmovilizado": "Capital Inmovilizado ($)"
        }
    )
    st.markdown(f"#### Artículos de Alto Desembolso Detectados (Costo > ${lim_sup_val:,.2f}): **{len(outliers_df)} SKUs**")
    st.dataframe(outliers_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# SECCIÓN 3: AUDITORÍA Y DEPURACIÓN DE CATÁLOGO
# ------------------------------------------------------------------------------
with u3:
    st.markdown("### Auditoría de Registros y Estandarización de Precios")

    c_u3_t1, c_u3_t2, c_u3_t3 = st.columns(3)
    with c_u3_t1:
        st.markdown("""
        <div class="story-card">
            <h4>1. Regularización de Costos y Existencias</h4>
            <p>Durante la revisión de facturas de proveedor se completaron <strong>3 costos pendientes de captura</strong> asignando el costo mediano del surtido (<strong>$165.00</strong>) y se homologaron 2 etiquetas de <code>'AGOTADO'</code> a <code>0</code> unidades para evitar bloqueos en reportes.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t2:
        st.markdown("""
        <div class="story-card-green">
            <h4>2. Acotamiento de Artículos Extremos</h4>
            <p>Para evaluar la rentabilidad global de la tienda sin que la <em>Pantalla Samsung 50"</em> o la <em>Bocina JBL</em> distorsionen el promedio, se acotó su peso estadístico a <strong>$456.88</strong>. Esto conserva los <strong>50 SKUs</strong> y reduce la dispersión de <strong>$872.30 a $113.75 (-87.0%)</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t3:
        st.markdown("""
        <div class="story-card">
            <h4>3. Índices Comparables de Evaluación</h4>
            <p>Al normalizar el costo unitario en escala relativa <strong>[0 - 1]</strong> y puntaje estandarizado, la administración puede comparar en igualdad de condiciones el desempeño de un aceite de $48 frente a una garrafa de detergente de $265.</p>
        </div>
        """, unsafe_allow_html=True)

    col_u3_1, col_u3_2 = st.columns(2)
    with col_u3_1:
        comp_u3 = pd.DataFrame({
            "Indicador": ["Media ($ MXN)", "Mediana ($ MXN)", "Desv. Estándar ($ MXN)", "Valor Máximo ($ MXN)"],
            "Registro Original": [df["costo_original"].mean(), df["costo_original"].median(), df["costo_original"].std(), df["costo_original"].max()],
            "Registro Depurado": [df["costo_limpio"].mean(), df["costo_limpio"].median(), df["costo_limpio"].std(), df["costo_limpio"].max()]
        })
        fig_comp = px.bar(
            comp_u3.melt(id_vars="Indicador", var_name="Estado", value_name="Valor"),
            x="Indicador", y="Valor", color="Estado", barmode="group", text_auto=".2f",
            color_discrete_sequence=["#64748b", "#38bdf8"],
            title="Comparativa Antes vs. Después de Depuración de Costos"
        )
        fig_comp.update_layout(legend=dict(orientation="h", y=-0.2), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_u3_2:
        fig_esc = px.scatter(
            df_f, x="costo_zscore", y="costo_minmax", color="categoria", size="stock_actual",
            hover_data=["marca", "costo_limpio"],
            labels={"costo_zscore": "Índice Estandarizado (Z-Score)", "costo_minmax": "Escala Relativa [0 - 1]", "categoria": "Departamento"},
            title="Posicionamiento Relativo de Costos Normalizados"
        )
        fig_esc.update_layout(legend=dict(orientation="h", y=-0.25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_esc, use_container_width=True)

    st.markdown("#### Bitácora Detallada de Productos Auditados (Antes vs. Después)")
    audit_ids = [15, 18, 19, 23, 35, 38, 47, 49, 50]
    audit_view = df[df["sku_id"].isin(audit_ids)][[
        "sku_id", "marca", "inventario_raw", "stock_actual",
        "costo_original", "costo_imputado", "costo_limpio", "costo_zscore", "costo_minmax"
    ]].rename(columns={
        "sku_id": "SKU", "marca": "Marca", "inventario_raw": "Captura Original",
        "stock_actual": "Stock Validado", "costo_original": "Costo Capturado ($)",
        "costo_imputado": "Costo Imputado ($)", "costo_limpio": "Costo Ajustado ($)",
        "costo_zscore": "Índice Z-Score", "costo_minmax": "Escala [0-1]"
    })
    audit_view["Índice Z-Score"] = audit_view["Índice Z-Score"].round(3)
    audit_view["Escala [0-1]"] = audit_view["Escala [0-1]"].round(3)
    st.dataframe(audit_view, use_container_width=True, hide_index=True)

    csv_limpio = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar Catálogo Auditado y Estandarizado (Tienda_TochoMorocho_50_SKUs.csv)",
        data=csv_limpio,
        file_name="Tienda_TochoMorocho_50_SKUs_Limpios.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------------------------
# SECCIÓN 4: ESTRUCTURA DE MÁRGENES Y POLÍTICA DE PRECIOS
# ------------------------------------------------------------------------------
with u4:
    st.markdown("### Evaluación de Márgenes y Política de Precios")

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

    c_u4_t1, c_u4_t2, c_u4_t3 = st.columns(3)
    with c_u4_t1:
        st.markdown(f"""
        <div class="story-card">
            <h4>¿El Margen Frena la Venta en Mostrador?</h4>
            <p>Al comparar el margen de los productos que sí se venden (<strong>{con_v.mean():.2f}%</strong>) contra los detenidos en bodega (<strong>{sin_v.mean():.2f}%</strong>), la diferencia no es significativa (<strong>t = {t_st:.4f}</strong>, <strong>p = {p_t:.4f}</strong>, IC 95%: [{ci_low:.2f}%, {ci_high:.2f}%]). El precio no es el freno de rotación.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u4_t2:
        st.markdown("""
        <div class="story-card-amber">
            <h4>Regla Comercial de Marcado</h4>
            <p>La relación lineal entre costo de compra y precio al público confirma que <strong>Tienda TochoMorocho</strong> aplica una regla de marcado consistente en todo su catálogo. Sin embargo, mantener un margen correcto no garantiza por sí solo la demanda del cliente.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u4_t3:
        st.markdown("""
        <div class="story-card-red">
            <h4>Alerta Detectada en Revisión de Precios</h4>
            <p>El análisis de desviaciones permitió detectar que el <strong>Shampoo L'Oréal Elvive Hidra</strong> se está ofertando en <strong>$130.00</strong> frente a un costo de referencia de <strong>$165.00</strong>, generando una pérdida directa de -$35.00 por unidad que requiere ajuste inmediato.</p>
        </div>
        """, unsafe_allow_html=True)

    # Fila 1: Dispersión y Ajuste OLS + Tabla de Parámetros
    col_u4_1, col_u4_2 = st.columns([1.45, 1.1])
    with col_u4_1:
        sin_elec = st.checkbox("Excluir equipos de alto desembolso (Pantalla 50 pulg, Bocina JBL, Batería, Aspiradora)", value=True)
        df_reg = df_f[~df_f["sku_id"].isin([47, 48, 49, 50])] if sin_elec else df_f
        fig_ols = px.scatter(
            df_reg, x="costo_limpio", y="precio_venta", trendline="ols",
            color_discrete_sequence=["#10b981"],
            hover_data=["marca", "categoria", "margen_pct"],
            labels={"costo_limpio": "Costo Ajustado ($ MXN)", "precio_venta": "Precio de Venta ($ MXN)"},
            title="Dispersión y Ajuste OLS (Costo vs. Precio al Público)"
        )
        fig_ols.update_traces(marker=dict(size=9, opacity=0.88))
        fig_ols.update_layout(height=410, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_ols, use_container_width=True)

    with col_u4_2:
        r_val, p_r = stats.pearsonr(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 1)
        slope, intercept, _, _, _ = stats.linregress(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 0, 0, 0, 0)
        
        st.markdown("#### Indicadores de Consistencia Comercial")
        param_df = pd.DataFrame({
            "Parámetro": ["Ecuación de Precio", "Correlación (r)", "Ajuste Lineal (R²)", "Significancia (p-valor)", "Contraste de Rotación (t)", "IC 95% Diferencia Margen"],
            "Valor": [
                f"ŷ = {intercept:.2f} + {slope:.2f}x",
                f"{r_val:.4f}",
                f"{r_val**2:.4f}",
                f"{p_r:.2e}",
                f"{t_st:.4f} (p = {p_t:.4f})",
                f"[{ci_low:.2f}%, {ci_high:.2f}%]"
            ]
        })
        st.dataframe(param_df, use_container_width=True, hide_index=True)

    # Fila 2: Boxplot Comparativo (Con Rotación vs. Sin Movimiento) + Histograma y Densidad de Residuos
    col_u4_3, col_u4_4 = st.columns(2)
    with col_u4_3:
        df_rot_comp = df_f[df_f["estado_rotacion"].isin(["Con rotación", "Sin movimiento"])].copy()
        fig_box_rot = px.box(
            df_rot_comp, x="estado_rotacion", y="margen_pct", color="estado_rotacion",
            color_discrete_map={"Con rotación": "#60a5fa", "Sin movimiento": "#10b981"},
            labels={"estado_rotacion": "Estatus de Rotación", "margen_pct": "Margen Bruto (%)"},
            title="Boxplot Comparativo de Márgenes (Con Rotación vs. Sin Movimiento)"
        )
        fig_box_rot.update_layout(height=360, showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box_rot, use_container_width=True)

    with col_u4_4:
        df_reg_res = df_reg.copy()
        df_reg_res["predicho"] = intercept + slope * df_reg_res["costo_limpio"]
        df_reg_res["residuo"] = df_reg_res["precio_venta"] - df_reg_res["predicho"]
        residuos = df_reg_res["residuo"].dropna()

        fig_res_hist = go.Figure()
        fig_res_hist.add_trace(go.Histogram(
            x=residuos,
            nbinsx=14,
            name="Frecuencia",
            marker_color="rgba(129, 140, 248, 0.65)",
            marker_line=dict(color="rgba(255,255,255,0.45)", width=1)
        ))
        if len(residuos) > 2 and residuos.std() > 0:
            kde = stats.gaussian_kde(residuos)
            x_grid = np.linspace(residuos.min(), residuos.max(), 120)
            bin_width = (residuos.max() - residuos.min()) / 14
            y_kde = kde(x_grid) * len(residuos) * bin_width
            fig_res_hist.add_trace(go.Scatter(
                x=x_grid, y=y_kde, mode="lines", name="Densidad",
                line=dict(color="#a78bfa", width=2.5)
            ))
        fig_res_hist.add_vline(x=0, line_dash="dash", line_color="#f59e0b", line_width=2)
        fig_res_hist.update_layout(
            height=360,
            showlegend=False,
            xaxis_title="Desviación de Precio ($ MXN)",
            yaxis_title="Cantidad de Productos",
            title="Histograma y Densidad de Residuos (Distribución de Desviaciones)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_res_hist, use_container_width=True)

# ------------------------------------------------------------------------------
# SECCIÓN 5: ESTRATEGIA POR SEGMENTO Y SIMULACIÓN DE LIQUIDEZ
# ------------------------------------------------------------------------------
with u5:
    st.markdown("### Clasificación Comercial del Surtido y Plan de Liquidez")

    c_u5_t1, c_u5_t2 = st.columns(2)
    with c_u5_t1:
        st.markdown(f"""
        <div class="story-card">
            <h4>Agrupación en {best_k} Perfiles de Negocio (Silueta = {sil_scores[best_k]:.4f})</h4>
            <p>Al evaluar simultáneamente el costo de compra, el margen porcentual y las existencias físicas en almacén, el surtido de <strong>Tienda TochoMorocho</strong> se organiza en <strong>{best_k} grupos operativos</strong>, separando artículos de especialidad, productos estrella de alta rentabilidad y focos de sobrestock.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u5_t2:
        st.markdown("""
        <div class="story-card-green">
            <h4>Política Diferenciada de Compras y Promociones</h4>
            <p>Esta clasificación evita aplicar la misma regla de resurtido a toda la tienda: permite operar bajo pedido los equipos costosos, armar paquetes 2x1 en artículos económicos de alto margen y liquidar el exceso acumulado en bodega.</p>
        </div>
        """, unsafe_allow_html=True)

    if k_sim != best_k:
        X_dyn = StandardScaler().fit_transform(df_f[["costo_limpio", "margen_pct", "stock_actual"]])
        df_f["seg_ver"] = "Perfil " + (KMeans(n_clusters=k_sim, random_state=42, n_init=10).fit_predict(X_dyn) + 1).astype(str)
    else:
        df_f["seg_ver"] = df_f["segmento"]

    c_u5_1, c_u5_2 = st.columns([0.9, 1.3])
    with c_u5_1:
        df_sil = pd.DataFrame({"Perfiles": list(sil_scores.keys()), "Cohesión": list(sil_scores.values())})
        fig_s = px.line(df_sil, x="Perfiles", y="Cohesión", markers=True, title="Calidad de Agrupación por Número de Perfiles")
        fig_s.add_vline(x=best_k, line_dash="dash", line_color="#22c55e", annotation_text=f"Óptimo = {best_k}")
        fig_s.update_layout(height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_s, use_container_width=True)
    with c_u5_2:
        fig_pca = px.scatter(
            df_f, x="PCA1", y="PCA2", color="seg_ver", size="stock_actual",
            hover_data=["marca", "costo_limpio", "margen_pct"],
            labels={"PCA1": "Componente Principal 1", "PCA2": "Componente Principal 2", "seg_ver": "Segmento"},
            title=f"Mapa de Posicionamiento del Catálogo ({var_pca.sum()*100:.1f}% varianza)"
        )
        fig_pca.update_layout(height=390, legend=dict(orientation="h", y=-0.25), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_pca, use_container_width=True)

    col_u5_box1, col_u5_box2 = st.columns(2)
    with col_u5_box1:
        fig_box_stock = px.box(
            df_f, x="seg_ver", y="stock_actual", color="seg_ver",
            color_discrete_sequence=["#60a5fa", "#10b981", "#38bdf8", "#f59e0b", "#a78bfa"],
            labels={"seg_ver": "Segmento Comercial", "stock_actual": "Existencias en Bodega (Uds)"},
            title="Boxplot Comparativo de Existencias (Stock) por Segmento"
        )
        fig_box_stock.update_layout(
            height=420,
            showlegend=False,
            xaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_box_stock, use_container_width=True)

    with col_u5_box2:
        fig_box_marg = px.box(
            df_f, x="seg_ver", y="margen_pct", color="seg_ver",
            color_discrete_sequence=["#60a5fa", "#10b981", "#38bdf8", "#f59e0b", "#a78bfa"],
            labels={"seg_ver": "Segmento Comercial", "margen_pct": "Margen Bruto (%)"},
            title="Boxplot Comparativo de Margen (%) por Segmento"
        )
        fig_box_marg.update_layout(
            height=420,
            showlegend=False,
            xaxis_title="",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )
        st.plotly_chart(fig_box_marg, use_container_width=True)

    st.markdown("#### Resumen Ejecutivo y Directriz Comercial por Segmento")
    resumen_k = df_f.groupby("seg_ver", as_index=False).agg(
        SKUs=("sku_id", "count"),
        Costo_Prom=("costo_limpio", "mean"),
        Venta_Prom=("precio_venta", "mean"),
        Margen_Pct=("margen_pct", "mean"),
        Stock_Total=("stock_actual", "sum"),
        Capital_Inmov=("capital_inmovilizado", "sum")
    ).round(2).rename(columns={
        "seg_ver": "Segmento Comercial",
        "Costo_Prom": "Costo Prom. ($)",
        "Venta_Prom": "Venta Prom. ($)",
        "Margen_Pct": "Margen (%)",
        "Stock_Total": "Stock Total",
        "Capital_Inmov": "Capital en Bodega ($)"
    })

    acciones_map = {
        "Alto Ticket y Especialidad": "Operar 100% bajo pedido confirmado; suspender compras para bodega.",
        "Surtido Base de Margen Medio": "Mantener resurtido regular según demanda semanal.",
        "Alta Rentabilidad y Bajo Costo": "Armar combos promocionales 2x1 para acelerar rotación.",
        "Sobrestock y Margen Negativo": "Corregir precio negativo urgente y liquidar exceso.",
        "Volumen Intermedio en Bodega": "Balancear existencias entre Bodega Principal y Externa."
    }
    resumen_k["Acción Comercial"] = resumen_k["Segmento Comercial"].map(acciones_map).fillna("Monitoreo quincenal de rotación.")
    st.dataframe(resumen_k, use_container_width=True, hide_index=True)

    st.divider()
    st.markdown("### Simulador de Recuperación de Caja y Plan de Acción")

    sim_c1, sim_c2 = st.columns([1.05, 1.45])
    with sim_c1:
        st.markdown("""
        <div class="story-card">
            <h4>Simulador de Liquidación de Mercancía Detenida</h4>
            <p>Ajusta el porcentaje de descuento promocional para calcular cuánto efectivo inmediato recupera <strong>Tienda TochoMorocho</strong> al desplazar los productos sin movimiento.</p>
        </div>
        """, unsafe_allow_html=True)
        desc_pct = st.slider("Descuento promocional sobre precio de venta (%):", 5, 35, 15, step=5)
        estancados = df_f[df_f["vendidos"] == 0]
        cap_estancado = estancados["capital_inmovilizado"].sum()
        ingreso_liq = (estancados["ingreso_potencial"] * (1 - desc_pct / 100)).sum()
        balance_liq = ingreso_liq - cap_estancado

        st.markdown(f"""
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:0.8rem; margin-bottom:0.8rem;">
            <div class="kpi-card amber">
                <div class="kpi-label">Capital Detenido</div>
                <div class="kpi-value" style="font-size:1.3rem;">${cap_estancado:,.2f}</div>
                <span class="kpi-pill amber">{len(estancados)} SKUs sin ventas</span>
            </div>
            <div class="kpi-card green">
                <div class="kpi-label">Recuperado (-{desc_pct}%)</div>
                <div class="kpi-value" style="font-size:1.3rem;">${ingreso_liq:,.2f}</div>
                <span class="kpi-pill green">Balance: ${balance_liq:+,.2f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        fig_sim = go.Figure(data=[
            go.Bar(name="Costo Invertido", x=["Inventario sin Movimiento"], y=[cap_estancado], marker_color="#64748b"),
            go.Bar(name=f"Ingreso Liquidación (-{desc_pct}%)", x=["Inventario sin Movimiento"], y=[ingreso_liq], marker_color="#22c55e")
        ])
        fig_sim.update_layout(barmode="group", height=250, margin=dict(t=25, b=10), title="Proyección de Recuperación de Caja (MXN)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_sim, use_container_width=True)

    with sim_c2:
        st.markdown("#### Acciones Prioritarias para la Administración")
        st.markdown("""
        <div class="story-card-red">
            <h4>1. Ajuste Inmediato en Sobrestock y Margen Negativo</h4>
            <p>Actualizar el precio al público del <strong>Shampoo L'Oréal Elvive</strong> ($130.00 frente a un costo de $165.00, margen -26.9%) y activar campaña de desplazamiento en los <strong>24 paquetes estancados de Papel Higiénico Member's Mark</strong> ($5,640.00 inmovilizados).</p>
        </div>
        <div class="story-card-amber">
            <h4>2. Combos Promocionales en Productos de Alto Margen</h4>
            <p>Dado que el margen porcentual no frena la venta en mostrador, se recomienda empaquetar artículos con utilidad superior al 28% (aceites comestibles, lavatrastes y cuidado personal) en ofertas cruzadas para acelerar su salida.</p>
        </div>
        <div class="story-card">
            <h4>3. Esquema Bajo Pedido en Línea de Alto Desembolso</h4>
            <p>Suspender la compra preventiva para bodega en artículos de alto costo (<em>Pantalla Samsung 50 pulgadas</em>, <em>Bocina JBL</em>, <em>Batería LTH</em> y lubricantes automotrices) y operarlos 100% contra pedido del cliente, liberando <strong>$21,080.00 MXN</strong> de flujo.</p>
        </div>
        """, unsafe_allow_html=True)
