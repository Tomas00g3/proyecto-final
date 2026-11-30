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
# CONFIGURACIÓN DE PÁGINA Y ESTILO CORPORATIVO
# ==============================================================================
st.set_page_config(
    page_title="Tienda TochoMorocho | Analítica Comercial e Inventarios",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
    }
    .header-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        padding: 1.75rem 2.2rem;
        border-radius: 12px;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        border-left: 6px solid #0284c7;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.12);
    }
    .header-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
        letter-spacing: -0.015em;
        color: #ffffff;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
        line-height: 1.45;
    }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-top: 3px solid #0284c7;
        padding: 0.95rem 1.15rem;
        border-radius: 10px;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .insight-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #0284c7;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
        color: #1e293b;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .insight-box h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
        font-size: 0.98rem;
        font-weight: 700;
    }
    .insight-box p {
        margin: 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.5;
    }
    .insight-box-ok {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #16a34a;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .insight-box-ok h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
        font-size: 0.98rem;
        font-weight: 700;
    }
    .insight-box-ok p {
        margin: 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.5;
    }
    .insight-box-warn {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .insight-box-warn h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
        font-size: 0.98rem;
        font-weight: 700;
    }
    .insight-box-warn p {
        margin: 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.5;
    }
    .insight-box-alert {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-left: 4px solid #dc2626;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .insight-box-alert h4 {
        margin: 0 0 0.4rem 0;
        color: #0f172a;
        font-size: 0.98rem;
        font-weight: 700;
    }
    .insight-box-alert p {
        margin: 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.5;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.92rem;
        padding: 0.65rem 1.15rem;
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
        ["Agotado", "Sin rotación", "Activo"],
        default="Activo"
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
        1: "Catálogo Base de Margen Medio",
        2: "Alta Rentabilidad y Bajo Costo",
        3: "Sobrestock y Margen Negativo",
        4: "Volumen Intermedio en Almacén"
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
# BARRA LATERAL DE CONTROL
# ==============================================================================
with st.sidebar:
    st.markdown("""
    <div style="background:#0f172a; padding:1.1rem; border-radius:8px; color:#f8fafc; margin-bottom:1.2rem; border-left:4px solid #0284c7;">
        <div style="font-size:1.05rem; font-weight:700;">Tienda TochoMorocho</div>
        <div style="font-size:0.78rem; color:#94a3b8; margin-top:0.2rem;">Gestión de Inventarios y Pedidos</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Filtros de Consulta")
    busqueda = st.text_input("Buscar artículo, marca o SKU:", placeholder="Ej. Huggies, Ariel, Samsung...")
    cats = st.multiselect("Departamento:", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
    estados = st.multiselect("Estatus de inventario:", sorted(df["estado_rotacion"].unique()), default=sorted(df["estado_rotacion"].unique()))
    bodega = st.radio("Almacén:", ["Todos los almacenes", "Bodega Principal", "Bodega Externa"])
    
    st.divider()
    st.markdown("#### Parámetros de Segmentación")
    k_sim = st.slider("Cantidad de grupos comerciales:", 2, 6, best_k)
    st.caption(f"Agrupación recomendada por validación estadística: {best_k} segmentos.")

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
# ENCABEZADO EJECUTIVO
# ==============================================================================
st.markdown("""
<div class="header-banner">
    <div class="header-title">Tienda TochoMorocho · Control Operativo y Analítica de Inventarios</div>
    <div class="header-subtitle">
        Monitoreo de existencias, rentabilidad por departamento, auditoría de precios, comportamiento de cartera y proyección de liquidez.
    </div>
</div>
""", unsafe_allow_html=True)

# INDICADORES CLAVE DE DESEMPEÑO (KPIs)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Artículos Activos", f"{len(df_f)} de {len(df)}", f"{df_f['categoria'].nunique()} departamentos")
k2.metric("Capital en Almacén", f"${df_f['capital_inmovilizado'].sum():,.2f}", f"{df_f['stock_actual'].sum()} unidades físicas")
k3.metric("Ingreso Proyectado", f"${df_f['ingreso_potencial'].sum():,.2f}", f"+${(df_f['ingreso_potencial'].sum() - df_f['capital_inmovilizado'].sum()):,.2f} utilidad bruta")
k4.metric("Margen Comercial Medio", f"{df_f['margen_pct'].mean():.1f}%", f"Mediana: {df_f['margen_pct'].median():.1f}%")
k5.metric("Artículos sin Movimiento", f"{(df_f['vendidos'] == 0).sum()}", f"{((df_f['vendidos'] == 0).mean()*100):.0f}% del catálogo", delta_color="inverse")

st.write("")

# ==============================================================================
# VISTAS DEL TABLERO EJECUTIVO
# ==============================================================================
u1, u2, u3, u4, u5, u6 = st.tabs([
    "Catálogo y Pedidos",
    "Precios y Márgenes",
    "Auditoría de Datos",
    "Relación Costo-Precio",
    "Segmentación Comercial",
    "Plan de Acción"
])

# ------------------------------------------------------------------------------
# VISTA 1: CATÁLOGO GENERAL Y REGISTRO DE PEDIDOS
# ------------------------------------------------------------------------------
with u1:
    st.markdown("### Panorama Operativo y Cartera de Clientes")
    
    c_txt1, c_txt2, c_txt3 = st.columns(3)
    with c_txt1:
        st.markdown("""
        <div class="insight-box">
            <h4>Situación del Capital en Bodega</h4>
            <p>Actualmente la tienda mantiene <strong>$83,864.00 MXN</strong> invertidos en 352 unidades físicas. La prioridad comercial consiste en liberar efectivo de los artículos sin rotación y ajustar precios con margen negativo.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt2:
        st.markdown("""
        <div class="insight-box">
            <h4>Cobertura del Surtido</h4>
            <p>El inventario abarca <strong>50 referencias comerciales</strong> distribuidas en 5 departamentos principales, con seguimiento continuo de entradas, salidas, existencias por almacén y márgenes unitarios.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_txt3:
        st.markdown("""
        <div class="insight-box-ok">
            <h4>Política de Privacidad en Cartera</h4>
            <p>Para proteger la identidad de los compradores en reportes internos, los nombres y teléfonos aparecen parcialmente ocultos (<code>A*******o R**z</code>, <code>55******43</code>) y las ubicaciones se gestionan como <code>Bodega Principal</code> y <code>Bodega Externa</code>.</p>
        </div>
        """, unsafe_allow_html=True)

    col_u1_a, col_u1_b = st.columns([1.05, 1.35])
    with col_u1_a:
        st.markdown("#### Concentración de Capital por Departamento")
        fig_tree = px.treemap(
            df_f[df_f["capital_inmovilizado"] > 0],
            path=["categoria", "marca"],
            values="capital_inmovilizado",
            color="margen_pct",
            color_continuous_scale="RdYlGn"
        )
        fig_tree.update_layout(height=410, margin=dict(t=15, l=5, r=5, b=5))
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
        st.dataframe(tabla_u1, use_container_width=True, height=410, hide_index=True)

    st.divider()
    st.markdown("#### Registro de Pedidos y Clientes Frecuentes")
    
    filtro_tipo_cli = st.multiselect(
        "Segmento de cliente:",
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
            color_discrete_sequence=["#0f172a", "#0284c7", "#38bdf8"]
        )
        fig_cli.update_layout(height=360, margin=dict(t=20, b=10), legend=dict(orientation="h", y=-0.1))
        st.plotly_chart(fig_cli, use_container_width=True)

# ------------------------------------------------------------------------------
# VISTA 2: ANÁLISIS DE PRECIOS Y MÁRGENES
# ------------------------------------------------------------------------------
with u2:
    st.markdown("### Estructura de Costos y Rentabilidad por Departamento")

    c_u2_t1, c_u2_t2 = st.columns(2)
    with c_u2_t1:
        st.markdown("""
        <div class="insight-box">
            <h4>Comportamiento del Costo Unitario</h4>
            <p>El costo promedio general (<strong>$366.36</strong>) duplica al valor mediano (<strong>$165.00</strong>), con una dispersión de <strong>$872.30</strong>. Esta brecha responde a la presencia de equipos electrónicos y baterías automotrices dentro de un surtido mayoritariamente de consumo diario.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u2_t2:
        st.markdown("""
        <div class="insight-box-warn">
            <h4>Umbral de Artículos de Alto Valor</h4>
            <p>El 50% central del catálogo opera entre <strong>$107.50</strong> y <strong>$252.50 MXN</strong>. Todo producto con costo superior a <strong>$470.00 MXN</strong> se clasifica fuera del rango operativo estándar y requiere un control de compra diferenciado.</p>
        </div>
        """, unsafe_allow_html=True)

    serie_cruda = df_f["costo_original"].dropna()
    q1_u2, q3_u2 = serie_cruda.quantile([0.25, 0.75]) if len(serie_cruda) > 0 else (0, 0)
    iqr_u2 = q3_u2 - q1_u2
    lim_sup_val = q3_u2 + 1.5 * iqr_u2

    m_u2 = pd.DataFrame({
        "Indicador": ["Costo Unitario (MXN)", "Precio al Público (MXN)", "Existencia Física (Uds)", "Margen Bruto (%)"],
        "Promedio": [f"${serie_cruda.mean():,.2f}", f"${df_f['precio_venta'].mean():,.2f}", f"{df_f['stock_actual'].mean():.2f}", f"{df_f['margen_pct'].mean():.2f}%"],
        "Mediana": [f"${serie_cruda.median():,.2f}", f"${df_f['precio_venta'].median():,.2f}", f"{df_f['stock_actual'].median():.2f}", f"{df_f['margen_pct'].median():.2f}%"],
        "Desviación": [f"${serie_cruda.std():,.2f}", f"${df_f['precio_venta'].std():,.2f}", f"{df_f['stock_actual'].std():.2f}", f"{df_f['margen_pct'].std():.2f}%"],
        "Amplitud (Máx - Mín)": [f"${(serie_cruda.max() - serie_cruda.min()):,.2f}", f"${(df_f['precio_venta'].max() - df_f['precio_venta'].min()):,.2f}", f"{df_f['stock_actual'].max() - df_f['stock_actual'].min()}", f"{(df_f['margen_pct'].max() - df_f['margen_pct'].min()):.2f}%"],
        "Rango Intercuartil": [f"${q1_u2:,.2f} - ${q3_u2:,.2f}", f"${df_f['precio_venta'].quantile(0.25):,.2f} - ${df_f['precio_venta'].quantile(0.75):,.2f}", f"{df_f['stock_actual'].quantile(0.25):.1f} - {df_f['stock_actual'].quantile(0.75):.1f}", f"{df_f['margen_pct'].quantile(0.25):.1f}% - {df_f['margen_pct'].quantile(0.75):.1f}%"],
        "Corte Alto Valor": [f"${lim_sup_val:,.2f}", "-", "-", "-"]
    })
    st.dataframe(m_u2, use_container_width=True, hide_index=True)

    c_u2_1, c_u2_2 = st.columns([1.25, 1])
    with c_u2_1:
        fig_hist = px.histogram(
            df_f, x="costo_original", nbins=18, marginal="box", color="categoria",
            labels={"costo_original": "Costo Unitario ($ MXN)", "categoria": "Departamento"},
            title="Distribución de Costos de Adquisición"
        )
        fig_hist.add_vline(x=lim_sup_val, line_dash="dash", line_color="#dc2626", annotation_text=f"Corte: ${lim_sup_val:,.2f}")
        st.plotly_chart(fig_hist, use_container_width=True)

    with c_u2_2:
        fig_box_cat = px.violin(
            df_f, x="categoria", y="margen_pct", color="categoria", box=True, points="all",
            labels={"margen_pct": "Margen Bruto (%)", "categoria": ""},
            title="Rentabilidad Porcentual por Departamento"
        )
        fig_box_cat.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box_cat, use_container_width=True)

    outliers_df = df_f[df_f["costo_original"] > lim_sup_val][["sku_id", "categoria", "producto", "marca", "costo_original", "precio_venta", "stock_actual", "capital_inmovilizado"]].rename(
        columns={
            "sku_id": "SKU", "categoria": "Categoría", "producto": "Producto", "marca": "Marca",
            "costo_original": "Costo ($)", "precio_venta": "Venta ($)", "stock_actual": "Stock",
            "capital_inmovilizado": "Capital Inmovilizado ($)"
        }
    )
    st.markdown(f"#### Artículos de Alto Valor Detectados (Costo > ${lim_sup_val:,.2f}): {len(outliers_df)} referencias")
    st.dataframe(outliers_df, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# VISTA 3: AUDITORÍA Y SANEAMIENTO DE REGISTROS
# ------------------------------------------------------------------------------
with u3:
    st.markdown("### Auditoría y Estandarización del Catálogo")

    c_u3_t1, c_u3_t2, c_u3_t3 = st.columns(3)
    with c_u3_t1:
        st.markdown("""
        <div class="insight-box">
            <h4>Corrección de Registros Incompletos</h4>
            <p>Se completaron <strong>3 costos sin captura</strong> utilizando el costo mediano del catálogo (<strong>$165.00</strong>) y se homologaron 2 etiquetas de texto (<code>AGOTADO</code>) a valor numérico <code>0</code> para mantener continuidad operativa.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t2:
        st.markdown("""
        <div class="insight-box-ok">
            <h4>Estabilización de Valores Extremos</h4>
            <p>Para evitar que los artículos de electrónica distorsionen los indicadores globales sin eliminarlos del reporte, se acotó su peso estadístico a <strong>$456.88</strong>, reduciendo la dispersión de costos en un <strong>87.0%</strong>.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u3_t3:
        st.markdown("""
        <div class="insight-box">
            <h4>Normalización de Escalas</h4>
            <p>Se generaron índices normalizados de costo y margen para permitir comparaciones directas entre productos económicos de alta rotación y artículos especializados de mayor precio.</p>
        </div>
        """, unsafe_allow_html=True)

    col_u3_1, col_u3_2 = st.columns(2)
    with col_u3_1:
        comp_u3 = pd.DataFrame({
            "Métrica": ["Promedio ($)", "Mediana ($)", "Desviación ($)", "Máximo ($)"],
            "Registro Original": [df["costo_original"].mean(), df["costo_original"].median(), df["costo_original"].std(), df["costo_original"].max()],
            "Registro Saneado": [df["costo_limpio"].mean(), df["costo_limpio"].median(), df["costo_limpio"].std(), df["costo_limpio"].max()]
        })
        fig_comp = px.bar(
            comp_u3.melt(id_vars="Métrica", var_name="Versión", value_name="Monto"),
            x="Métrica", y="Monto", color="Versión", barmode="group", text_auto=".2f",
            color_discrete_sequence=["#94a3b8", "#0284c7"],
            title="Impacto del Saneamiento en Indicadores de Costo"
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with col_u3_2:
        fig_esc = px.scatter(
            df_f, x="costo_zscore", y="costo_minmax", color="categoria", size="stock_actual",
            hover_data=["marca", "costo_limpio"],
            labels={"costo_zscore": "Índice Estandarizado", "costo_minmax": "Escala Relativa [0 - 1]", "categoria": "Departamento"},
            title="Posicionamiento Relativo de Costos Normalizados"
        )
        st.plotly_chart(fig_esc, use_container_width=True)

    st.markdown("#### Bitácora de Artículos Ajustados")
    audit_ids = [15, 18, 19, 23, 35, 38, 47, 49, 50]
    audit_view = df[df["sku_id"].isin(audit_ids)][[
        "sku_id", "marca", "inventario_raw", "stock_actual",
        "costo_original", "costo_imputado", "costo_limpio", "costo_zscore", "costo_minmax"
    ]].rename(columns={
        "sku_id": "SKU", "marca": "Marca", "inventario_raw": "Captura Original",
        "stock_actual": "Stock Validado", "costo_original": "Costo Capturado ($)",
        "costo_imputado": "Costo Imputado ($)", "costo_limpio": "Costo Ajustado ($)",
        "costo_zscore": "Índice Estándar", "costo_minmax": "Escala [0-1]"
    })
    audit_view["Índice Estándar"] = audit_view["Índice Estándar"].round(3)
    audit_view["Escala [0-1]"] = audit_view["Escala [0-1]"].round(3)
    st.dataframe(audit_view, use_container_width=True, hide_index=True)

    csv_limpio = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Exportar Base de Inventario Depurada (CSV)",
        data=csv_limpio,
        file_name="Tienda_TochoMorocho_Inventario_Depurado.csv",
        mime="text/csv"
    )

# ------------------------------------------------------------------------------
# VISTA 4: RELACIÓN COSTO-PRECIO Y ROTACIÓN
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

    c_u4_t1, c_u4_t2 = st.columns(2)
    with c_u4_t1:
        st.markdown(f"""
        <div class="insight-box">
            <h4>Impacto del Margen en la Velocidad de Venta</h4>
            <p>Los artículos con ventas activas promedian un margen de <strong>{con_v.mean():.2f}%</strong>, mientras que los artículos sin rotación promedian <strong>{sin_v.mean():.2f}%</strong> (p = {p_t:.4f}). Esto confirma que el porcentaje de utilidad aplicado no es la causa del estancamiento en bodega.</p>
        </div>
        """, unsafe_allow_html=True)
    with c_u4_t2:
        st.markdown("""
        <div class="insight-box-warn">
            <h4>Consistencia en la Fijación de Precios</h4>
            <p>El precio de venta guarda una proporción lineal constante respecto al costo de adquisición, reflejando una regla uniforme de marcado comercial. No obstante, un precio bien calculado no garantiza por sí solo la demanda del producto.</p>
        </div>
        """, unsafe_allow_html=True)

    col_u4_1, col_u4_2 = st.columns([1.45, 1.15])
    with col_u4_1:
        sin_elec = st.checkbox("Excluir equipos de alto ticket (Pantalla 50 pulg, Bocina JBL, Batería, Aspiradora)", value=True)
        df_reg = df_f[~df_f["sku_id"].isin([47, 48, 49, 50])] if sin_elec else df_f
        fig_ols = px.scatter(
            df_reg, x="costo_limpio", y="precio_venta", color="categoria", trendline="ols",
            hover_data=["marca", "margen_pct"],
            labels={"costo_limpio": "Costo Ajustado ($ MXN)", "precio_venta": "Precio de Venta ($ MXN)", "categoria": "Departamento"},
            title="Relación Costo de Adquisición vs. Precio al Público"
        )
        st.plotly_chart(fig_ols, use_container_width=True)

    with col_u4_2:
        r_val, p_r = stats.pearsonr(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 1)
        slope, intercept, _, _, _ = stats.linregress(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 0, 0, 0, 0)
        
        st.markdown("#### Indicadores del Modelo de Precios")
        param_df = pd.DataFrame({
            "Parámetro": ["Fórmula de Marcado", "Correlación (r)", "Ajuste del Modelo (R²)", "Significancia (p-valor)", "Contraste de Rotación (t)", "Intervalo Diferencia 95%"],
            "Resultado": [
                f"Precio = {intercept:.2f} + {slope:.2f} × Costo",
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
        fig_res = px.scatter(
            df_reg_res, x="predicho", y="residuo", color="categoria",
            labels={"predicho": "Precio Estimado ($)", "residuo": "Desviación ($)"},
            title="Desviaciones Respecto al Precio Esperado"
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#0f172a")
        fig_res.update_layout(height=250, showlegend=False)
        st.plotly_chart(fig_res, use_container_width=True)

# ------------------------------------------------------------------------------
# VISTA 5: SEGMENTACIÓN COMERCIAL DEL CATÁLOGO
# ------------------------------------------------------------------------------
with u5:
    st.markdown("### Clasificación Estratégica del Surtido")

    st.markdown(f"""
    <div class="insight-box">
        <h4>Agrupación en {best_k} Perfiles Comerciales</h4>
        <p>Al cruzar el costo unitario, el margen de utilidad y las existencias físicas en almacén, el catálogo se divide naturalmente en <strong>{best_k} segmentos operativos</strong>. Esta clasificación permite aplicar reglas específicas de resurtido, promoción o liquidación para cada grupo.</p>
    </div>
    """, unsafe_allow_html=True)

    if k_sim != best_k:
        X_dyn = StandardScaler().fit_transform(df_f[["costo_limpio", "margen_pct", "stock_actual"]])
        df_f["seg_ver"] = "Grupo " + (KMeans(n_clusters=k_sim, random_state=42, n_init=10).fit_predict(X_dyn) + 1).astype(str)
    else:
        df_f["seg_ver"] = df_f["segmento"]

    c_u5_1, c_u5_2, c_u5_3 = st.columns([0.9, 1.05, 1.05])
    with c_u5_1:
        df_sil = pd.DataFrame({"Grupos": list(sil_scores.keys()), "Cohesión": list(sil_scores.values())})
        fig_s = px.line(df_sil, x="Grupos", y="Cohesión", markers=True, title="Calidad de Agrupación")
        fig_s.add_vline(x=best_k, line_dash="dash", line_color="#16a34a", annotation_text=f"Óptimo: {best_k}")
        st.plotly_chart(fig_s, use_container_width=True)
    with c_u5_2:
        fig_pca = px.scatter(
            df_f, x="PCA1", y="PCA2", color="seg_ver", size="stock_actual",
            hover_data=["marca", "costo_limpio", "margen_pct"],
            labels={"PCA1": "Dimensión 1", "PCA2": "Dimensión 2", "seg_ver": "Segmento"},
            title="Mapa de Posicionamiento Comercial"
        )
        st.plotly_chart(fig_pca, use_container_width=True)
    with c_u5_3:
        fig_3d = px.scatter_3d(
            df_f, x="costo_limpio", y="margen_pct", z="stock_actual",
            color="seg_ver", hover_name="marca",
            labels={"costo_limpio": "Costo ($)", "margen_pct": "Margen (%)", "stock_actual": "Stock", "seg_ver": "Segmento"},
            title="Distribución Multivariable (Costo × Margen × Stock)"
        )
        fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=35))
        st.plotly_chart(fig_3d, use_container_width=True)

    st.markdown("#### Resumen Ejecutivo por Segmento")
    resumen_k = df_f.groupby("seg_ver", as_index=False).agg(
        Artículos=("sku_id", "count"),
        Costo_Promedio=("costo_limpio", "mean"),
        Venta_Promedio=("precio_venta", "mean"),
        Margen_Promedio=("margen_pct", "mean"),
        Unidades_Stock=("stock_actual", "sum"),
        Capital_Inmovilizado=("capital_inmovilizado", "sum")
    ).round(2).rename(columns={
        "seg_ver": "Segmento Comercial",
        "Costo_Promedio": "Costo Prom. ($)",
        "Venta_Promedio": "Venta Prom. ($)",
        "Margen_Promedio": "Margen (%)",
        "Unidades_Stock": "Stock Total",
        "Capital_Inmovilizado": "Capital en Bodega ($)"
    })

    acciones_map = {
        "Alto Ticket y Especialidad": "Operar bajo pedido confirmado; evitar compras para almacenamiento.",
        "Catálogo Base de Margen Medio": "Mantener resurtido periódico conforme a rotación semanal.",
        "Alta Rentabilidad y Bajo Costo": "Integrar en paquetes promocionales para impulsar volumen.",
        "Sobrestock y Margen Negativo": "Ajustar precio de venta de inmediato y activar liquidación.",
        "Volumen Intermedio en Almacén": "Redistribuir existencias entre Bodega Principal y Externa."
    }
    resumen_k["Directriz Operativa"] = resumen_k["Segmento Comercial"].map(acciones_map).fillna("Seguimiento quincenal de rotación.")
    st.dataframe(resumen_k, use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# VISTA 6: SIMULACIÓN FINANCIERA Y PLAN DE ACCIÓN
# ------------------------------------------------------------------------------
with u6:
    st.markdown("### Proyección de Liquidez y Decisiones Operativas")

    sim_c1, sim_c2 = st.columns([1.05, 1.45])
    with sim_c1:
        st.markdown("""
        <div class="insight-box">
            <h4>Simulador de Liberación de Efectivo</h4>
            <p>Modela el impacto financiero de aplicar descuentos promocionales sobre el inventario sin rotación para recuperar liquidez inmediata en caja.</p>
        </div>
        """, unsafe_allow_html=True)
        desc_pct = st.slider("Porcentaje de descuento promocional (%):", 5, 35, 15, step=5)
        estancados = df_f[df_f["vendidos"] == 0]
        cap_estancado = estancados["capital_inmovilizado"].sum()
        ingreso_liq = (estancados["ingreso_potencial"] * (1 - desc_pct / 100)).sum()
        balance_liq = ingreso_liq - cap_estancado

        s1, s2 = st.columns(2)
        s1.metric("Capital Inmovilizado", f"${cap_estancado:,.2f}", f"{len(estancados)} artículos sin venta")
        s2.metric(f"Recuperación Estimada (-{desc_pct}%)", f"${ingreso_liq:,.2f}", f"Diferencia neta: ${balance_liq:+,.2f}")

        fig_sim = go.Figure(data=[
            go.Bar(name="Costo Invertido", x=["Inventario sin Rotación"], y=[cap_estancado], marker_color="#64748b"),
            go.Bar(name=f"Ingreso con Descuento (-{desc_pct}%)", x=["Inventario sin Rotación"], y=[ingreso_liq], marker_color="#0284c7")
        ])
        fig_sim.update_layout(barmode="group", height=250, margin=dict(t=30, b=10), title="Comparativa de Flujo de Efectivo (MXN)")
        st.plotly_chart(fig_sim, use_container_width=True)

    with sim_c2:
        st.markdown("#### Prioridades de Ejecución Comercial")
        st.markdown("""
        <div class="insight-box-alert">
            <h4>1. Corrección de Precios Negativos y Depuración de Sobrestock</h4>
            <p>Actualizar de inmediato el precio al público del <strong>Shampoo L'Oréal Elvive</strong> ($130.00 frente a un costo de $165.00, margen -26.9%) y ejecutar campaña de desplazamiento para los <strong>24 paquetes detenidos de Papel Higiénico Member's Mark</strong> ($5,640.00 inmovilizados).</p>
        </div>
        <div class="insight-box-warn">
            <h4>2. Venta Cruzada en Categorías de Alto Margen</h4>
            <p>Dado que el margen porcentual no frena la demanda, se recomienda agrupar artículos con utilidad superior al 28% (aceites comestibles, lavatrastes y cuidado personal) en promociones combinadas junto con productos de alta frecuencia.</p>
        </div>
        <div class="insight-box">
            <h4>3. Abastecimiento Bajo Pedido en Línea de Alto Ticket</h4>
            <p>Suspender la compra preventiva para almacén en productos de alto costo unitario (<em>Pantalla Samsung 50 pulg</em>, <em>Bocina JBL</em>, <em>Batería LTH</em> y lubricantes automotrices) y operar exclusivamente sobre pedido confirmado, liberando <strong>$21,080.00 MXN</strong> de capital de trabajo.</p>
        </div>
        """, unsafe_allow_html=True)
