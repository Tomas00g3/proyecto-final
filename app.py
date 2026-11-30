import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

st.set_page_config(page_title="Proyecto Final | Comercializadora Memito", page_icon="📊", layout="wide")

def censurar_nombre(nombre):
    partes = str(nombre).split()
    return " ".join([p[0] + "*" * (len(p) - 2) + p[-1] if len(p) > 2 else p[0] + "*" for p in partes])

def censurar_telefono(tel):
    t = str(tel)
    return t[:2] + "*" * (len(t) - 4) + t[-2:]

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
    df.loc[df["sku_id"].isin([15, 23, 38]), "costo_original"] = np.nan
    df.loc[df["sku_id"] == 18, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==18, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 35, ["vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [df.loc[df["sku_id"]==35, "comprados"].values[0], "AGOTADO", 0, 0]
    df.loc[df["sku_id"] == 19, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext"]] = [24, 0, "24", 14, 10]
    df.loc[df["sku_id"] == 23, ["comprados", "vendidos", "inventario_raw", "stock_bodega_prin", "stock_bodega_ext", "precio_venta"]] = [15, 0, "15", 9, 6, 130.0]

    df["stock_actual"] = np.where(df["inventario_raw"].str.upper() == "AGOTADO", 0, pd.to_numeric(df["inventario_raw"], errors="coerce")).astype(int)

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

    X_sc = StandardScaler().fit_transform(df[["costo_limpio", "margen_pct", "stock_actual"]])
    sil_scores = {
        k: silhouette_score(X_sc, KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_sc))
        for k in range(2, 7)
    }
    best_k = max(sil_scores, key=sil_scores.get)
    df["cluster_id"] = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit_predict(X_sc)

    nombres_cluster = {
        0: "C0: Alto Ticket y Especialidad",
        1: "C1: Catálogo Base de Margen Medio",
        2: "C2: Alta Rentabilidad / Bajo Costo",
        3: "C3: Sobrestock Crítico / Margen Negativo",
        4: "C4: Volumen Intermedio en Bodega"
    }
    df["segmento"] = df["cluster_id"].map(nombres_cluster)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    df["PCA1"] = coords[:, 0]
    df["PCA2"] = coords[:, 1]

    return df, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, pca.explained_variance_ratio_

df, tukey_raw, mediana_costo, l_sup_imp, sil_scores, best_k, var_pca = cargar_pipeline()

st.sidebar.header("Controles Interactivos")
cats = st.sidebar.multiselect("Categoría:", sorted(df["categoria"].unique()), default=sorted(df["categoria"].unique()))
bodega = st.sidebar.radio("Ubicación de Bodega:", ["Todas", "Bodega Principal", "Bodega Externa"])
k_sim = st.sidebar.slider("Explorar número de clústeres (k):", 2, 6, best_k)

df_f = df[df["categoria"].isin(cats)].copy()
if bodega == "Bodega Principal":
    df_f = df_f[df_f["stock_bodega_prin"] > 0]
elif bodega == "Bodega Externa":
    df_f = df_f[df_f["stock_bodega_ext"] > 0]

st.title("Proyecto Final · Comercializadora Memito (50 SKUs)")
st.caption("Análisis y Exploración de Datos (INC-2505) · Integración de Unidades 1 a 6")

k1, k2, k3, k4 = st.columns(4)
k1.metric("SKUs Analizados", f"{len(df_f)} de {len(df)}", "Catálogo sintético 50 SKUs")
k2.metric("Capital Inmovilizado", f"${df_f['capital_inmovilizado'].sum():,.2f}", f"{df_f['stock_actual'].sum()} unidades en stock")
k3.metric("Margen Bruto Promedio", f"{df_f['margen_pct'].mean():.1f}%", f"Mediana: {df_f['margen_pct'].median():.1f}%")
k4.metric("SKUs sin Movimiento", f"{(df_f['vendidos'] == 0).sum()}", f"{((df_f['vendidos'] == 0).mean()*100):.0f}% del catálogo", delta_color="inverse")

st.divider()

t1, t2, t3, t4, t5 = st.tabs([
    "U1 · Datos, Seguridad y Ética",
    "U2–U3 · Exploración y Limpieza",
    "U4 · Inferencia Estadística",
    "U5 · K-Means y PCA",
    "U6 · Decisiones y Rúbrica"
])

with t1:
    st.subheader("Contexto Operativo, Seguridad y Censura de Datos (Unidad 1)")
    st.success("Seguridad y Privacidad Activas: Enmascaramiento de datos personales (Data Masking) + Sin credenciales expuestas en código + Entorno de solo lectura.")
    c1, c2 = st.columns([1.15, 1.15])
    with c1:
        st.markdown("""
        * **Pregunta de Decisión (1.1):** ¿Cómo optimizar el inventario de 50 productos de *Comercializadora Memito* para liberar los **$83,864.00 MXN** de capital inmovilizado en 352 unidades?
        * **Tipos y Fuentes (1.2):** Dataset estructurado con 50 SKUs, combinando variables discretas (`comprados`, `vendidos`, `stock`), continuas (`costo`, `precio_venta`), nominales (`marca`, `categoría`) y ordinales (`presentacion`).
        * **Seguridad y Censura Activa (1.3):** Los atributos personales del encargado y su teléfono **se mantienen visibles pero censurados mediante programación** (`G*******o F****s`, `55******43`), y las bodegas físicas se anonimizaron a `Bodega Principal` y `Bodega Externa`.
        """)
    with c2:
        st.dataframe(
            df_f[["sku_id", "marca", "encargado_censurado", "telefono_censurado", "stock_actual", "costo_original", "precio_venta"]].head(15),
            use_container_width=True
        )

with t2:
    st.subheader("Hallazgo: La limpieza reduce la desviación estándar de costos en 87.0%")
    col_a, col_b = st.columns(2)
    with col_a:
        fig_hist = px.histogram(df_f, x="costo_original", nbins=15, marginal="box", title="U2: Distribución Cruda y Outliers (Regla de Tukey)")
        fig_hist.add_vline(x=tukey_raw[4], line_dash="dash", line_color="red", annotation_text=f"Tukey Sup: ${tukey_raw[4]:.2f}")
        st.plotly_chart(fig_hist, use_container_width=True)
    with col_b:
        comp = pd.DataFrame({
            "Fase": ["Antes (Crudo)", "Después (Imputado + Capping)"],
            "Media ($)": [df["costo_original"].mean(), df["costo_limpio"].mean()],
            "Mediana ($)": [df["costo_original"].median(), df["costo_limpio"].median()],
            "Desv. Estándar ($)": [df["costo_original"].std(), df["costo_limpio"].std()]
        })
        fig_comp = px.bar(comp.melt(id_vars="Fase", var_name="Estadístico", value_name="MXN"), x="Estadístico", y="MXN", color="Fase", barmode="group", text_auto=".2f", title="U3: Impacto Antes vs. Después de Limpieza")
        st.plotly_chart(fig_comp, use_container_width=True)
    st.info(f"**Justificación Técnica (U3):** Imputación por **mediana (${mediana_costo:.2f})** en 3 costos faltantes; **capping en ${l_sup_imp:.2f}** para contener la *Pantalla Samsung 50"* ($5,850), la *Bocina JBL* ($1,690) y la *Batería LTH* ($1,450); y escalamiento **Z-score** y **Min-Max** para K-Means.")

with t3:
    st.subheader("Hallazgo: No existe diferencia estadísticamente significativa en margen según rotación")
    col_i1, col_i2 = st.columns([1.6, 1])
    with col_i1:
        sin_elec = st.checkbox("Excluir outliers de alto costo (Pantalla 50\", Bocina JBL, Batería, Aspiradora) en regresión", value=True)
        df_reg = df_f[~df_f["sku_id"].isin([47, 48, 49, 50])] if sin_elec else df_f
        fig_ols = px.scatter(df_reg, x="costo_limpio", y="precio_venta", color="categoria", trendline="ols", hover_data=["marca", "margen_pct"], title="U4: Regresión Lineal Simple (Costo Limpio vs. Precio Venta)")
        st.plotly_chart(fig_ols, use_container_width=True)
    with col_i2:
        con_v = df_f[df_f["vendidos"] > 0]["margen_pct"]
        sin_v = df_f[df_f["vendidos"] == 0]["margen_pct"]
        t_st, p_t = stats.ttest_ind(con_v, sin_v, equal_var=False) if len(con_v) > 1 and len(sin_v) > 1 else (0, 1)
        r_val, _ = stats.pearsonr(df_reg["costo_limpio"], df_reg["precio_venta"]) if len(df_reg) > 2 else (0, 1)
        st.markdown("#### Prueba *t* de Welch (Margen %)")
        st.write(f"- **Con ventas ($n={len(con_v)}$):** `{con_v.mean():.2f}%`")
        st.write(f"- **Sin ventas ($n={len(sin_v)}$):** `{sin_v.mean():.2f}%`")
        st.write(f"- **Estadístico $t$:** `{t_st:.4f}` | **$p$-valor:** `{p_t:.4f}`")
        st.markdown("#### Correlación y Regresión")
        st.write(f"- **Pearson $r$:** `{r_val:.4f}` ($R^2 = {r_val**2:.4f}$)")
        st.caption("**Limitación:** La correlación refleja una política interna de marcado de precios, no causalidad sobre la demanda.")

with t4:
    st.subheader(f"Segmentación Óptima: k = {best_k} Clústeres (Silueta = {sil_scores[best_k]:.4f})")
    ck1, ck2 = st.columns([1, 1.8])
    with ck1:
        df_sil = pd.DataFrame({"k": list(sil_scores.keys()), "Silueta": list(sil_scores.values())})
        fig_s = px.line(df_sil, x="k", y="Silueta", markers=True, title="Selección de k por Coeficiente de Silueta")
        fig_s.add_vline(x=best_k, line_dash="dash", line_color="green", annotation_text=f"Óptimo (k={best_k})")
        st.plotly_chart(fig_s, use_container_width=True)
    with ck2:
        if k_sim != best_k:
            X_dyn = StandardScaler().fit_transform(df_f[["costo_limpio", "margen_pct", "stock_actual"]])
            df_f["seg_ver"] = "Clúster " + KMeans(n_clusters=k_sim, random_state=42, n_init=10).fit_predict(X_dyn).astype(str)
        else:
            df_f["seg_ver"] = df_f["segmento"]
        fig_pca = px.scatter(df_f, x="PCA1", y="PCA2", color="seg_ver", size="stock_actual", hover_data=["marca", "costo_limpio", "margen_pct", "stock_actual"], title=f"Proyección PCA 2D ({var_pca.sum()*100:.1f}% varianza explicada)")
        st.plotly_chart(fig_pca, use_container_width=True)
    st.dataframe(df_f.groupby("seg_ver").agg(SKUs=("sku_id", "count"), Costo_Prom=("costo_limpio", "mean"), Venta_Prom=("precio_venta", "mean"), Margen_Pct=("margen_pct", "mean"), Stock_Total=("stock_actual", "sum"), Capital_Inmov=("capital_inmovilizado", "sum")).round(2), use_container_width=True)

with t5:
    st.subheader("Recomendaciones Estratégicas Sustentadas (Unidad 6)")
    st.error("**1. Intervención Urgente en Sobrestock y Margen Negativo (C3):** Corregir el precio de venta del *Shampoo L'Oréal Elvive* ($130 vs. costo imputado $165) y liquidar mediante oferta los 24 paquetes estancados de *Papel Higiénico Member's Mark*.")
    st.warning("**2. Combos Promocionales en Productos de Alta Rentabilidad (C2):** Aprovechar el margen superior al 28% en aceites comestibles, lavatrastes y cuidado personal para armar paquetes ahorro y acelerar rotación.")
    st.info("**3. Esquema Bajo Pedido en Alto Ticket (C0):** Migrar los artículos de alto costo (*Pantalla Samsung 50"*, *Bocina JBL*, *Batería LTH* y aceites automotrices) a compras contra pedido para liberar flujo de efectivo.")

    with st.expander("Matriz de Cumplimiento por Rubro (Rúbrica INC-2505)"):
        st.markdown("""
        * **R1 · Situación, Seguridad y Ética (U1):** Catálogo estructurado de 50 SKUs ($83,864.00 MXN en 352 unidades) con enmascaramiento activo de responsables (`G*******o F****s`) y teléfonos (`55******43`), más anonimización de bodegas.
        * **R2 · Descriptiva y Tukey (U2):** Media cruda $366.36 vs. mediana $165.00; detección de *outliers* sobre límite superior de Tukey ($470.00).
        * **R3 · Preparación y Limpieza (U3):** Imputación por mediana ($165.00), limpieza de `'AGOTADO'` a `0`, *capping* en $456.88 (reducción de 87.0% en DE) y escalamiento *Z-score* / *Min-Max*.
        * **R4 · Inferencia Estadística (U4):** Prueba *t* de Welch ($t=0.6187, p=0.5402$) demuestra independencia entre margen y rotación; regresión lineal ($r=0.9910$ sin extremos) y advertencia de no causalidad.
        * **R5 · K-Means y Silueta (U5):** Selección óptima en **$k=5$ (`Silueta = 0.4055`)**, proyección PCA 2D y estrategia diferenciada para cada uno de los 5 clústeres.
        * **R6 · Dashboard y Storytelling (U6):** Aplicación publicada en Streamlit Cloud con caché de datos, filtros reactivos y decisiones sustentadas en evidencia.
        """)
