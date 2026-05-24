import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path

BASE_DIR      = Path(__file__).parent
FICHERO       = BASE_DIR / "REPORTE_SITYCLETA_2025.xlsx"
RUTA_MODELO   = BASE_DIR / "modelo_sitycleta.pkl"
RUTA_FEATURES = BASE_DIR / "features_modelo.pkl"

st.set_page_config(page_title="Sítycleta Las Palmas 2025", page_icon="🚲", layout="wide")
st.markdown("""
<style>
.pred-box{background:linear-gradient(135deg,#1F4E79,#2E86C1);color:white;
border-radius:16px;padding:28px;text-align:center;margin:16px 0;}
.pred-number{font-size:3.5rem;font-weight:800;}
.pred-label{font-size:1rem;opacity:.85;margin-top:4px;}
</style>""", unsafe_allow_html=True)

MESES_N = ["Ene","Feb","Mar","Abr","May","Jun","Jul","Ago","Sep","Oct","Nov","Dic"]
DIAS_N  = ["Lunes","Martes","Miércoles","Jueves","Viernes","Sábado","Domingo"]

COORDS = {
    "Ayuntamiento":(28.1003,-15.4153),"Barranquillo Don Zoilo":(28.1012,-15.4191),
    "Base Naval":(28.1275,-15.4247),"C.C. El Muelle":(28.1342,-15.4289),
    "C.C. La Ballena (eléc.)":(28.1190,-15.4225),"C.C. La Minilla":(28.1060,-15.4250),
    "Cabildo de Gran Canaria":(28.1090,-15.4157),"Canódromo":(28.1175,-15.4210),
    "Castillo de la Luz":(28.1408,-15.4260),"Churruca":(28.1080,-15.4185),
    "Ciudad Deportiva":(28.0940,-15.4187),"Ciudad de la Justicia":(28.0972,-15.4150),
    "Estadio G.C. (eléc.)":(28.0985,-15.4192),"Gabinete Literario":(28.1080,-15.4145),
    "Hoya de la Plata":(28.0987,-15.4215),"IES Mesa y López":(28.1143,-15.4233),
    "Infecar (eléc.)":(28.0965,-15.4185),"Intercambiador Tamaraceite (eléc.)":(28.1580,-15.4278),
    "Intermodal El Rincón":(28.0945,-15.4157),"Las Canteras - Luis Morote":(28.1368,-15.4305),
    "León y Castillo":(28.1115,-15.4195),"Martín Chirino (eléc.)":(28.1350,-15.4295),
    "Mercado Central":(28.1080,-15.4148),"Obelisco":(28.1108,-15.4195),
    "Oficina Sítycleta (eléc.)":(28.1100,-15.4200),"Parque Santa Catalina":(28.1350,-15.4285),
    "Parque del Estadio Insular":(28.1010,-15.4187),"Paseo de Chil - Av. Escaleritas":(28.1130,-15.4170),
    "Piscina Julio Navarro":(28.1205,-15.4235),"Plaza Manuel Becerra":(28.1150,-15.4218),
    "Plaza San Agustín":(28.1075,-15.4140),"Plaza de América":(28.1365,-15.4295),
    "Plaza de España":(28.1085,-15.4162),"Plaza del Pilar":(28.1090,-15.4190),
    "Plazoleta de Farray":(28.0975,-15.4185),"Reyes Católicos":(28.1105,-15.4200),
    "Rotonda del Vigía (eléc.)":(28.1490,-15.4275),"San Cristóbal":(28.0855,-15.4225),
    "San Telmo":(28.1110,-15.4165),"Teatro Pérez Galdós":(28.1087,-15.4148),
    "Torre Woermann":(28.1338,-15.4290),"ULPGC - Biblioteca General":(28.1005,-15.4150),
    "ULPGC - CC. Básicas":(28.0995,-15.4148),"ULPGC - Ingeniería":(28.0990,-15.4158),
    "Vega de San José":(28.1040,-15.4185),"Villa de Zarauz":(28.1355,-15.4300),
}

@st.cache_data
def cargar_datos():
    xl = pd.ExcelFile(FICHERO)
    df_clima = pd.read_excel(xl, "Resumen_Clima")
    df_clima["fecha"] = pd.to_datetime(df_clima["fecha"])
    df_clima["dia_semana"]    = df_clima["fecha"].dt.dayofweek
    df_clima["es_fin_semana"] = df_clima["dia_semana"].isin([5,6]).astype(int)
    df_clima["semana_mes"]    = ((df_clima["fecha"].dt.day - 1) // 7) + 1
    df_clima["dia_mes"]       = df_clima["fecha"].dt.day
    df_clima["mes"]           = df_clima["fecha"].dt.month
    df_clima["trimestre"]     = df_clima["fecha"].dt.quarter
    df_clima["lluvia_binaria"]= (df_clima["Precip_mm"] > 0).astype(int)
    df_clima["lluvia_intensa"]= (df_clima["Precip_mm"] > 5).astype(int)
    df_clima["buen_tiempo"]   = ((df_clima["Temp_Media"]>17)&(df_clima["Precip_mm"]==0)&(df_clima["Horas_Sol"]>5)).astype(int)
    df_clima["rango_temp"]    = df_clima["Temp_Max"] - df_clima["Temp_Min"]

    df_det = pd.read_excel(xl, "Alquileres_Detalle")
    df_det["Start"] = pd.to_datetime(df_det["Start"])
    df_det["End"]   = pd.to_datetime(df_det["End"])
    df_det["hora"]         = df_det["Start"].dt.hour
    df_det["dia_semana"]   = df_det["Start"].dt.dayofweek
    df_det["mes"]          = df_det["Start"].dt.month
    df_det["franja"]       = pd.cut(df_det["hora"],bins=[-1,6,12,18,24],
                                    labels=["Madrugada","Mañana","Tarde","Noche"])
    df_det["circular"]     = (df_det["Rental place"]==df_det["Return place"]).astype(int)

    hojas_disp = [h for h in xl.sheet_names if h.startswith('Disponibilidad_Bases')]
    df_disp = pd.concat([pd.read_excel(xl, h) for h in hojas_disp], ignore_index=True)
    df_disp["Time stamp"] = pd.to_datetime(df_disp["Time stamp"])
    df_disp = df_disp.rename(columns={"Place number":"base_id","Time stamp":"timestamp","Free bikes":"bicis_libres"})
    df_disp["hora"] = df_disp["timestamp"].dt.hour

    df_for  = pd.read_excel(xl, "Usuarios_Foraneos")
    df_for["Start time"] = pd.to_datetime(df_for["Start time"])
    df_pais = pd.read_excel(xl, "Relacion_por_Pais")

    # Enriquecer df_clima con features derivadas de uso
    det_d = df_det.groupby(df_det["Start"].dt.normalize()).agg(
        duracion_media=("Minutos","mean"),
        pct_circular  =("circular","mean"),
    ).reset_index().rename(columns={"Start":"fecha"})
    df_clima = df_clima.merge(det_d, on="fecha", how="left")

    for_d = df_for.groupby(df_for["Start time"].dt.normalize()).size().reset_index(name="n_foraneos")
    for_d.columns = ["fecha","n_foraneos"]
    df_clima = df_clima.merge(for_d, on="fecha", how="left")
    df_clima["n_foraneos"]   = df_clima["n_foraneos"].fillna(0)
    df_clima["pct_foraneos"] = df_clima["n_foraneos"] / df_clima["Total_Alquileres"]

    return df_clima, df_det, df_disp, df_for, df_pais

@st.cache_resource
def cargar_modelo():
    if RUTA_MODELO.exists() and RUTA_FEATURES.exists():
        return joblib.load(RUTA_MODELO), joblib.load(RUTA_FEATURES)
    return None, None

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚲 Sítycleta LPA 2025")
    st.caption("Las Palmas de Gran Canaria")
    st.divider()
    if not FICHERO.exists():
        st.error(f"No se encuentra {FICHERO.name}"); st.stop()
    df_clima, df_det, df_disp, df_for, df_pais = cargar_datos()
    meses_disp = sorted(df_clima["fecha"].dt.strftime("%Y-%m").unique())
    mes_sel = st.selectbox("Filtrar por mes", ["Todos"] + meses_disp)
    modelo, features = cargar_modelo()
    st.divider()
    st.metric("Total alquileres", f"{len(df_det):,}")
    st.metric("Estaciones",       f"{df_det['Rental place'].nunique()}")
    st.metric("Foráneos",         f"{len(df_for):,}")
    if modelo: st.success("✅ Modelo cargado")
    else:       st.warning("⚠️ Modelo no encontrado")
    st.divider()
    st.caption("Máster IA & Big Data 2025/2026\nAnahel Ginés Delgado Almeida")

if mes_sel != "Todos":
    df_clima = df_clima[df_clima["fecha"].dt.strftime("%Y-%m")==mes_sel]
    df_det   = df_det[df_det["Start"].dt.strftime("%Y-%m")==mes_sel]
    df_disp  = df_disp[df_disp["timestamp"].dt.strftime("%Y-%m")==mes_sel]
    df_for   = df_for[df_for["Start time"].dt.strftime("%Y-%m")==mes_sel]

tab1,tab2,tab3,tab4,tab5,tab6 = st.tabs(["📊 Resumen","⏰ Horario","🗺️ Estaciones","🌍 Foráneos","🔮 Predictor","🗺 Mapa"])

# ── TAB 1 ─────────────────────────────────────────────────────────────────────
with tab1:
    periodo = "2025" if mes_sel=="Todos" else mes_sel
    st.markdown(f"## 📊 Resumen — Sítycleta Las Palmas {periodo}")
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total alquileres",  f"{len(df_det):,}")
    c2.metric("Media diaria",      f"{len(df_det)//max(len(df_clima),1):,}")
    c3.metric("Duración media",    f"{df_det['Minutos'].mean():.1f} min")
    c4.metric("Estaciones activas",f"{df_det['Rental place'].nunique()}")
    c5.metric("Foráneos",          f"{len(df_for):,} ({len(df_for)/max(len(df_det),1)*100:.1f}%)")
    st.divider()
    cl,cr = st.columns(2)
    with cl:
        fig = make_subplots(specs=[[{"secondary_y":True}]])
        fig.add_trace(go.Bar(x=df_clima["fecha"],y=df_clima["Total_Alquileres"],
                             name="Alquileres",marker_color="steelblue",opacity=0.8),secondary_y=False)
        fig.add_trace(go.Scatter(x=df_clima["fecha"],y=df_clima["Precip_mm"],
                                 name="Precipitación (mm)",line=dict(color="royalblue",dash="dot"),
                                 fill="tozeroy",fillcolor="rgba(65,105,225,0.15)"),secondary_y=True)
        fig.update_layout(title=f"Alquileres diarios y precipitación — {periodo}",height=350,
                          legend=dict(orientation="h",y=-0.2))
        st.plotly_chart(fig,use_container_width=True)
    with cr:
        fig = px.scatter(df_clima,x="Temp_Media",y="Total_Alquileres",
                         color="lluvia_binaria",color_discrete_map={0:"#22c55e",1:"#ef4444"},
                         title=f"Alquileres vs Temperatura — {periodo}",
                         hover_data=["fecha","Precip_mm","Horas_Sol"])
        fig.update_layout(height=350); st.plotly_chart(fig,use_container_width=True)
    cl2,cr2 = st.columns(2)
    with cl2:
        cols_c = ["Total_Alquileres","Temp_Media","Precip_mm","Horas_Sol","Humedad_Rel","dia_semana","es_fin_semana"]
        corr = df_clima[cols_c].corr().round(2)
        fig = px.imshow(corr,text_auto=True,color_continuous_scale="RdBu_r",zmin=-1,zmax=1,title="Correlaciones")
        fig.update_layout(height=380); st.plotly_chart(fig,use_container_width=True)
    with cr2:
        dias_nm = {0:"Lunes",1:"Martes",2:"Miércoles",3:"Jueves",4:"Viernes",5:"Sábado",6:"Domingo"}
        fig = px.box(df_det.assign(dia=df_det["dia_semana"].map(dias_nm)),
                     x="dia",y="Minutos",category_orders={"dia":list(dias_nm.values())},
                     title="Duración por día de semana",color_discrete_sequence=["steelblue"])
        fig.update_layout(height=380,yaxis_range=[0,120]); st.plotly_chart(fig,use_container_width=True)

# ── TAB 2 ─────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("## ⏰ Análisis horario")
    c1,c2 = st.columns(2)
    with c1:
        ah = df_det.groupby("hora").size().reset_index(name="alquileres")
        fig = px.bar(ah,x="hora",y="alquileres",title="Alquileres por hora",
                     color="alquileres",color_continuous_scale="Blues")
        fig.update_layout(height=350,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    with c2:
        piv = df_det.groupby(["dia_semana","hora"]).size().reset_index(name="n")
        pw  = piv.pivot(index="dia_semana",columns="hora",values="n").fillna(0)
        pw.index = ["Lun","Mar","Mié","Jue","Vie","Sáb","Dom"]
        fig = px.imshow(pw,color_continuous_scale="YlOrRd",title="Heatmap hora x día semana")
        fig.update_layout(height=350); st.plotly_chart(fig,use_container_width=True)
    c3,c4 = st.columns(2)
    with c3:
        dh = df_disp.groupby("hora")["bicis_libres"].mean().reset_index()
        fig = px.area(dh,x="hora",y="bicis_libres",title="Bicis disponibles medias por hora",
                      color_discrete_sequence=["#3b82f6"])
        fig.update_layout(height=330); st.plotly_chart(fig,use_container_width=True)
    with c4:
        fc = df_det["franja"].value_counts().reset_index()
        fc.columns = ["franja","alquileres"]
        fig = px.pie(fc,names="franja",values="alquileres",title="Distribución por franja",
                     color_discrete_sequence=px.colors.sequential.Blues_r)
        fig.update_layout(height=330); st.plotly_chart(fig,use_container_width=True)

# ── TAB 3 ─────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("## 🗺️ Estaciones")
    n_top = st.slider("Número de estaciones",5,30,15)
    c1,c2 = st.columns(2)
    with c1:
        to = df_det["Rental place"].value_counts().head(n_top).reset_index()
        to.columns = ["estacion","alquileres"]
        fig = px.bar(to.sort_values("alquileres"),x="alquileres",y="estacion",orientation="h",
                     title=f"Top {n_top} origen",color="alquileres",color_continuous_scale="Blues")
        fig.update_layout(height=500,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    with c2:
        td = df_det["Return place"].value_counts().head(n_top).reset_index()
        td.columns = ["estacion","alquileres"]
        fig = px.bar(td.sort_values("alquileres"),x="alquileres",y="estacion",orientation="h",
                     title=f"Top {n_top} destino",color="alquileres",color_continuous_scale="Greens")
        fig.update_layout(height=500,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    st.markdown("### 📡 Disponibilidad histórica de una base — 2025")
    base_sel = st.selectbox("Selecciona base",sorted(df_disp["base_id"].unique()))
    df_bs = df_disp[df_disp["base_id"]==base_sel].sort_values("timestamp")
    fig = px.line(df_bs,x="timestamp",y="bicis_libres",
                  title=f"Disponibilidad 2025 — Base {base_sel}",color_discrete_sequence=["steelblue"])
    fig.update_layout(height=350); st.plotly_chart(fig,use_container_width=True)

# ── TAB 4 ─────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown("## 🌍 Usuarios foráneos — 2025")
    c1,c2,c3 = st.columns(3)
    c1.metric("Total foráneos",  f"{len(df_for):,}")
    c2.metric("% sobre total",   f"{len(df_for)/max(len(df_det),1)*100:.1f}%")
    c3.metric("Países",          f"{df_for['PAÍS'].nunique()}")
    c1,c2 = st.columns(2)
    with c1:
        fig = px.bar(df_pais.sort_values("Total Alquileres",ascending=True).tail(20),
                     x="Total Alquileres",y="Pais",orientation="h",title="Alquileres por país 2025",
                     color="Total Alquileres",color_continuous_scale="Purples")
        fig.update_layout(height=500,showlegend=False); st.plotly_chart(fig,use_container_width=True)
    with c2:
        fig = px.pie(df_pais.sort_values("Total Alquileres",ascending=False).head(10),
                     names="Pais",values="Total Alquileres",title="Top 10 países",
                     color_discrete_sequence=px.colors.sequential.Purples_r)
        fig.update_layout(height=500); st.plotly_chart(fig,use_container_width=True)
    df_fh = df_for.copy(); df_fh["hora"] = pd.to_datetime(df_fh["Start time"]).dt.hour
    fh = df_fh.groupby("hora").size().reset_index(name="foraneos")
    lh = df_det.groupby("hora").size().reset_index(name="total")
    mh = fh.merge(lh,on="hora"); mh["locales"] = (mh["total"]-mh["foraneos"]).clip(lower=0)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=mh["hora"],y=mh["locales"],name="Locales",marker_color="steelblue"))
    fig.add_trace(go.Bar(x=mh["hora"],y=mh["foraneos"],name="Foráneos",marker_color="mediumpurple"))
    fig.update_layout(barmode="stack",title="Distribución horaria: locales vs foráneos — 2025",height=380)
    st.plotly_chart(fig,use_container_width=True)

# ── TAB 5: PREDICTOR ─────────────────────────────────────────────────────────
with tab5:
    st.markdown("## 🔮 Predictor de alquileres — Sítycleta Las Palmas 2025")
    st.caption("Introduce las condiciones del día para predecir el número de alquileres esperados.")
    col_form, col_res = st.columns([1,1])
    with col_form:
        st.markdown("### 📅 Fecha")
        ca,cb = st.columns(2)
        mes_p     = ca.selectbox("Mes",list(range(1,13)),index=5,format_func=lambda x:MESES_N[x-1])
        dia_mes_p = cb.selectbox("Día del mes",list(range(1,32)),index=14)
        dia_sem_p = st.selectbox("Día de la semana",list(range(7)),format_func=lambda x:DIAS_N[x])
        es_fs_p   = 1 if dia_sem_p >= 5 else 0
        sem_mes_p = (dia_mes_p - 1) // 7 + 1
        trim_p    = (mes_p - 1) // 3 + 1
        st.markdown("### 🌤️ Meteorología")
        temp_p    = st.slider("Temperatura media (°C)",10.0,32.0,18.0,0.1)
        prec_p    = st.slider("Precipitación (mm)",0.0,60.0,0.0,0.5)
        sol_p     = st.slider("Horas de sol",0.0,12.0,7.0,0.1)
        hum_p     = st.slider("Humedad relativa (%)",40,100,72)
        rang_p    = st.slider("Rango térmico (°C)",0.0,15.0,6.0,0.1)
        st.markdown("### 🚲 Contexto de uso")
        dur_p     = st.slider("Duración media esperada (min)",5.0,60.0,20.0,0.5)
        pct_for_p = st.slider("% usuarios foráneos esperado",0.0,0.5,0.10,0.01,format="%.2f")
        ll_bin_p  = 1 if prec_p > 0 else 0
        ll_int_p  = 1 if prec_p > 5 else 0
        bt_p      = 1 if (temp_p>17 and prec_p==0 and sol_p>5) else 0
        predecir  = st.button("🔮 Predecir alquileres",type="primary",use_container_width=True)

    with col_res:
        st.markdown("### 📈 Resultado")
        if predecir:
            fi = {
                "dia_semana":dia_sem_p,"es_fin_semana":es_fs_p,
                "semana_mes":sem_mes_p,"dia_mes":dia_mes_p,"mes":mes_p,"trimestre":trim_p,
                "Temp_Media":temp_p,"Precip_mm":prec_p,"Horas_Sol":sol_p,
                "Humedad_Rel":hum_p,"rango_temp":rang_p,
                "lluvia_binaria":ll_bin_p,"lluvia_intensa":ll_int_p,"buen_tiempo":bt_p,
                "duracion_media":dur_p,"pct_foraneos":pct_for_p,
            }
            if modelo:
                X_pred = pd.DataFrame([fi])[features]
                pred   = int(round(modelo.predict(X_pred)[0]))
                fuente = "Modelo RF entrenado con datos 2025"
            else:
                from sklearn.ensemble import RandomForestRegressor
                FEAT = list(fi.keys())
                df_m = df_clima[FEAT+["Total_Alquileres"]].dropna()
                rf_live = RandomForestRegressor(n_estimators=200,random_state=42).fit(df_m[FEAT],df_m["Total_Alquileres"])
                pred   = int(round(rf_live.predict(pd.DataFrame([fi]))[0]))
                fuente = "Modelo entrenado en vivo"
            media_h = int(df_clima["Total_Alquileres"].mean())
            dif     = pred - media_h
            pct     = dif / media_h * 100
            st.markdown(
                f"<div class='pred-box'><div class='pred-number'>{pred:,}</div>"
                f"<div class='pred-label'>alquileres estimados</div></div>",
                unsafe_allow_html=True)
            ca2,cb2 = st.columns(2)
            ca2.metric("Media histórica 2025",f"{media_h:,}")
            cb2.metric("Diferencia",f"{dif:+,}",delta=f"{pct:+.1f}%")
            st.write(f"**{dia_mes_p} {MESES_N[mes_p-1]} | {DIAS_N[dia_sem_p]} | {temp_p}°C | {prec_p}mm**")
            if bt_p:    st.success("☀️ Buen tiempo — alta demanda esperada")
            elif ll_int_p: st.error("🌧️ Lluvia intensa — baja demanda esperada")
            elif ll_bin_p: st.warning("🌦️ Lluvia leve — demanda moderada")
            st.caption(f"Fuente: {fuente}")
        else:
            fig = px.histogram(df_clima,x="Total_Alquileres",nbins=40,
                               title="Distribución histórica — Sítycleta 2025",
                               color_discrete_sequence=["steelblue"])
            fig.add_vline(x=df_clima["Total_Alquileres"].mean(),line_dash="dash",
                          line_color="red",annotation_text="Media 2025")
            fig.update_layout(height=380); st.plotly_chart(fig,use_container_width=True)
            st.info("👈 Rellena las condiciones del día y pulsa **Predecir**.")

# ── TAB 6: MAPA ───────────────────────────────────────────────────────────────
with tab6:
    st.markdown("## 🗺️ Mapa de actividad por estación — Sítycleta 2025")
    cf1,cf2 = st.columns(2)
    metrica = cf1.selectbox("Métrica",["Salidas","Llegadas","Balance (salidas-llegadas)"])
    franjas = cf2.multiselect("Franja horaria",["Madrugada","Mañana","Tarde","Noche"],
                               default=["Madrugada","Mañana","Tarde","Noche"])
    df_m = df_det.copy()
    if franjas: df_m = df_m[df_m["franja"].isin(franjas)]
    sal     = df_m["Rental place"].value_counts().rename("salidas")
    lle     = df_m["Return place"].value_counts().rename("llegadas")
    df_est  = pd.DataFrame({"salidas":sal,"llegadas":lle}).fillna(0)
    df_est["balance"] = df_est["salidas"] - df_est["llegadas"]
    col_v   = {"Salidas":"salidas","Llegadas":"llegadas","Balance (salidas-llegadas)":"balance"}[metrica]
    rows    = [{"estacion":e,"lat":COORDS[e][0],"lon":COORDS[e][1],
                "valor":row[col_v],"salidas":int(row["salidas"]),"llegadas":int(row["llegadas"])}
               for e,row in df_est.iterrows() if e in COORDS]
    df_geo  = pd.DataFrame(rows)
    if df_geo.empty:
        st.warning("Sin datos para las franjas seleccionadas.")
    else:
        cm1,cm2 = st.columns([3,1])
        with cm1:
            fig = px.scatter_mapbox(df_geo,lat="lat",lon="lon",
                                    size=df_geo["valor"].clip(lower=1),color="valor",
                                    hover_name="estacion",
                                    hover_data={"salidas":True,"llegadas":True,"lat":False,"lon":False},
                                    color_continuous_scale="YlOrRd",size_max=35,zoom=13,
                                    center={"lat":28.110,"lon":-15.420},
                                    mapbox_style="open-street-map",
                                    title=f"{metrica} — Sítycleta Las Palmas 2025",height=550)
            fig.update_layout(margin={"r":0,"t":40,"l":0,"b":0})
            st.plotly_chart(fig,use_container_width=True)
        with cm2:
            st.markdown("**Top 10**")
            t10 = df_geo.nlargest(10,"valor")[["estacion","valor"]]
            t10.columns = ["Estación",metrica]
            st.dataframe(t10.reset_index(drop=True),use_container_width=True)