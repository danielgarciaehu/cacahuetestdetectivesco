"""
app.py — Cacahuetes Detective Co.
Dashboard forense para detección de fraude en exámenes Moodle.

Ejecutar con:  streamlit run app.py
"""

import io
import textwrap

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analysis import load_csv, run_full_analysis

# ── Configuración de página ───────────────────────────────────────────────────

st.set_page_config(
    page_title="Cacahuetes Detective Co.",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS personalizado: estética ciberseguridad
st.markdown(
    """
    <style>
    /* Fondo y tipografía base */
    .stApp { background-color: #0D0D14; }
    h1, h2, h3 { color: #00D4AA; letter-spacing: 0.04em; }

    /* Tarjetas de métricas */
    div[data-testid="metric-container"] {
        background: #1A1A2E;
        border: 1px solid #00D4AA33;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="metric-container"] label {
        color: #00D4AA !important;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    div[data-testid="stMetricValue"] {
        color: #E0E0E0 !important;
        font-size: 1.8rem !important;
    }

    /* Alertas de riesgo */
    .risk-critical { color: #FF4B4B; font-weight: bold; }
    .risk-high     { color: #FFA500; font-weight: bold; }
    .risk-medium   { color: #FFD700; }
    .risk-low      { color: #00D4AA; }

    /* Bloques de código / narrativa */
    .detective-report {
        background: #13131F;
        border-left: 3px solid #00D4AA;
        padding: 16px 20px;
        font-family: monospace;
        font-size: 0.82rem;
        line-height: 1.6;
        color: #C8C8C8;
        white-space: pre-wrap;
        border-radius: 4px;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-size: 0.88rem;
        letter-spacing: 0.06em;
    }

    /* Separadores */
    hr { border-color: #00D4AA33; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Helpers de visualización ──────────────────────────────────────────────────

DARK = "plotly_dark"
PRIMARY = "#00D4AA"
DANGER = "#FF4B4B"
WARN = "#FFA500"
NEUTRAL = "#4A9EFF"

LEVEL_COLORS = {
    "🟢 Bajo": "#00D4AA",
    "🟡 Medio": "#FFD700",
    "🟠 Alto": "#FFA500",
    "🔴 Crítico": "#FF4B4B",
}


def risk_badge(score: float) -> str:
    if score >= 75:
        return f'<span class="risk-critical">🔴 {score:.0f}</span>'
    if score >= 50:
        return f'<span class="risk-high">🟠 {score:.0f}</span>'
    if score >= 25:
        return f'<span class="risk-medium">🟡 {score:.0f}</span>'
    return f'<span class="risk-low">🟢 {score:.0f}</span>'


def mini_bar(value: float, max_val: float = 100, color: str = PRIMARY) -> str:
    pct = min(value / max_val * 100, 100)
    return (
        f'<div style="background:#1A1A2E;border-radius:4px;height:6px;">'
        f'<div style="width:{pct:.0f}%;background:{color};height:6px;border-radius:4px;"></div>'
        f"</div>"
    )


@st.cache_data(show_spinner=False)
def cached_analysis(file_bytes: bytes) -> dict:
    """Analiza el CSV y cachea el resultado para no reprocesar al cambiar de pestaña."""
    buf = io.BytesIO(file_bytes)
    raw_df = load_csv(buf)
    return run_full_analysis(raw_df)


def build_excel(results: dict) -> bytes:
    """Genera un archivo Excel con múltiples hojas de resultados."""
    risk = results["risk_scores"]
    attempts = results["attempts"]
    ip_data = results["ip"]

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # Hoja 1: Risk scores
        export_risk = risk[[
            "user", "risk_score", "risk_level",
            "total_attempts", "total_quizzes",
            "speed_score", "sweep_score", "ip_score",
            "bot_score", "night_score", "concurrent_pairs",
        ]].copy()
        export_risk["risk_level"] = export_risk["risk_level"].astype(str)
        export_risk.to_excel(writer, sheet_name="Risk Scores", index=False)

        # Hoja 2: Intentos (con duración e IP)
        att_export = attempts[[
            "user", "quiz_display", "quiz_mod_id",
            "start_ts", "submit_ts", "duration_min",
            "start_ip", "submit_ip", "ip_changed",
        ]].copy()
        att_export["start_ts"] = att_export["start_ts"].astype(str)
        att_export["submit_ts"] = att_export["submit_ts"].astype(str)
        att_export.to_excel(writer, sheet_name="Intentos", index=False)

        # Hoja 3: IPs compartidas
        if len(ip_data["shared_ips"]) > 0:
            shared = ip_data["shared_ips"].copy()
            shared["users"] = shared["users"].apply(lambda x: " | ".join(x) if isinstance(x, list) else x)
            shared.to_excel(writer, sheet_name="IPs Compartidas", index=False)

        # Hoja 4: Stats por quiz
        quiz_stats = results["speed"]["quiz_stats"].copy()
        quiz_stats.to_excel(writer, sheet_name="Cuestionarios", index=False)

    return buf.getvalue()


def build_pdf_bytes(narrative: str) -> bytes:
    """Genera un PDF simple con el informe narrativo."""
    from fpdf import FPDF

    class PDF(FPDF):
        def header(self):
            self.set_font("Helvetica", "B", 13)
            self.set_text_color(0, 212, 170)
            self.cell(
                0, 10, "Cacahuetes Detective Co. | Informe Forense",
                align="C", new_x="LMARGIN", new_y="NEXT",
            )
            self.set_text_color(200, 200, 200)
            self.ln(2)

        def footer(self):
            self.set_y(-12)
            self.set_font("Helvetica", "I", 7)
            self.set_text_color(120, 120, 120)
            self.cell(0, 8, f"Página {self.page_no()}", align="C")

    pdf = PDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Courier", size=8)
    pdf.set_text_color(200, 200, 200)

    # Limpiamos caracteres no Latin-1 para el PDF
    safe = (
        narrative
        .replace("═", "=").replace("━", "-").replace("╔", "+")
        .replace("╚", "+").replace("╗", "+").replace("╝", "+")
        .replace("║", "|").replace("▸", ">").replace("→", "->")
        .encode("latin-1", errors="replace").decode("latin-1")
    )
    pdf.multi_cell(0, 4.2, text=safe)

    return bytes(pdf.output())


# ── Cabecera ──────────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='text-align:center;margin-bottom:0'>🔍 Cacahuetes Detective Co.</h1>"
    "<p style='text-align:center;color:#667;font-size:0.85rem;margin-top:4px'>"
    "Sistema forense de detección de fraude en exámenes Moodle</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ── Estado de sesión ──────────────────────────────────────────────────────────

if "results" not in st.session_state:
    st.session_state["results"] = None
if "selected_user" not in st.session_state:
    st.session_state["selected_user"] = None

# ── Pestaña 0: Upload inicial (si no hay datos cargados) ─────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📂  Carga y Resumen",
    "🔍  Usuarios Bajo Sospecha",
    "🌐  Análisis de IPs",
    "📋  Cuestionarios en Riesgo",
    "📄  El Caso + Exportar",
])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — CARGA Y RESUMEN
# ════════════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Cargar log de Moodle")
    st.caption(
        "Sube el CSV exportado desde Moodle (Administración del sitio → Informes → Registros). "
        "Máximo 300 MB. El procesamiento es chunked: no se carga todo en RAM a la vez."
    )

    uploaded = st.file_uploader(
        "Selecciona el archivo CSV",
        type=["csv"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        file_size_mb = uploaded.size / 1_048_576
        st.caption(f"Archivo: **{uploaded.name}** — {file_size_mb:.1f} MB")

        if file_size_mb > 150:
            st.warning(
                "⚠️ El archivo supera los 150 MB. En Streamlit Cloud puede haber problemas "
                "de memoria. Se recomienda ejecutar en local con `streamlit run app.py`."
            )

        # Leer bytes una vez
        file_bytes = uploaded.read()

        # Ejecutar análisis (cacheado por hash del contenido)
        status_placeholder = st.empty()
        progress_bar = st.progress(0)

        try:
            with st.spinner("Analizando... (la primera vez puede tardar según el tamaño del archivo)"):
                results = cached_analysis(file_bytes)
            st.session_state["results"] = results
            progress_bar.progress(1.0)
            status_placeholder.success("✅ Análisis completado. Explora las pestañas.")
        except Exception as e:
            st.error(f"❌ Error durante el análisis: {e}")
            st.stop()

    # ── Stats de resumen ──────────────────────────────────────────────────
    results = st.session_state.get("results")
    if results is None:
        st.info("👆 Sube un CSV para comenzar el análisis.")
        st.stop()

    stats = results["stats"]
    risk = results["risk_scores"]

    n_critical = int((risk["risk_score"] >= 75).sum())
    n_high = int(((risk["risk_score"] >= 50) & (risk["risk_score"] < 75)).sum())

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Eventos totales", f"{stats['n_events']:,}")
    col2.metric("Usuarios", f"{stats['n_users']:,}")
    col3.metric("Intentos de quiz", f"{stats['n_attempts']:,}")
    col4.metric("Cuestionarios", f"{stats['n_quizzes']}")
    col5.metric("Riesgo Crítico 🔴", n_critical)
    col6.metric("Riesgo Alto 🟠", n_high)

    st.caption(
        f"Período: {stats['date_min'].strftime('%d/%m/%Y %H:%M')} — "
        f"{stats['date_max'].strftime('%d/%m/%Y %H:%M')}"
    )

    st.markdown("---")

    # ── Mapa de calor de actividad ────────────────────────────────────────
    st.subheader("Mapa de calor de actividad")
    st.caption("Intensidad de eventos por hora del día y día de la semana.")

    df_clean = results["df"]
    heat_data = (
        df_clean.groupby(["weekday", "hour"])
        .size()
        .reset_index(name="n")
    )
    pivot = (
        heat_data.pivot(index="weekday", columns="hour", values="n")
        .reindex(range(7), fill_value=0)
        .reindex(columns=range(24), fill_value=0)
        .fillna(0)
    )
    pivot.index = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]
    pivot.columns = [f"{h:02d}h" for h in range(24)]

    fig_heat = px.imshow(
        pivot,
        color_continuous_scale="Viridis",
        template=DARK,
        labels={"x": "Hora", "y": "Día", "color": "Eventos"},
        title="Actividad por hora y día de la semana",
        aspect="auto",
    )
    fig_heat.update_layout(
        height=320,
        margin=dict(t=50, b=30, l=40, r=20),
        coloraxis_colorbar=dict(thickness=12),
    )
    st.plotly_chart(fig_heat, use_container_width=True)

    # ── Distribución de riesgo ────────────────────────────────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Distribución de niveles de riesgo")
        level_counts = (
            risk["risk_level"]
            .value_counts()
            .reindex(["🟢 Bajo", "🟡 Medio", "🟠 Alto", "🔴 Crítico"], fill_value=0)
        )
        fig_pie = px.pie(
            names=level_counts.index,
            values=level_counts.values,
            color=level_counts.index,
            color_discrete_map=LEVEL_COLORS,
            template=DARK,
            hole=0.45,
        )
        fig_pie.update_layout(height=300, margin=dict(t=20, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.subheader("Actividad diaria (intentos de quiz)")
        attempts = results["attempts"].copy()
        attempts["date"] = pd.to_datetime(attempts["start_ts"]).dt.date
        daily_counts = attempts.groupby("date").size().reset_index(name="attempts")
        fig_line = px.bar(
            daily_counts,
            x="date",
            y="attempts",
            template=DARK,
            color_discrete_sequence=[PRIMARY],
            labels={"date": "Fecha", "attempts": "Intentos"},
        )
        fig_line.update_layout(height=300, margin=dict(t=20, b=40, l=40, r=10))
        st.plotly_chart(fig_line, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — USUARIOS BAJO SOSPECHA
# ════════════════════════════════════════════════════════════════════════════

with tab2:
    results = st.session_state.get("results")
    if results is None:
        st.info("👆 Primero sube un archivo CSV en la pestaña **Carga y Resumen**.")
        st.stop()

    risk = results["risk_scores"]
    attempts = results["attempts"]

    st.subheader("Tabla de riesgo por usuario")
    st.caption(
        "Score compuesto 0-100. Haz clic en un nombre para ver el detalle completo."
    )

    # Filtros
    col_f1, col_f2, col_f3 = st.columns([1, 1, 2])
    with col_f1:
        min_score = st.slider("Score mínimo", 0, 100, 30, step=5)
    with col_f2:
        level_filter = st.multiselect(
            "Niveles",
            ["🟢 Bajo", "🟡 Medio", "🟠 Alto", "🔴 Crítico"],
            default=["🟠 Alto", "🔴 Crítico"],
        )
    with col_f3:
        sort_by = st.selectbox(
            "Ordenar por",
            ["risk_score", "speed_score", "sweep_score", "ip_score", "bot_score"],
            index=0,
        )

    display_risk = risk[
        (risk["risk_score"] >= min_score)
        & (risk["risk_level"].astype(str).isin(level_filter) if level_filter else True)
    ].sort_values(sort_by, ascending=False)

    # Tabla formateada
    table_cols = [
        "user", "risk_score", "risk_level",
        "total_attempts", "total_quizzes",
        "speed_score", "sweep_score", "ip_score",
        "bot_score", "night_score", "concurrent_pairs",
    ]
    display_table = display_risk[table_cols].copy()
    display_table["risk_level"] = display_table["risk_level"].astype(str)
    display_table.columns = [
        "Usuario", "Score", "Nivel",
        "Intentos", "Quizzes",
        "Velocidad", "Barrido", "IP",
        "Bot", "Nocturno", "Concurrentes",
    ]

    st.dataframe(
        display_table.head(200),
        use_container_width=True,
        hide_index=True,
        column_config={
            "Score": st.column_config.ProgressColumn(
                "Score Global", min_value=0, max_value=100, format="%.1f"
            ),
            "Velocidad": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            "Barrido": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            "IP": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
            "Bot": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f"),
        },
    )
    st.caption(f"{len(display_risk)} usuarios filtrados de {len(risk)} totales.")

    # ── Detalle de usuario ────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Detalle de usuario")

    user_list = display_risk["user"].tolist()
    selected_user = st.selectbox(
        "Selecciona un usuario para inspeccionar:",
        user_list if user_list else ["(ningún usuario en la selección actual)"],
        key="user_select",
    )

    if selected_user and selected_user != "(ningún usuario en la selección actual)":
        user_row = risk[risk["user"] == selected_user].iloc[0]
        user_atts = attempts[attempts["user"] == selected_user].sort_values("start_ts")

        # Métricas de cabecera
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("Score Global", f"{user_row['risk_score']:.1f}/100")
        sc2.metric("Intentos", int(user_row["total_attempts"]))
        sc3.metric("Quizzes distintos", int(user_row["total_quizzes"]))
        sc4.metric("Score Velocidad", f"{user_row['speed_score']:.0f}")
        sc5.metric("Score Barrido", f"{user_row['sweep_score']:.0f}")

        # ── Timeline de intentos ──────────────────────────────────────────
        st.markdown("#### Timeline de intentos de cuestionario")
        if len(user_atts) == 0:
            st.info("Este usuario no tiene intentos de quiz registrados.")
        else:
            gantt_data = user_atts.copy()
            gantt_data["IP cambió"] = gantt_data["ip_changed"].map({True: "Sí 🚨", False: "No"})
            gantt_data["Duración (min)"] = gantt_data["duration_min"].round(1)
            gantt_data["Inicio"] = gantt_data["start_ts"].astype(str)
            gantt_data["Fin"] = gantt_data["submit_ts"].astype(str)

            fig_gantt = px.timeline(
                gantt_data,
                x_start="start_ts",
                x_end="submit_ts",
                y="quiz_display",
                color="IP cambió",
                color_discrete_map={"Sí 🚨": DANGER, "No": PRIMARY},
                hover_data=["Duración (min)", "start_ip", "submit_ip"],
                template=DARK,
                labels={"quiz_display": "Cuestionario"},
            )
            fig_gantt.update_layout(
                height=max(250, len(user_atts["quiz_display"].unique()) * 35 + 80),
                margin=dict(t=20, b=40, l=10, r=10),
                showlegend=True,
            )
            st.plotly_chart(fig_gantt, use_container_width=True)

        # ── Duraciones vs población ───────────────────────────────────────
        st.markdown("#### Duración de intentos vs. población honesta")
        speed_enriched = results["speed"]["enriched"]
        user_dur = speed_enriched[speed_enriched["user"] == selected_user]

        if len(user_dur) > 0:
            quizzes_in_common = user_dur["quiz_mod_id"].dropna().unique()

            for qid in quizzes_in_common[:6]:  # máximo 6 quizzes en el gráfico
                pop = speed_enriched[
                    (speed_enriched["quiz_mod_id"] == qid)
                    & (speed_enriched["user"] != selected_user)
                    & (speed_enriched["duration_min"] <= 120)
                ]["duration_min"]
                user_q = user_dur[user_dur["quiz_mod_id"] == qid]["duration_min"]
                quiz_label = user_dur[user_dur["quiz_mod_id"] == qid]["quiz_display"].iloc[0]

                if len(pop) < 3:
                    continue

                fig_dist = go.Figure()
                fig_dist.add_trace(
                    go.Histogram(
                        x=pop,
                        name="Población",
                        opacity=0.65,
                        marker_color=NEUTRAL,
                        nbinsx=30,
                    )
                )
                for dur in user_q:
                    fig_dist.add_vline(
                        x=dur,
                        line_color=DANGER,
                        line_width=2,
                        annotation_text=f"{selected_user.split()[0]}: {dur:.0f} min",
                        annotation_position="top right",
                        annotation_font_color=DANGER,
                    )
                fig_dist.update_layout(
                    template=DARK,
                    title=f"{quiz_label} (n={len(pop)+len(user_q)} intentos)",
                    xaxis_title="Duración (min)",
                    yaxis_title="Intentos",
                    height=220,
                    margin=dict(t=40, b=30, l=30, r=10),
                )
                st.plotly_chart(fig_dist, use_container_width=True)

        # ── IPs usadas ────────────────────────────────────────────────────
        st.markdown("#### IPs utilizadas por este usuario")
        user_ips_df = results["ip"]["user_ips"]
        user_ip_row = user_ips_df[user_ips_df["user"] == selected_user]
        if len(user_ip_row) > 0:
            ips = user_ip_row.iloc[0]["ip_list"]
            ip_changes_in_atts = user_atts["ip_changed"].sum()
            st.markdown(
                f"**{len(ips)} IP(s) distintas** detectadas en el log total. "
                f"Cambios de IP **dentro de un mismo intento**: **{ip_changes_in_atts}**."
            )
            ip_df_display = pd.DataFrame({"Dirección IP": ips})
            st.dataframe(ip_df_display, hide_index=True, use_container_width=False)

            if ip_changes_in_atts > 0:
                st.warning(
                    "⚠️ Este usuario cambió de IP entre el inicio y el envío de al menos un intento. "
                    "Puede indicar CGNAT de operadora móvil, VPN, o uso compartido de cuenta."
                )

        # ── Intentos detallados ───────────────────────────────────────────
        st.markdown("#### Registro detallado de intentos")
        att_display = user_atts[[
            "quiz_display", "start_ts", "submit_ts",
            "duration_min", "start_ip", "submit_ip", "ip_changed",
        ]].copy()
        att_display.columns = [
            "Cuestionario", "Inicio", "Envío",
            "Duración (min)", "IP Inicio", "IP Envío", "IP cambió",
        ]
        att_display["Inicio"] = att_display["Inicio"].astype(str)
        att_display["Envío"] = att_display["Envío"].astype(str)
        att_display["Duración (min)"] = att_display["Duración (min)"].round(1)
        st.dataframe(att_display, hide_index=True, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANÁLISIS DE IPs
# ════════════════════════════════════════════════════════════════════════════

with tab3:
    results = st.session_state.get("results")
    if results is None:
        st.info("👆 Primero sube un archivo CSV en la pestaña **Carga y Resumen**.")
        st.stop()

    ip_data = results["ip"]
    shared_ips = ip_data["shared_ips"]
    user_ips_df = ip_data["user_ips"]
    ip_score_df = ip_data["scores"]

    # ── IPs compartidas entre múltiples usuarios ──────────────────────────
    st.subheader("IPs compartidas entre múltiples usuarios")
    st.caption(
        "Una IP con muchos usuarios puede indicar: aula/biblioteca, proxy corporativo, "
        "VPN de salida, CGNAT, o —en casos extremos— credenciales compartidas."
    )

    if len(shared_ips) == 0:
        st.success("No se detectaron IPs compartidas entre usuarios distintos.")
    else:
        top_ips = shared_ips.head(30).copy()
        top_ips["Usuarios (lista)"] = top_ips["users"].apply(
            lambda x: " | ".join(x[:8]) + ("…" if len(x) > 8 else "")
            if isinstance(x, list) else str(x)
        )

        fig_ip_bar = px.bar(
            top_ips,
            x="ip",
            y="n_users",
            color="n_users",
            color_continuous_scale="Reds",
            template=DARK,
            labels={"ip": "Dirección IP", "n_users": "Usuarios distintos"},
            title="Top IPs por número de usuarios",
            hover_data=["Usuarios (lista)"],
        )
        fig_ip_bar.update_layout(
            height=350,
            margin=dict(t=50, b=60, l=40, r=10),
            xaxis_tickangle=-45,
        )
        st.plotly_chart(fig_ip_bar, use_container_width=True)

        st.markdown("**Tabla completa de IPs compartidas:**")
        top_ips_table = top_ips[["ip", "n_users", "Usuarios (lista)"]].copy()
        top_ips_table.columns = ["IP", "Nº Usuarios", "Usuarios"]
        st.dataframe(top_ips_table, hide_index=True, use_container_width=True)

    st.markdown("---")

    # ── Usuarios con cambios de IP dentro de un intento ───────────────────
    st.subheader("Usuarios con cambios de IP intra-intento")
    st.caption(
        "El inicio y el envío del MISMO intento se registraron desde IPs distintas. "
        "Señal moderada: puede ser CGNAT, mobile handoff, o cuenta compartida."
    )

    ip_changed_users = ip_score_df[ip_score_df["attempts_ip_changed"] > 0].sort_values(
        "ip_change_rate", ascending=False
    )

    if len(ip_changed_users) == 0:
        st.success("Ningún usuario cambió de IP dentro de un mismo intento.")
    else:
        st.metric(
            "Usuarios con cambio intra-intento",
            len(ip_changed_users),
            delta=None,
        )
        display_ch = ip_changed_users[[
            "user", "attempts_ip_changed", "total", "ip_change_rate", "n_ips", "ip_score"
        ]].copy()
        display_ch["ip_change_rate"] = (display_ch["ip_change_rate"] * 100).round(1)
        display_ch.columns = [
            "Usuario", "Intentos c/cambio IP", "Total intentos",
            "% Intentos c/cambio", "IPs distintas", "Score IP"
        ]
        st.dataframe(display_ch, hide_index=True, use_container_width=True)

    st.markdown("---")

    # ── Usuarios con más IPs distintas ────────────────────────────────────
    st.subheader("Usuarios con más IPs distintas (total del período)")
    top_n_ips = user_ips_df.sort_values("n_ips", ascending=False).head(30)

    fig_user_ips = px.bar(
        top_n_ips,
        x="user",
        y="n_ips",
        template=DARK,
        color="n_ips",
        color_continuous_scale="Blues",
        labels={"user": "Usuario", "n_ips": "IPs distintas"},
        title="Top usuarios por número de IPs distintas",
    )
    fig_user_ips.update_layout(
        height=350,
        margin=dict(t=50, b=120, l=40, r=10),
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig_user_ips, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 4 — CUESTIONARIOS EN RIESGO
# ════════════════════════════════════════════════════════════════════════════

with tab4:
    results = st.session_state.get("results")
    if results is None:
        st.info("👆 Primero sube un archivo CSV en la pestaña **Carga y Resumen**.")
        st.stop()

    quiz_stats = results["speed"]["quiz_stats"]
    attempts = results["attempts"]
    sweep_daily = results["sweep"]["daily"]

    st.subheader("Estadísticas por cuestionario")
    st.caption(
        "Cuestionarios ordenados por la brecha entre la duración mediana general "
        "y la duración mínima detectada (mayor brecha = mayor riesgo de extracción)."
    )

    quiz_extended = quiz_stats.copy()

    # Calcular nº de intentos ultra-rápidos por quiz
    submin = (
        attempts[attempts["duration_min"] <= 0]
        .groupby("quiz_mod_id")
        .size()
        .reset_index(name="sub_minute_attempts")
    )
    quiz_extended = quiz_extended.merge(submin, on="quiz_mod_id", how="left")
    quiz_extended["sub_minute_attempts"] = quiz_extended["sub_minute_attempts"].fillna(0).astype(int)

    # Nº usuarios únicos que hicieron cada quiz
    unique_users = (
        attempts.groupby("quiz_mod_id")["user"]
        .nunique()
        .reset_index(name="unique_users_att")
    )
    quiz_extended = quiz_extended.merge(unique_users, on="quiz_mod_id", how="left")

    # Min duración global de ese quiz
    min_dur = (
        attempts.groupby("quiz_mod_id")["duration_min"]
        .min()
        .reset_index(name="min_dur_recorded")
    )
    quiz_extended = quiz_extended.merge(min_dur, on="quiz_mod_id", how="left")

    quiz_extended["riesgo_brecha"] = (
        (quiz_extended["median_min"] - quiz_extended["min_dur_recorded"])
        .clip(lower=0)
        .round(1)
    )

    quiz_display_table = quiz_extended[[
        "quiz_display", "quiz_mod_id", "n", "unique_users_att",
        "median_min", "p10_min", "min_dur_recorded",
        "sub_minute_attempts", "riesgo_brecha",
    ]].sort_values("riesgo_brecha", ascending=False)

    quiz_display_table.columns = [
        "Nombre quiz", "ID Módulo", "Total intentos", "Usuarios únicos",
        "Mediana (min)", "P10 (min)", "Mínimo registrado",
        "Intentos <1 min", "Brecha riesgo (min)",
    ]
    quiz_display_table["Mediana (min)"] = quiz_display_table["Mediana (min)"].round(1)
    quiz_display_table["P10 (min)"] = quiz_display_table["P10 (min)"].round(1)
    quiz_display_table["Mínimo registrado"] = quiz_display_table["Mínimo registrado"].round(1)

    st.dataframe(
        quiz_display_table,
        hide_index=True,
        use_container_width=True,
        column_config={
            "Brecha riesgo (min)": st.column_config.ProgressColumn(
                min_value=0,
                max_value=float(quiz_display_table["Brecha riesgo (min)"].max() or 1),
                format="%.1f",
            ),
            "Intentos <1 min": st.column_config.NumberColumn(format="%d"),
        },
    )

    st.markdown("---")

    # ── Barras: mediana vs mínimo ──────────────────────────────────────────
    st.subheader("Comparativa: Duración mediana vs. mínimo registrado (Top 20)")

    top_quizzes = quiz_display_table.head(20).copy()

    fig_compare = go.Figure()
    fig_compare.add_trace(
        go.Bar(
            x=top_quizzes["Nombre quiz"],
            y=top_quizzes["Mediana (min)"],
            name="Mediana población",
            marker_color=NEUTRAL,
        )
    )
    fig_compare.add_trace(
        go.Bar(
            x=top_quizzes["Nombre quiz"],
            y=top_quizzes["Mínimo registrado"],
            name="Mínimo registrado",
            marker_color=DANGER,
        )
    )
    fig_compare.update_layout(
        template=DARK,
        barmode="group",
        height=380,
        margin=dict(t=20, b=120, l=50, r=10),
        xaxis_tickangle=-45,
        yaxis_title="Minutos",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_compare, use_container_width=True)

    st.markdown("---")

    # ── Cuestionarios más barridos ────────────────────────────────────────
    st.subheader("Cuestionarios más barridos (muchos intentos por usuario en un día)")

    quiz_sweep = (
        attempts.copy()
        .assign(date=lambda x: pd.to_datetime(x["start_ts"]).dt.date)
        .groupby(["user", "quiz_mod_id", "date"])
        .size()
        .reset_index(name="attempts_that_day")
    )
    quiz_top_sweep = (
        quiz_sweep.groupby("quiz_mod_id")["attempts_that_day"]
        .max()
        .reset_index(name="max_daily_per_user")
    )
    quiz_top_sweep = quiz_top_sweep.merge(
        quiz_stats[["quiz_mod_id", "quiz_display", "n"]], on="quiz_mod_id", how="left"
    ).sort_values("max_daily_per_user", ascending=False).head(20)

    fig_sweep = px.bar(
        quiz_top_sweep,
        x="quiz_display",
        y="max_daily_per_user",
        template=DARK,
        color="max_daily_per_user",
        color_continuous_scale="Oranges",
        labels={
            "quiz_display": "Cuestionario",
            "max_daily_per_user": "Máx. intentos/usuario/día",
        },
        title="Cuestionarios más repetidos en un día por un mismo usuario",
        hover_data=["n"],
    )
    fig_sweep.update_layout(
        height=350,
        margin=dict(t=50, b=120, l=40, r=10),
        xaxis_tickangle=-45,
    )
    st.plotly_chart(fig_sweep, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# TAB 5 — EL CASO + EXPORTAR
# ════════════════════════════════════════════════════════════════════════════

with tab5:
    results = st.session_state.get("results")
    if results is None:
        st.info("👆 Primero sube un archivo CSV en la pestaña **Carga y Resumen**.")
        st.stop()

    narrative = results["narrative"]

    # ── El Caso ────────────────────────────────────────────────────────────
    st.subheader("📜 El Caso")
    st.caption(
        "Informe policial-forense generado automáticamente basado en los hallazgos del análisis."
    )
    st.markdown(
        f'<div class="detective-report">{narrative}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Exportar ───────────────────────────────────────────────────────────
    st.subheader("📥 Exportar resultados")

    col_dl1, col_dl2 = st.columns(2)

    with col_dl1:
        st.markdown("**Excel — Informe completo (4 hojas)**")
        st.caption("Risk Scores · Intentos · IPs Compartidas · Estadísticas de Quiz")
        try:
            excel_bytes = build_excel(results)
            st.download_button(
                label="⬇️ Descargar Excel",
                data=excel_bytes,
                file_name="cacahuetes_informe.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error generando Excel: {e}")

    with col_dl2:
        st.markdown("**PDF — Informe narrativo 'El Caso'**")
        st.caption("Versión imprimible del informe policial-forense")
        try:
            pdf_bytes = build_pdf_bytes(narrative)
            st.download_button(
                label="⬇️ Descargar PDF",
                data=pdf_bytes,
                file_name="cacahuetes_el_caso.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Error generando PDF: {e}")

    st.markdown("---")

    # ── Top sospechosos en detalle ─────────────────────────────────────────
    st.subheader("🚨 Resumen rápido — Top 10 sospechosos")

    risk = results["risk_scores"]
    attempts = results["attempts"]
    top10 = risk.head(10)

    for _, row in top10.iterrows():
        if row["risk_score"] < 20:
            break
        user = row["user"]
        score = row["risk_score"]
        level = str(row["risk_level"])
        user_atts = attempts[attempts["user"] == user]

        with st.expander(
            f"{level}  {user}  —  Score: {score:.0f}/100  "
            f"({int(row['total_attempts'])} intentos, {int(row['total_quizzes'])} quizzes)"
        ):
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Velocidad", f"{row['speed_score']:.0f}")
            c2.metric("Barrido", f"{row['sweep_score']:.0f}")
            c3.metric("IP", f"{row['ip_score']:.0f}")
            c4.metric("Bot", f"{row['bot_score']:.0f}")
            c5.metric("Nocturno", f"{row['night_score']:.0f}")

            # Explicación textual generada dinámicamente
            explanation_parts = []

            if row["speed_score"] >= 40:
                sub_n = int((user_atts["duration_min"] <= 0).sum())
                min_d = user_atts["duration_min"].min()
                if sub_n > 0:
                    explanation_parts.append(
                        f"⚡ **Velocidad anómala**: {sub_n} intento(s) completados en menos de 1 minuto. "
                        f"El más rápido: **{min_d:.1f} min**."
                    )
                else:
                    explanation_parts.append(
                        f"⚡ **Velocidad anómala**: mínimo de **{min_d:.1f} min** por intento, "
                        f"notablemente por debajo de la mediana poblacional."
                    )

            if row["sweep_score"] >= 40:
                n_q = int(row["total_quizzes"])
                n_a = int(row["total_attempts"])
                explanation_parts.append(
                    f"🗂️ **Barrido de contenido**: {n_q} cuestionarios distintos en {n_a} intentos totales. "
                    f"Patrón compatible con extracción masiva de preguntas."
                )

            if row["ip_score"] >= 40:
                ip_ch = int(user_atts["ip_changed"].sum())
                user_ip_data = results["ip"]["user_ips"]
                n_ips = user_ip_data[user_ip_data["user"] == user]["n_ips"].values
                n_ips_val = int(n_ips[0]) if len(n_ips) > 0 else "?"
                if ip_ch > 0:
                    explanation_parts.append(
                        f"🌐 **Anomalía de IP**: cambio de IP en {ip_ch} intento(s). "
                        f"{n_ips_val} IPs distintas en total. "
                        f"Puede indicar CGNAT, VPN, o cuenta compartida."
                    )

            conc = int(row.get("concurrent_pairs", 0))
            if conc > 0:
                explanation_parts.append(
                    f"🔀 **Sesiones concurrentes**: {conc} pareja(s) de intentos con "
                    f"intervalos de tiempo solapados. Señal fuerte de acceso simultáneo "
                    f"desde dos dispositivos/personas."
                )

            if row["bot_score"] >= 40:
                bot_row = results["bot"]
                if len(bot_row) > 0 and "user" in bot_row.columns:
                    bot_info = bot_row[bot_row["user"] == user]
                    if len(bot_info) > 0:
                        cv = bot_info.iloc[0]["cv_interval"]
                        mean_i = bot_info.iloc[0]["mean_interval_min"]
                        explanation_parts.append(
                            f"🤖 **Regularidad robótica**: coeficiente de variación de "
                            f"intervalos = {cv:.2f} (humano típico > 0.5). "
                            f"Intervalo medio entre intentos: {mean_i:.1f} min."
                        )

            if row["night_score"] >= 40:
                explanation_parts.append(
                    f"🌙 **Actividad nocturna**: el {row['night_score']:.0f}% de su "
                    f"actividad ocurre entre las 23:00 y las 06:00."
                )

            if not explanation_parts:
                explanation_parts.append(
                    "ℹ️ Score moderado basado en combinación de señales menores. "
                    "Revisar manualmente."
                )

            for part in explanation_parts:
                st.markdown(part)

            # Últimos intentos del usuario
            st.markdown("**Últimos intentos:**")
            recent = user_atts.sort_values("start_ts", ascending=False).head(5)[[
                "quiz_display", "start_ts", "duration_min", "start_ip", "submit_ip", "ip_changed"
            ]].copy()
            recent["start_ts"] = recent["start_ts"].astype(str)
            recent["duration_min"] = recent["duration_min"].round(1)
            recent.columns = ["Quiz", "Inicio", "Duración (min)", "IP Inicio", "IP Envío", "IP cambió"]
            st.dataframe(recent, hide_index=True, use_container_width=True)
