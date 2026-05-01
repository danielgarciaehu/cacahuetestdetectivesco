"""
analysis.py — Motor de detección forense para Cacahuetes Detective Co.

Procesa logs de Moodle y detecta 6 patrones de fraude:
  1. Velocidad anómala (completar quizzes mucho más rápido que la población)
  2. Barrido de contenido (muchos cuestionarios distintos en poco tiempo)
  3. Anomalías de IP (cambios dentro de un intento, IPs compartidas)
  4. Actividad nocturna desproporcionada (00:00-06:00 y 23:00)
  5. Regularidad robótica (coeficiente de variación de intervalos muy bajo)
  6. Sesiones concurrentes (intentos solapados en tiempo → posible cuenta compartida)
"""

import io
import re
import numpy as np
import pandas as pd
from datetime import timedelta

# ── Constantes ───────────────────────────────────────────────────────────────

ADMIN_USER = "Agustín Odriozola Kent"
DATE_FMT = "%d/%m/%Y %H:%M"
EVENT_START = "Ha comenzado el intento"
EVENT_SUBMIT = "Intento enviado"
CHUNK_SIZE = 50_000

WEEKDAY_ES = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


# ── Carga de CSV ─────────────────────────────────────────────────────────────

def load_csv(file_obj, progress_cb=None):
    """
    Lee el CSV en bloques de 50k filas para no saturar RAM.
    progress_cb(fracción 0-1) se llama en cada bloque.
    Prueba UTF-8, UTF-8-BOM y Latin-1 automáticamente.
    """
    chunks = []
    last_error = None

    for enc in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            file_obj.seek(0)
            reader = pd.read_csv(
                file_obj,
                chunksize=CHUNK_SIZE,
                dtype=str,
                na_values=["-"],
                keep_default_na=False,
                encoding=enc,
            )
            for i, chunk in enumerate(reader):
                chunks.append(chunk)
                if progress_cb:
                    # Estimamos progreso; el total exacto no se conoce de antemano
                    progress_cb(min(0.05 + i * 0.03, 0.85))
            break
        except (UnicodeDecodeError, pd.errors.ParserError) as e:
            last_error = e
            chunks = []
            continue

    if not chunks:
        raise ValueError(
            f"No se pudo leer el CSV. Comprueba el formato y la codificación. "
            f"Último error: {last_error}"
        )

    df = pd.concat(chunks, ignore_index=True)
    if progress_cb:
        progress_cb(1.0)
    return df


# ── Preprocesado ─────────────────────────────────────────────────────────────

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpia columnas, parsea timestamps, extrae IDs y nombres de quiz.
    Filtra al administrador y filas sin usuario real.
    """
    df = df.copy()

    # Normalizar nombres de columna (quitar comillas y espacios)
    df.columns = [c.strip().strip('"') for c in df.columns]

    rename_map = {
        "Hora": "ts",
        "Nombre completo del usuario": "user",
        "Usuario afectado": "affected_user",
        "Contexto del evento": "context",
        "Componente": "component",
        "Nombre evento": "event",
        "Descripción": "desc",
        "Origen": "origin",
        "Dirección IP": "ip",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Timestamp
    df["ts"] = pd.to_datetime(df["ts"], format=DATE_FMT, errors="coerce")
    df = df[df["ts"].notna()].copy()

    # Filtrar admin y filas sin usuario
    df = df[df["user"].notna() & (df["user"] != ADMIN_USER)].copy()

    # IDs extraídos de la descripción en inglés
    df["quiz_mod_id"] = df["desc"].str.extract(
        r"course module id '(\d+)'", expand=False
    )
    df["attempt_id"] = df["desc"].str.extract(
        r"attempt with id '(\d+)'", expand=False
    )

    # Nombre del quiz desde "Contexto del evento" → "Cuestionario: NOMBRE"
    raw_name = df["context"].str.extract(r"^Cuestionario:\s*(.+)$", expand=False).str.strip()
    df["quiz_name"] = raw_name.fillna("—")

    df["hour"] = df["ts"].dt.hour
    df["date"] = df["ts"].dt.date
    df["weekday"] = df["ts"].dt.weekday  # 0=Lun … 6=Dom

    return df


# ── Extracción de intentos ───────────────────────────────────────────────────

def extract_attempts(df: pd.DataFrame) -> pd.DataFrame:
    """
    Empareja cada 'Ha comenzado el intento' con su 'Intento enviado'
    usando attempt_id como clave.  Calcula duración y si la IP cambió.
    """
    q = df[df["component"] == "Cuestionario"].copy()

    starts = (
        q[q["event"] == EVENT_START][
            ["ts", "user", "attempt_id", "quiz_mod_id", "quiz_name", "ip"]
        ]
        .rename(columns={"ts": "start_ts", "ip": "start_ip"})
        .dropna(subset=["attempt_id"])
    )

    submits = (
        q[q["event"] == EVENT_SUBMIT][
            ["ts", "user", "attempt_id", "quiz_mod_id", "ip"]
        ]
        .rename(columns={"ts": "submit_ts", "ip": "submit_ip"})
        .dropna(subset=["attempt_id"])
    )

    # Un intento puede tener varios eventos de inicio (recarga); usar el primero
    starts = starts.sort_values("start_ts").groupby("attempt_id").first().reset_index()
    # Un intento puede resubmitirse; usar el último
    submits = submits.sort_values("submit_ts").groupby("attempt_id").last().reset_index()

    att = pd.merge(starts, submits, on="attempt_id", how="inner", suffixes=("", "_sub"))

    # Limpiar columnas duplicadas del merge
    for col in [c for c in att.columns if c.endswith("_sub")]:
        att.drop(columns=[col], inplace=True)

    att["duration_min"] = (
        (att["submit_ts"] - att["start_ts"]).dt.total_seconds() / 60
    )

    # Duraciones negativas = datos corruptos
    att = att[att["duration_min"] >= 0].copy()

    att["ip_changed"] = (
        att["start_ip"].notna()
        & att["submit_ip"].notna()
        & (att["start_ip"] != att["submit_ip"])
    )

    # Nombre de display para quizzes genéricos "Responder"
    generic = att["quiz_name"].isin(["Responder", "—", ""])
    att["quiz_display"] = att["quiz_name"].copy()
    att.loc[generic, "quiz_display"] = "Quiz #" + att.loc[generic, "quiz_mod_id"].fillna("?")

    return att.reset_index(drop=True)


# ── Detector 1: Velocidad anómala ────────────────────────────────────────────

def detect_speed(attempts: pd.DataFrame):
    """
    Compara duración de cada intento con la distribución poblacional del mismo quiz.
    Requiere ≥5 observaciones por quiz para estadísticas fiables.
    """
    quiz_stats = (
        attempts.groupby("quiz_mod_id")
        .agg(
            n=("attempt_id", "count"),
            median_min=("duration_min", "median"),
            p10_min=("duration_min", lambda x: np.percentile(x, 10) if len(x) >= 5 else np.nan),
            p5_min=("duration_min", lambda x: np.percentile(x, 5) if len(x) >= 5 else np.nan),
            quiz_display=("quiz_display", "first"),
        )
        .reset_index()
    )
    valid_quizzes = quiz_stats[quiz_stats["n"] >= 5]["quiz_mod_id"]

    enriched = attempts.merge(
        quiz_stats[["quiz_mod_id", "median_min", "p10_min", "p5_min"]],
        on="quiz_mod_id",
        how="left",
    )

    # Speed ratio: cuántas veces más rápido que la mediana
    enriched["speed_ratio"] = (
        enriched["median_min"] / enriched["duration_min"].clip(lower=0.5)
    ).clip(upper=50)

    enriched["below_p10"] = (
        enriched["quiz_mod_id"].isin(valid_quizzes)
        & (enriched["duration_min"] < enriched["p10_min"])
    )
    enriched["below_p5"] = (
        enriched["quiz_mod_id"].isin(valid_quizzes)
        & (enriched["duration_min"] < enriched["p5_min"])
    )
    enriched["sub_minute"] = enriched["duration_min"] <= 0

    user_speed = (
        enriched.groupby("user")
        .agg(
            total=("attempt_id", "count"),
            sub_minute=("sub_minute", "sum"),
            below_p10=("below_p10", "sum"),
            below_p5=("below_p5", "sum"),
            avg_speed_ratio=("speed_ratio", "mean"),
            min_dur=("duration_min", "min"),
            quizzes=("quiz_mod_id", "nunique"),
        )
        .reset_index()
    )
    user_speed["sub_min_pct"] = user_speed["sub_minute"] / user_speed["total"]
    user_speed["below_p10_pct"] = user_speed["below_p10"] / user_speed["total"]

    # Score 0-100: intentos sub-minuto ponderan mucho (claramente anómalo)
    user_speed["speed_score"] = (
        user_speed["sub_min_pct"] * 55
        + user_speed["below_p10_pct"] * 25
        + (user_speed["avg_speed_ratio"].clip(upper=10) / 10 * 20)
    ).clip(0, 100).round(1)

    return user_speed, enriched, quiz_stats


# ── Detector 2: Barrido de contenido ─────────────────────────────────────────

def detect_sweep(attempts: pd.DataFrame):
    """
    Detecta usuarios que visitan muchos cuestionarios DISTINTOS en poco tiempo.
    El patrón de extractor: amplitud > profundidad.
    """
    atts = attempts.copy()
    atts["date"] = pd.to_datetime(atts["start_ts"]).dt.date

    daily = (
        atts.groupby(["user", "date"])
        .agg(
            quizzes_per_day=("quiz_mod_id", "nunique"),
            attempts_per_day=("attempt_id", "count"),
            span_hours=(
                "start_ts",
                lambda x: (x.max() - x.min()).total_seconds() / 3600,
            ),
        )
        .reset_index()
    )

    # También detectamos ventana de 2 horas: más granular que el día completo
    atts_sorted = atts.sort_values("start_ts")
    window_results = []
    for user, grp in atts_sorted.groupby("user"):
        grp = grp.reset_index(drop=True)
        max_q = 0
        max_a = 0
        for i in range(len(grp)):
            t0 = grp.loc[i, "start_ts"]
            window = grp[grp["start_ts"] >= t0 - timedelta(hours=2)]
            q = window["quiz_mod_id"].nunique()
            a = len(window)
            if q > max_q:
                max_q = q
            if a > max_a:
                max_a = a
        window_results.append({
            "user": user,
            "max_quizzes_2h": max_q,
            "max_attempts_2h": max_a,
        })
    window_df = pd.DataFrame(window_results)

    sweep = (
        daily.groupby("user")
        .agg(
            max_quizzes_day=("quizzes_per_day", "max"),
            max_attempts_day=("attempts_per_day", "max"),
            total_days=("date", "nunique"),
        )
        .reset_index()
    )
    sweep = sweep.merge(window_df, on="user", how="left")

    # Score: amplitud (distintos quizzes) es la señal principal
    sweep["sweep_score"] = (
        (sweep["max_quizzes_2h"].fillna(0).clip(upper=15) / 15 * 60)
        + (sweep["max_attempts_2h"].fillna(0).clip(upper=30) / 30 * 40)
    ).clip(0, 100).round(1)

    return sweep, daily


# ── Detector 3: Anomalías de IP ───────────────────────────────────────────────

def detect_ip_anomalies(attempts: pd.DataFrame, df: pd.DataFrame):
    """
    Detecta:
    - Cambios de IP dentro del mismo intento (inicio ≠ envío)
    - IPs compartidas entre múltiples usuarios
    - Usuarios con muchas IPs distintas
    """
    ip_change = (
        attempts.groupby("user")
        .agg(
            attempts_ip_changed=("ip_changed", "sum"),
            total=("attempt_id", "count"),
        )
        .reset_index()
    )
    ip_change["ip_change_rate"] = ip_change["attempts_ip_changed"] / ip_change["total"]

    # Todas las IPs por usuario en el log completo
    user_ips = (
        df[df["ip"].notna()]
        .groupby("user")["ip"]
        .apply(lambda x: sorted(set(x)))
        .reset_index()
        .rename(columns={"ip": "ip_list"})
    )
    user_ips["n_ips"] = user_ips["ip_list"].apply(len)

    # IPs compartidas entre varios usuarios
    ip_users = (
        df[df["ip"].notna()]
        .groupby("ip")["user"]
        .apply(lambda x: sorted(set(x)))
        .reset_index()
        .rename(columns={"user": "users"})
    )
    ip_users["n_users"] = ip_users["users"].apply(len)
    ip_users = ip_users[ip_users["n_users"] > 1].sort_values("n_users", ascending=False)

    # Score
    ip_score = ip_change.merge(user_ips[["user", "n_ips"]], on="user", how="left")
    ip_score["ip_score"] = (
        ip_score["ip_change_rate"] * 55
        + (ip_score["n_ips"].fillna(1).clip(upper=8) / 8 * 45)
    ).clip(0, 100).round(1)

    return ip_score, ip_users, user_ips


# ── Detector 4: Actividad nocturna ───────────────────────────────────────────

def detect_night_activity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fracción de eventos del usuario entre las 23:00 y las 06:00.
    """
    is_night = df["hour"].isin(list(range(0, 6)) + [23])
    night = (
        df[is_night].groupby("user").size().reset_index(name="night_events")
    )
    total = df.groupby("user").size().reset_index(name="total_events")

    merged = total.merge(night, on="user", how="left").fillna({"night_events": 0})
    merged["night_pct"] = merged["night_events"] / merged["total_events"].clip(lower=1)
    merged["night_score"] = (merged["night_pct"] * 100).clip(0, 100).round(1)

    return merged


# ── Detector 5: Regularidad robótica ─────────────────────────────────────────

def detect_bot_regularity(attempts: pd.DataFrame) -> pd.DataFrame:
    """
    CV (coeficiente de variación) de los intervalos entre inicios consecutivos.
    Un bot tiene CV ≈ 0; un humano tiene CV > 0.5.
    Solo aplica a usuarios con ≥5 intentos.
    """
    records = []
    for user, grp in attempts.groupby("user"):
        if len(grp) < 5:
            continue
        grp = grp.sort_values("start_ts")
        intervals = grp["start_ts"].diff().dt.total_seconds().dropna() / 60
        if len(intervals) < 4:
            continue
        mean_i = intervals.mean()
        std_i = intervals.std()
        cv = (std_i / mean_i) if mean_i > 0 else 1.0
        records.append(
            {
                "user": user,
                "n_attempts": len(grp),
                "mean_interval_min": round(mean_i, 1),
                "std_interval_min": round(std_i, 1),
                "cv_interval": round(cv, 3),
            }
        )

    if not records:
        return pd.DataFrame(
            columns=[
                "user",
                "n_attempts",
                "mean_interval_min",
                "std_interval_min",
                "cv_interval",
                "bot_score",
            ]
        )

    bot_df = pd.DataFrame(records)
    # Score: CV bajo + muchos intentos = sospechoso
    bot_df["bot_score"] = (
        (1 - bot_df["cv_interval"].clip(0, 2) / 2) * 65
        + (bot_df["n_attempts"].clip(upper=20) / 20 * 35)
    ).clip(0, 100).round(1)

    return bot_df


# ── Detector 6: Sesiones concurrentes ────────────────────────────────────────

def detect_concurrent_sessions(attempts: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta intentos cuyo intervalo [start, submit] se solapa con otro del mismo usuario.
    Señal fuerte de credenciales compartidas: dos personas usando la cuenta a la vez.
    Solo corre si hay < 200k intentos (protección de rendimiento).
    """
    if len(attempts) > 200_000:
        return pd.DataFrame(columns=["user", "concurrent_pairs"])

    records = []
    for user, grp in attempts.groupby("user"):
        if len(grp) < 2:
            continue
        grp = grp.sort_values("start_ts").reset_index(drop=True)
        pairs = 0
        for i in range(len(grp) - 1):
            # Ordenados por start; el solapamiento ocurre si submit[i] > start[i+1]
            if grp.loc[i, "submit_ts"] > grp.loc[i + 1, "start_ts"]:
                pairs += 1
        if pairs > 0:
            records.append({"user": user, "concurrent_pairs": pairs})

    return pd.DataFrame(records) if records else pd.DataFrame(
        columns=["user", "concurrent_pairs"]
    )


# ── Score compuesto ──────────────────────────────────────────────────────────

def compute_risk_scores(
    speed_df,
    sweep_df,
    ip_df,
    night_df,
    bot_df,
    concurrent_df,
    attempts,
) -> pd.DataFrame:
    """Combina los 6 módulos en un score de riesgo 0-100 por usuario."""
    meta = (
        attempts.groupby("user")
        .agg(
            total_attempts=("attempt_id", "count"),
            total_quizzes=("quiz_mod_id", "nunique"),
            first_seen=("start_ts", "min"),
            last_seen=("submit_ts", "max"),
        )
        .reset_index()
    )
    risk = meta.copy()

    for src_df, col in [
        (speed_df, "speed_score"),
        (sweep_df, "sweep_score"),
        (ip_df, "ip_score"),
        (night_df, "night_score"),
    ]:
        if col in src_df.columns:
            risk = risk.merge(src_df[["user", col]], on="user", how="left")

    if len(bot_df) > 0 and "bot_score" in bot_df.columns:
        risk = risk.merge(bot_df[["user", "bot_score"]], on="user", how="left")
    else:
        risk["bot_score"] = 0.0

    if len(concurrent_df) > 0 and "concurrent_pairs" in concurrent_df.columns:
        risk = risk.merge(
            concurrent_df[["user", "concurrent_pairs"]], on="user", how="left"
        )
    else:
        risk["concurrent_pairs"] = 0

    score_cols = [
        "speed_score",
        "sweep_score",
        "ip_score",
        "night_score",
        "bot_score",
        "concurrent_pairs",
    ]
    for col in score_cols:
        if col not in risk.columns:
            risk[col] = 0.0
        risk[col] = risk[col].fillna(0.0)

    # Score ponderado
    risk["risk_score"] = (
        risk["speed_score"] * 0.28
        + risk["sweep_score"] * 0.28
        + risk["ip_score"] * 0.20
        + risk["bot_score"] * 0.12
        + risk["night_score"] * 0.08
        + (risk["concurrent_pairs"].clip(upper=5) / 5) * 4.0
    ).round(1)

    risk["risk_level"] = pd.cut(
        risk["risk_score"],
        bins=[-0.1, 25, 50, 75, 100.1],
        labels=["🟢 Bajo", "🟡 Medio", "🟠 Alto", "🔴 Crítico"],
    )

    return risk.sort_values("risk_score", ascending=False).reset_index(drop=True)


# ── Informe narrativo ────────────────────────────────────────────────────────

def generate_narrative(df: pd.DataFrame, attempts: pd.DataFrame, risk: pd.DataFrame) -> str:
    """Genera el informe policial-forense 'El Caso'."""
    n_events = len(df)
    n_users = df["user"].nunique()
    n_atts = len(attempts)
    n_quizzes = attempts["quiz_mod_id"].nunique()
    d_min = df["ts"].min().strftime("%d/%m/%Y")
    d_max = df["ts"].max().strftime("%d/%m/%Y")

    high_risk = risk[risk["risk_score"] >= 50]
    critical = risk[risk["risk_score"] >= 75]

    lines = [
        "=" * 62,
        "  CACAHUETES DETECTIVE CO.  |  INFORME FORENSE DIGITAL",
        "=" * 62,
        "",
        f"  Periodo analizado : {d_min} - {d_max}",
        f"  Eventos procesados: {n_events:,}",
        f"  Usuarios analizados: {n_users:,}",
        f"  Intentos de quiz : {n_atts:,}",
        f"  Cuestionarios distintos: {n_quizzes}",
        f"  Usuarios riesgo ALTO/CRITICO: {len(high_risk)}",
        f"  Usuarios riesgo CRITICO: {len(critical)}",
        "",
        "-" * 62,
        "  CASOS DESTACADOS",
        "-" * 62,
        "",
    ]

    for _, row in risk.head(7).iterrows():
        if row["risk_score"] < 30:
            break
        user = row["user"]
        score = row["risk_score"]
        level = str(row["risk_level"])
        n_a = int(row["total_attempts"])
        n_q = int(row["total_quizzes"])
        user_atts = attempts[attempts["user"] == user]

        signals = []
        if row["speed_score"] >= 40:
            sub_n = int((user_atts["duration_min"] <= 0).sum())
            min_d = user_atts["duration_min"].min()
            if sub_n > 0:
                signals.append(
                    f"{sub_n} intento(s) completado(s) en menos de 1 minuto"
                )
            else:
                signals.append(
                    f"velocidad anomala (minimo {min_d:.0f} min/intento)"
                )

        if row["sweep_score"] >= 40:
            signals.append(
                f"barrido de {n_q} cuestionarios distintos"
            )

        if row["ip_score"] >= 40:
            n_ip_ch = int(user_atts["ip_changed"].sum())
            if n_ip_ch > 0:
                signals.append(f"IP cambio en {n_ip_ch} intento(s)")

        conc = int(row.get("concurrent_pairs", 0))
        if conc > 0:
            signals.append(
                f"{conc} pareja(s) de intentos solapados en tiempo"
                " (posible cuenta compartida)"
            )

        if row["bot_score"] >= 40:
            signals.append("intervalos entre intentos con regularidad robotica")

        if row["night_score"] >= 40:
            pct = row["night_score"]
            signals.append(f"actividad nocturna elevada ({pct:.0f}% de sus eventos)")

        signal_str = " | ".join(signals) if signals else "patron multivariable atipico"

        lines += [
            f"  Usuario : {user}",
            f"  Riesgo  : {level} (score {score}/100)",
            f"  Actividad: {n_a} intentos en {n_q} cuestionario(s)",
            f"  Senales : {signal_str}.",
            "",
        ]

    lines += [
        "-" * 62,
        "  METODOLOGIA",
        "-" * 62,
        "",
        "  Score ponderado de 6 modulos (0-100 cada uno):",
        "    28% Velocidad (vs. distribucion poblacional del mismo quiz)",
        "    28% Barrido   (amplitud de cuestionarios por unidad de tiempo)",
        "    20% IPs       (cambios intra-intento + IPs compartidas)",
        "    12% Bots      (coeficiente de variacion de intervalos)",
        "     8% Nocturnidad (fraccion de actividad nocturna)",
        "     4% Sesiones concurrentes",
        "",
        "  ADVERTENCIA: Score alto NO implica culpabilidad automatica.",
        "  Revisar manualmente antes de actuar. Falsos positivos posibles:",
        "  CGNAT movil, VPN, estudio intensivo legitimo, aula compartida.",
        "",
        "=" * 62,
    ]

    return "\n".join(lines)


# ── Analisis completo ────────────────────────────────────────────────────────

def run_full_analysis(df: pd.DataFrame, progress_cb=None) -> dict:
    """
    Ejecuta todos los detectores en orden y devuelve un dict con todos los resultados.
    progress_cb(mensaje: str, fraccion: float) se llama en cada paso.
    """

    def step(msg, pct):
        if progress_cb:
            progress_cb(msg, pct)

    step("Preprocesando datos...", 0.08)
    df_clean = preprocess(df)

    step("Extrayendo intentos de cuestionario...", 0.18)
    attempts = extract_attempts(df_clean)

    if len(attempts) == 0:
        raise ValueError(
            "No se encontraron intentos de cuestionario en el CSV. "
            "Comprueba que el archivo contiene logs de Moodle con el formato correcto."
        )

    step("Analizando velocidad de respuesta...", 0.32)
    speed_df, speed_enriched, quiz_stats = detect_speed(attempts)

    step("Detectando barridos de contenido...", 0.46)
    sweep_df, daily_df = detect_sweep(attempts)

    step("Analizando anomalias de IP...", 0.57)
    ip_score_df, ip_users_df, user_ips_df = detect_ip_anomalies(attempts, df_clean)

    step("Detectando actividad nocturna...", 0.66)
    night_df = detect_night_activity(df_clean)

    step("Analizando regularidad de patrones...", 0.75)
    bot_df = detect_bot_regularity(attempts)

    step("Detectando sesiones concurrentes...", 0.84)
    concurrent_df = detect_concurrent_sessions(attempts)

    step("Calculando scores de riesgo globales...", 0.92)
    risk_scores = compute_risk_scores(
        speed_df, sweep_df, ip_score_df, night_df, bot_df, concurrent_df, attempts
    )

    step("Generando informe narrativo...", 0.97)
    narrative = generate_narrative(df_clean, attempts, risk_scores)

    step("Analisis completado.", 1.0)

    return {
        "df": df_clean,
        "attempts": attempts,
        "risk_scores": risk_scores,
        "speed": {
            "user_scores": speed_df,
            "enriched": speed_enriched,
            "quiz_stats": quiz_stats,
        },
        "sweep": {"user_scores": sweep_df, "daily": daily_df},
        "ip": {
            "scores": ip_score_df,
            "shared_ips": ip_users_df,
            "user_ips": user_ips_df,
        },
        "night": night_df,
        "bot": bot_df,
        "concurrent": concurrent_df,
        "narrative": narrative,
        "stats": {
            "n_events": len(df_clean),
            "n_users": df_clean["user"].nunique(),
            "n_attempts": len(attempts),
            "n_quizzes": attempts["quiz_mod_id"].nunique(),
            "date_min": df_clean["ts"].min(),
            "date_max": df_clean["ts"].max(),
        },
    }
