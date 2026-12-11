import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import duckdb
import re
from pathlib import Path

# ==========================================
# CONFIGURAÇÃO DA PÁGINA
# ==========================================
st.set_page_config(
    page_title="Monitor Climático Agrícola MS | CEMTEC",
    page_icon="🌡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ARQUIVO_PARQUET = Path("base_consolidada/cemtec_ms_blindado.parquet")
ARQUIVO_DUCKDB = Path("base_consolidada/cemtec_ms.duckdb")

MESES_NOMES = {
    1: "Janeiro", 2: "Fevereiro", 3: "Março", 4: "Abril",
    5: "Maio", 6: "Junho", 7: "Julho", 8: "Agosto",
    9: "Setembro", 10: "Outubro", 11: "Novembro", 12: "Dezembro",
}

PALETA_QUENTE = [
    "#7f0000", "#d7301f", "#fc8d59", "#b30000",
    "#e34a33", "#fdbb84", "#99000d", "#fdae6b",
    "#cc4c02", "#ec7014", "#fe9929", "#8c2d04",
]


def limpar_nome_municipio(nome) -> str:
    if pd.isna(nome):
        return ""
    s = str(nome).upper()
    s = re.sub(r"\*+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


# ==========================================
# CARREGAMENTO E CACHE DOS DADOS
# ==========================================
@st.cache_data
def carregar_dados():
    df = pd.read_parquet(ARQUIVO_PARQUET)
    df["data"] = pd.to_datetime(df["data"])
    df["municipio_limpo"] = df["municipio_base"].apply(limpar_nome_municipio)

    df_mun = (
        df.groupby(["municipio_limpo", "data"], as_index=False)
        .agg(
            temp_max_c=("temp_max_c", "max"),
            temp_min_c=("temp_min_c", "min"),
            chuva_mm=("chuva_mm", "max"),
        )
        .rename(columns={"municipio_limpo": "municipio_base"})
        .sort_values(["municipio_base", "data"])
        .reset_index(drop=True)
    )

    df_est_cad = pd.DataFrame()
    if ARQUIVO_DUCKDB.exists():
        try:
            con = duckdb.connect(str(ARQUIVO_DUCKDB), read_only=True)
            df_est_cad = con.execute("SELECT * FROM estacoes").df()
            con.close()
        except Exception:
            pass

    df["estacao_limpa"] = df["estacao"].apply(limpar_nome_municipio)
    est_med = (
        df.groupby(["municipio_limpo", "estacao_limpa"], as_index=False)
        .agg(
            codigo_estacao=("codigo_estacao", "first"),
            rede=("rede", "first"),
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            altitude_m=("altitude_m", "first"),
            anos_monitorados=("data", lambda s: s.dt.year.nunique()),
        )
        .rename(columns={"municipio_limpo": "municipio_base", "estacao_limpa": "estacao"})
    )

    if not df_est_cad.empty:
        df_est_cad["municipio_base"] = df_est_cad["municipio_base"].apply(limpar_nome_municipio)
        df_est_cad["estacao_cadastro"] = df_est_cad["estacao_cadastro"].apply(limpar_nome_municipio)
        cols_cad = [
            c for c in [
                "municipio_base", "estacao_cadastro", "codigo_estacao",
                "rede", "latitude", "longitude", "altitude_m", "localizacao_fisica"
            ]
            if c in df_est_cad.columns
        ]
        cad_extra = df_est_cad[cols_cad].rename(columns={"estacao_cadastro": "estacao"})
        est_full = pd.merge(
            est_med,
            cad_extra,
            on=["municipio_base", "estacao"],
            how="outer",
            suffixes=("", "_cad"),
        )
        for col in ["codigo_estacao", "rede", "latitude", "longitude", "altitude_m"]:
            if f"{col}_cad" in est_full.columns:
                est_full[col] = est_full[f"{col}_cad"].combine_first(est_full[col])
                est_full.drop(columns=[f"{col}_cad"], inplace=True)
        if "localizacao_fisica" not in est_full.columns:
            est_full["localizacao_fisica"] = est_full["estacao"]
        else:
            est_full["localizacao_fisica"] = est_full["localizacao_fisica"].fillna(est_full["estacao"])
    else:
        est_full = est_med.copy()
        est_full["localizacao_fisica"] = est_full["estacao"]

    est_full["anos_monitorados"] = est_full["anos_monitorados"].fillna(0).astype(int)
    est_full["coordenadas_gps"] = np.where(
        est_full["latitude"].notna() & est_full["longitude"].notna(),
        est_full["latitude"].round(5).astype(str) + ", " + est_full["longitude"].round(5).astype(str),
        "Não informada",
    )
    est_full["google_maps_url"] = np.where(
        est_full["latitude"].notna() & est_full["longitude"].notna(),
        "https://www.google.com/maps?q="
        + est_full["latitude"].round(6).astype(str)
        + ","
        + est_full["longitude"].round(6).astype(str),
        None,
    )

    anos_por_mun = (
        df_mun.groupby("municipio_base")["data"]
        .apply(lambda s: s.dt.year.nunique())
        .to_dict()
    )
    return df_mun, est_full.sort_values(["municipio_base", "estacao"]).reset_index(drop=True), anos_por_mun


def montar_base_periodo(
    df_mun: pd.DataFrame,
    municipio: str,
    dia_ini: int,
    mes_ini: int,
    dia_fim: int,
    mes_fim: int,
    entre_anos: bool,
) -> pd.DataFrame:
    d = df_mun[df_mun["municipio_base"] == municipio].copy()
    if d.empty:
        return pd.DataFrame()

    anos_possiveis = sorted(d["data"].dt.year.unique())
    blocos = []

    for ano_base in anos_possiveis:
        try:
            dt_start = pd.Timestamp(year=int(ano_base), month=mes_ini, day=dia_ini)
        except ValueError:
            dt_start = pd.Timestamp(year=int(ano_base), month=mes_ini, day=28)

        ano_end = int(ano_base) + 1 if entre_anos else int(ano_base)
        try:
            dt_end = pd.Timestamp(year=ano_end, month=mes_fim, day=dia_fim)
        except ValueError:
            dt_end = pd.Timestamp(year=ano_end, month=mes_fim, day=28)

        if dt_end < dt_start:
            continue

        periodo_label = f"{ano_base}/{str(ano_base + 1)[-2:]}" if entre_anos else f"{ano_base}"

        sub = d[(d["data"] >= dt_start) & (d["data"] <= dt_end)].copy()
        if sub.empty or sub["temp_max_c"].notna().sum() < 1:
            continue

        sub["periodo_ano"] = periodo_label
        sub["dia_do_periodo"] = (sub["data"] - dt_start).dt.days + 1
        sub["dia_mes_str"] = sub["data"].dt.strftime("%d/%m")
        blocos.append(sub)

    return pd.concat(blocos, ignore_index=True) if blocos else pd.DataFrame()


def _detectar_sequencia(df_per: pd.DataFrame, col_flag: str, min_dias: int, col_id: str, col_valida: str):
    nova_seq = (
        (df_per["periodo_ano"] != df_per["periodo_ano"].shift())
        | (df_per["data"].diff().dt.days != 1)
        | (df_per[col_flag] != df_per[col_flag].shift())
    )
    df_per[col_id] = nova_seq.cumsum()
    tam_seq = df_per.groupby(col_id)["data"].transform("count")
    df_per[col_valida] = df_per[col_flag] & (tam_seq >= min_dias)


def processar_series_e_eventos(
    df_per: pd.DataFrame,
    limiar_temp: float,
    min_dias_calor: int,
    limiar_chuva_veranico: float,
    min_dias_veranico: int,
):
    if df_per.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    df_per = df_per.sort_values(["periodo_ano", "data"]).reset_index(drop=True)

    # 1. ONDAS DE CALOR
    df_per["acima_limiar"] = df_per["temp_max_c"] >= limiar_temp
    _detectar_sequencia(df_per, "acima_limiar", min_dias_calor, "id_seq_calor", "em_onda_valida")

    # 2. VERANICOS
    df_per["dia_seco"] = df_per["chuva_mm"].notna() & (df_per["chuva_mm"] <= limiar_chuva_veranico)
    _detectar_sequencia(df_per, "dia_seco", min_dias_veranico, "id_seq_ver", "em_veranico_valido")

    # 3. CRUZAMENTO: CALOR + VERANICO SIMULTÂNEOS
    df_per["em_estresse_combinado"] = df_per["em_onda_valida"] & df_per["em_veranico_valido"]
    _detectar_sequencia(df_per, "em_estresse_combinado", 1, "id_seq_comb", "em_comb_valida")

    # Classificação exclusiva do dia para pintura limpa no gráfico (sem misturar camadas)
    df_per["status_dia"] = np.select(
        [
            df_per["em_estresse_combinado"],
            df_per["em_onda_valida"],
            df_per["em_veranico_valido"],
        ],
        [
            "Ambos (Calor + Veranico)",
            "Apenas Onda de Calor",
            "Apenas Veranico",
        ],
        default="Normal",
    )

    eventos_calor = (
        df_per[df_per["em_onda_valida"]]
        .groupby(["periodo_ano", "id_seq_calor"], as_index=False)
        .agg(
            data_inicio=("data", "min"),
            data_fim=("data", "max"),
            dias_seguidos=("data", "count"),
            temp_max_pico=("temp_max_c", "max"),
            temp_max_media=("temp_max_c", "mean"),
            temp_min_media=("temp_min_c", "mean"),
            chuva_evento_mm=("chuva_mm", "sum"),
            dias_com_veranico=("em_veranico_valido", "sum"),
        )
    )
    if not eventos_calor.empty:
        eventos_calor["severidade"] = pd.cut(
            eventos_calor["temp_max_pico"],
            bins=[0, 32.0, 34.0, 60.0],
            labels=["Alerta (30–32°C)", "Alto Risco (32–34°C)", "Severo (>34°C)"],
        )
        eventos_calor = eventos_calor.drop(columns=["id_seq_calor"]).sort_values("data_inicio", ascending=False)

    eventos_veranico = (
        df_per[df_per["em_veranico_valido"]]
        .groupby(["periodo_ano", "id_seq_ver"], as_index=False)
        .agg(
            data_inicio=("data", "min"),
            data_fim=("data", "max"),
            dias_secos=("data", "count"),
            chuva_acum_mm=("chuva_mm", "sum"),
            temp_max_pico=("temp_max_c", "max"),
            temp_max_media=("temp_max_c", "mean"),
            temp_min_media=("temp_min_c", "mean"),
            dias_com_calor=("em_onda_valida", "sum"),
        )
    )
    if not eventos_veranico.empty:
        eventos_veranico = eventos_veranico.drop(columns=["id_seq_ver"]).sort_values("data_inicio", ascending=False)

    eventos_combinados = (
        df_per[df_per["em_estresse_combinado"]]
        .groupby(["periodo_ano", "id_seq_comb"], as_index=False)
        .agg(
            data_inicio=("data", "min"),
            data_fim=("data", "max"),
            dias_simultaneos=("data", "count"),
            temp_max_pico=("temp_max_c", "max"),
            temp_max_media=("temp_max_c", "mean"),
            temp_min_media=("temp_min_c", "mean"),
            chuva_acum_mm=("chuva_mm", "sum"),
        )
    )
    if not eventos_combinados.empty:
        eventos_combinados = eventos_combinados.drop(columns=["id_seq_comb"]).sort_values("data_inicio", ascending=False)

    anos_base = (
        df_per.groupby("periodo_ano", as_index=False, sort=False)
        .agg(
            dias_medidos=("temp_max_c", lambda s: int(s.notna().sum())),
            dias_acima_limiar=("acima_limiar", "sum"),
            pico_periodo_c=("temp_max_c", "max"),
            media_tmax_c=("temp_max_c", "mean"),
            tmin_minima_c=("temp_min_c", "min"),
            media_tmin_c=("temp_min_c", "mean"),
            chuva_periodo_mm=("chuva_mm", "sum"),
            dias_chuva_relevante=("chuva_mm", lambda s: int((s > limiar_chuva_veranico).sum())),
            dias_estresse_comb=("em_estresse_combinado", "sum"),
        )
    )

    def _merge_agg(base, ev_df, col_dias, col_qtd, col_tot, col_max):
        if ev_df.empty:
            base[col_qtd] = 0
            base[col_tot] = 0
            base[col_max] = 0
            return base
        agg = ev_df.groupby("periodo_ano", as_index=False).agg(
            **{
                col_qtd: (col_dias, "count"),
                col_tot: (col_dias, "sum"),
                col_max: (col_dias, "max"),
            }
        )
        return pd.merge(base, agg, on="periodo_ano", how="left")

    resumo_ano = _merge_agg(anos_base, eventos_calor, "dias_seguidos", "qtd_ondas_calor", "total_dias_em_onda", "maior_onda_dias")
    resumo_ano = _merge_agg(resumo_ano, eventos_veranico, "dias_secos", "qtd_veranicos", "total_dias_veranico", "maior_veranico_dias")
    resumo_ano = _merge_agg(resumo_ano, eventos_combinados, "dias_simultaneos", "qtd_eventos_comb", "total_dias_comb", "maior_comb_dias")

    for col in resumo_ano.columns:
        if col not in ["periodo_ano", "pico_periodo_c", "media_tmax_c", "tmin_minima_c", "media_tmin_c", "chuva_periodo_mm"]:
            resumo_ano[col] = resumo_ano[col].fillna(0).astype(int)

    return df_per, eventos_calor, eventos_veranico, eventos_combinados, resumo_ano


def desenhar_grafico_periodo(
    df_s: pd.DataFrame,
    municipio_sel: str,
    periodo_label: str,
    janela_txt: str,
    limiar_temp: float,
    mostrar_rotulos: bool = True,
):
    """Gráfico limpo sem sobreposição de ícones: cores puras por estado e legenda visual no topo."""
    fig_s = make_subplots(specs=[[{"secondary_y": True}]])

    # 1. Barras de Precipitação Diária
    txt_chuva = [
        f"{v:.0f}mm" if (mostrar_rotulos and pd.notna(v) and v >= 5.0) else ""
        for v in df_s["chuva_mm"]
    ]
    fig_s.add_trace(
        go.Bar(
            x=df_s["data"],
            y=df_s["chuva_mm"],
            name="Precipitação Diária (mm)",
            marker_color="rgba(75, 163, 211, 0.65)",
            text=txt_chuva,
            textposition="outside",
            textfont=dict(size=10, color="#1f618d"),
            hovertemplate="Data: %{x|%d/%m/%Y}<br>Chuva: <b>%{y:.1f} mm</b><extra></extra>",
        ),
        secondary_y=True,
    )

    # 2. Temperatura Máxima
    txt_tmax = [
        f"{v:.0f}°" if (mostrar_rotulos and pd.notna(v) and v >= (limiar_temp + 2.0)) else ""
        for v in df_s["temp_max_c"]
    ]
    fig_s.add_trace(
        go.Scatter(
            x=df_s["data"],
            y=df_s["temp_max_c"],
            name="Temperatura Máxima (°C)",
            mode="lines+markers+text" if mostrar_rotulos else "lines+markers",
            text=txt_tmax,
            textposition="top center",
            textfont=dict(size=10, color="#99000d"),
            line=dict(color="#d7301f", width=2.5),
            marker=dict(size=6, color=np.where(df_s["temp_max_c"] >= limiar_temp, "#99000d", "#fdbb84")),
            customdata=np.stack([df_s["status_dia"]], axis=-1),
            hovertemplate="Data: %{x|%d/%m/%Y}<br>TMax: <b>%{y:.1f} °C</b><br>Status: <b>%{customdata[0]}</b><extra></extra>",
        ),
        secondary_y=False,
    )

    # 3. Temperatura Mínima
    fig_s.add_trace(
        go.Scatter(
            x=df_s["data"],
            y=df_s["temp_min_c"],
            name="Temperatura Mínima (°C)",
            mode="lines+markers",
            line=dict(color="#117864", width=1.8, dash="dot"),
            marker=dict(size=4, color="#117864"),
            hovertemplate="Data: %{x|%d/%m/%Y}<br>TMin: <b>%{y:.1f} °C</b><extra></extra>",
        ),
        secondary_y=False,
    )

    fig_s.add_hline(
        y=limiar_temp,
        line_dash="dash",
        line_color="#7f0000",
        annotation_text=f"Alerta TMax ({limiar_temp:.0f}°C)",
        secondary_y=False,
    )

    # 4. Faixas de fundo com COR EXCLUSIVA E PURA (sem texto/emoji poluindo o gráfico)
    df_s_ord = df_s.sort_values("data").copy()
    df_s_ord["bloco_cor"] = (df_s_ord["status_dia"] != df_s_ord["status_dia"].shift()).cumsum()

    mapa_cores = {
        "Apenas Veranico": ("#f1c40f", 0.16),          # Amarelo palha / dourado suave
        "Apenas Onda de Calor": ("#ff6b6b", 0.16),     # Rosinha / coral claro
        "Ambos (Calor + Veranico)": ("#7d1935", 0.25), # Vermelho escuro / vinho marcante
    }

    for _, grp in df_s_ord.groupby("bloco_cor"):
        st_bloco = grp["status_dia"].iloc[0]
        if st_bloco in mapa_cores:
            cor_hex, opacidade = mapa_cores[st_bloco]
            fig_s.add_vrect(
                x0=grp["data"].min() - pd.Timedelta(hours=12),
                x1=grp["data"].max() + pd.Timedelta(hours=12),
                fillcolor=cor_hex,
                opacity=opacidade,
                layer="below",
                line_width=0,
            )

    max_chuva_val = float(df_s["chuva_mm"].max()) if df_s["chuva_mm"].notna().any() else 50.0
    fig_s.update_layout(
        title=f"Curva Diária — {municipio_sel} | Ano {periodo_label} ({janela_txt})",
        height=430,
        legend=dict(orientation="h", y=1.12),
        margin=dict(t=72, b=35),
    )
    fig_s.update_yaxes(title_text="Temperatura do Ar (°C)", secondary_y=False)
    fig_s.update_yaxes(title_text="Precipitação Diária (mm)", range=[0, max(max_chuva_val * 1.18, 20)], secondary_y=True)
    return fig_s


# ==========================================
# INTERFACE PRINCIPAL
# ==========================================
st.title("🌡️ Monitor Climático Agrícola — MS (CEMTEC/INMET)")
st.caption("Base Histórica Oficial (2008–2026) | Temperaturas Máximas e Mínimas, Pluviometria, Ondas de Calor e Veranicos")

if not ARQUIVO_PARQUET.exists():
    st.error(f"Arquivo não encontrado: {ARQUIVO_PARQUET.resolve()}.")
    st.stop()

df_mun, estacoes_todas, anos_map = carregar_dados()
municipios_todos = sorted(anos_map.keys())

# ==========================================
# BARRA LATERAL (LIMPA E DIRETA)
# ==========================================
with st.sidebar:
    st.header("📍 1. Município & Período")

    idx_padrao = municipios_todos.index("CHAPADAO DO SUL") if "CHAPADAO DO SUL" in municipios_todos else 0
    municipio_sel = st.selectbox(
        "Selecione o município:",
        options=municipios_todos,
        index=idx_padrao,
        format_func=lambda m: f"{m} ({anos_map.get(m, 0)} anos)",
    )

    st.divider()
    tipo_janela = st.radio(
        "Tipo de intervalo:",
        options=[
            "Ano Civil Completo (01/01 a 31/12)",
            "Intervalo Dentro do Mesmo Ano",
            "Intervalo Entre Anos (Ano Ant. → Ano Seg.)",
        ],
        index=2,
    )

    if tipo_janela == "Ano Civil Completo (01/01 a 31/12)":
        dia_ini, mes_ini, dia_fim, mes_fim = 1, 1, 31, 12
        entre_anos = False
        janela_txt = "01/01 a 31/12"
        st.caption("Analisando o **ano civil completo** (`01/01` a `31/12`) de cada ano.")

    elif tipo_janela == "Intervalo Dentro do Mesmo Ano":
        entre_anos = False
        col_i1, col_i2 = st.columns([1, 1.4])
        with col_i1:
            dia_ini = st.number_input("Dia Início", min_value=1, max_value=31, value=1, step=1)
        with col_i2:
            mes_ini = st.selectbox("Mês Início", options=list(MESES_NOMES.keys()), index=1, format_func=lambda m: MESES_NOMES[m])

        col_f1, col_f2 = st.columns([1, 1.4])
        with col_f1:
            dia_fim = st.number_input("Dia Fim", min_value=1, max_value=31, value=31, step=1)
        with col_f2:
            mes_fim = st.selectbox("Mês Fim", options=list(MESES_NOMES.keys()), index=4, format_func=lambda m: MESES_NOMES[m])

        if (mes_fim < mes_ini) or (mes_fim == mes_ini and dia_fim < dia_ini):
            st.error("Para intervalo dentro do mesmo ano, a data final deve ser posterior à data inicial.")
            st.stop()

        janela_txt = f"{dia_ini:02d}/{mes_ini:02d} a {dia_fim:02d}/{mes_fim:02d}"
        st.caption(f"Recorte dentro do mesmo ano: **{janela_txt}**.")

    else:
        entre_anos = True
        st.markdown("**Início (Ano Anterior):**")
        col_i1, col_i2 = st.columns([1, 1.4])
        with col_i1:
            dia_ini = st.number_input("Dia Início", min_value=1, max_value=31, value=15, step=1)
        with col_i2:
            mes_ini = st.selectbox("Mês Início", options=list(MESES_NOMES.keys()), index=10, format_func=lambda m: MESES_NOMES[m])

        st.markdown("**Fim (Ano Seguinte):**")
        col_f1, col_f2 = st.columns([1, 1.4])
        with col_f1:
            dia_fim = st.number_input("Dia Fim", min_value=1, max_value=31, value=28, step=1)
        with col_f2:
            mes_fim = st.selectbox("Mês Fim", options=list(MESES_NOMES.keys()), index=1, format_func=lambda m: MESES_NOMES[m])

        janela_txt = f"{dia_ini:02d}/{mes_ini:02d} (ano ant.) a {dia_fim:02d}/{mes_fim:02d} (ano seg.)"
        st.caption(f"Recorte cruzando anos: **{dia_ini:02d}/{mes_ini:02d}** até **{dia_fim:02d}/{mes_fim:02d}**.")

    st.divider()
    st.header("🔥 2. Critério de Onda de Calor")
    limiar_temp = st.radio(
        "Temperatura Máxima Crítica (°C)",
        options=[30.0, 32.0, 34.0],
        index=0,
        format_func=lambda x: f"≥ {x:.0f}°C ({'Queda Fotossíntese / Alerta' if x==30 else 'Abortamento Severo' if x==32 else 'Extremo'})",
    )
    min_dias_calor = st.slider("Mínimo de dias seguidos quentes", min_value=2, max_value=15, value=4)

    st.divider()
    st.header("🌵 3. Critério de Veranico (Seca)")
    limiar_chuva = st.selectbox(
        "Considerar dia seco quando chuva ≤",
        options=[0.0, 1.0, 2.0, 5.0],
        index=2,
        format_func=lambda v: f"{v:.1f} mm/dia ({'Seca absoluta' if v==0 else 'Sem recarga efetiva' if v<=2 else 'Chuva fraca'})",
    )
    min_dias_veranico = st.slider("Mínimo de dias seguidos de veranico", min_value=3, max_value=25, value=7)

# ==========================================
# PROCESSAMENTO DO MUNICÍPIO SELECIONADO
# ==========================================
df_bruto_per = montar_base_periodo(
    df_mun=df_mun,
    municipio=municipio_sel,
    dia_ini=dia_ini,
    mes_ini=mes_ini,
    dia_fim=dia_fim,
    mes_fim=mes_fim,
    entre_anos=entre_anos,
)

df_per, eventos_calor, eventos_veranico, eventos_combinados, resumo_ano = processar_series_e_eventos(
    df_per=df_bruto_per,
    limiar_temp=limiar_temp,
    min_dias_calor=min_dias_calor,
    limiar_chuva_veranico=limiar_chuva,
    min_dias_veranico=min_dias_veranico,
)

# ==========================================
# COORDENADAS DAS ESTAÇÕES DO MUNICÍPIO
# ==========================================
est_mun = estacoes_todas[estacoes_todas["municipio_base"] == municipio_sel].copy()
est_mun = est_mun.drop_duplicates(subset=["estacao", "coordenadas_gps"]).reset_index(drop=True)

st.subheader(f"📍 Estação(ões) Meteorológica(s) em {municipio_sel}")
if not est_mun.empty:
    est_exib = est_mun[[
        "estacao",
        "localizacao_fisica",
        "rede",
        "codigo_estacao",
        "coordenadas_gps",
        "altitude_m",
        "google_maps_url",
    ]].rename(
        columns={
            "estacao": "Estação",
            "localizacao_fisica": "Localização Física Oficial",
            "rede": "Rede",
            "codigo_estacao": "Código",
            "coordenadas_gps": "Coordenadas GPS (Lat, Lon)",
            "altitude_m": "Altitude (m)",
            "google_maps_url": "Mapa",
        }
    )
    st.dataframe(
        est_exib,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Mapa": st.column_config.LinkColumn(
                "Google Maps",
                display_text="🗺️ Abrir no Google Maps",
            ),
        },
    )

if resumo_ano.empty:
    st.warning(f"Não há dados registrados para {municipio_sel} no intervalo {janela_txt}.")
    st.stop()

# ==========================================
# KPIs CONSOLIDADOS DO MUNICÍPIO
# ==========================================
total_anos = len(resumo_ano)
anos_calor = int((resumo_ano["qtd_ondas_calor"] > 0).sum())
anos_veranico = int((resumo_ano["qtd_veranicos"] > 0).sum())
anos_comb = int((resumo_ano["qtd_eventos_comb"] > 0).sum())

st.subheader(
    f"📊 Panorama Histórico — {municipio_sel} ({total_anos} ano(s)) | {janela_txt}"
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric(
    f"🔥 Ondas Calor (≥{min_dias_calor}d ≥{limiar_temp:.0f}°C)",
    f"{anos_calor}/{total_anos} anos",
    f"{len(eventos_calor)} ondas | Recorde: {int(resumo_ano['maior_onda_dias'].max())}d",
    delta_color="inverse",
)
k2.metric(
    f"🌵 Veranicos (≥{min_dias_veranico}d ≤{limiar_chuva:.0f}mm)",
    f"{anos_veranico}/{total_anos} anos",
    f"{len(eventos_veranico)} veranicos | Recorde: {int(resumo_ano['maior_veranico_dias'].max())}d",
    delta_color="inverse",
)
k3.metric(
    "⚠️ Calor + Veranico Juntos",
    f"{anos_comb}/{total_anos} anos",
    f"{len(eventos_combinados)} janelas críticas sobrepostas",
    delta_color="inverse",
)
k4.metric(
    "🌡️ TMax / TMin Média",
    f"{resumo_ano['media_tmax_c'].mean():.1f} °C",
    f"Mínima média: {resumo_ano['media_tmin_c'].mean():.1f} °C",
    delta_color="off",
)
k5.metric(
    "🌧️ Chuva Média no Período",
    f"{resumo_ano['chuva_periodo_mm'].mean():.0f} mm",
    f"Mín: {resumo_ano['chuva_periodo_mm'].min():.0f} mm | Máx: {resumo_ano['chuva_periodo_mm'].max():.0f} mm",
    delta_color="off",
)

# ==========================================
# ABAS PRINCIPAIS
# ==========================================
aba1, aba2 = st.tabs([
    "🔍 1. Raio-X por Ano (Calor, Veranicos & Ambos)",
    "📋 2. Todas as Datas Exatas & Cruzamento (Exportar)",
])

# ------------------------------------------
# ABA 1
# ------------------------------------------
with aba1:
    anos_disp = sorted(resumo_ano["periodo_ano"].unique(), reverse=True)

    col_filtro, col_rot, col_botao = st.columns([2.0, 0.8, 1.1])
    with col_filtro:
        anos_selecionados = st.multiselect(
            "Selecione os anos que deseja visualizar (do mais novo para o mais antigo):",
            options=anos_disp,
            default=anos_disp,
        )
    with col_rot:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        mostrar_rotulos = st.toggle("🏷️ Rótulos (mm / °C)", value=True)
    with col_botao:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        consolidar_em_um = st.toggle(
            "📊 Consolidar anos em 1 gráfico",
            value=False,
            disabled=(len(anos_disp) <= 1),
        )

    # Legenda fixa e limpa das cores de fundo
    st.markdown(
        """
        <div style="display:flex; gap:18px; align-items:center; padding:8px 14px; background:#f8f9fa; border-radius:8px; border:1px solid #e6e9ef; margin-bottom:10px; font-size:13px;">
            <b>Legenda das Faixas de Fundo:</b>
            <span><span style="display:inline-block;width:14px;height:14px;background:rgba(241,196,15,0.35);border:1px solid #d4ac0d;border-radius:3px;vertical-align:middle;margin-right:5px;"></span><b>Amarelo:</b> Apenas Veranico</span>
            <span><span style="display:inline-block;width:14px;height:14px;background:rgba(255,107,107,0.32);border:1px solid #e74c3c;border-radius:3px;vertical-align:middle;margin-right:5px;"></span><b>Rosinha:</b> Apenas Onda de Calor</span>
            <span><span style="display:inline-block;width:14px;height:14px;background:rgba(125,25,53,0.38);border:1px solid #7d1935;border-radius:3px;vertical-align:middle;margin-right:5px;"></span><b>Vermelho Escuro:</b> Ambos (Calor + Veranico juntos)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not anos_selecionados:
        st.info("Selecione pelo menos um ano acima para exibir os gráficos.")
    else:
        anos_ord = sorted(anos_selecionados, reverse=True)

        if consolidar_em_um and len(anos_ord) > 1:
            st.markdown(f"### 📊 Comparativo Consolidado Entre Anos — {municipio_sel}")
            df_cons = df_per[df_per["periodo_ano"].isin(anos_ord)].sort_values(["periodo_ano", "dia_do_periodo"]).copy()
            eixo_dias = (
                df_per[["dia_do_periodo", "dia_mes_str"]]
                .drop_duplicates("dia_do_periodo")
                .sort_values("dia_do_periodo")["dia_mes_str"]
                .tolist()
            )

            fig_cons = px.line(
                df_cons,
                x="dia_mes_str",
                y="temp_max_c",
                color="periodo_ano",
                markers=True,
                color_discrete_sequence=PALETA_QUENTE,
                category_orders={"dia_mes_str": eixo_dias, "periodo_ano": anos_ord},
                labels={
                    "dia_mes_str": "Dia do Período",
                    "temp_max_c": "Temperatura Máxima (°C)",
                    "periodo_ano": "Ano",
                },
                title=f"Temperatura Máxima Dia a Dia Entre Anos — {municipio_sel} ({janela_txt})",
            )
            fig_cons.add_hrect(
                y0=limiar_temp,
                y1=max(43.0, float(df_cons["temp_max_c"].max()) + 1),
                fillcolor="#d7301f",
                opacity=0.10,
                layer="below",
                line_width=0,
                annotation_text=f"Zona de Estresse (≥ {limiar_temp:.0f}°C)",
                annotation_position="top left",
            )
            fig_cons.add_hline(y=limiar_temp, line_dash="dash", line_color="#7f0000", line_width=2)
            fig_cons.update_traces(line=dict(width=2.0), marker=dict(size=4))
            fig_cons.update_layout(height=440, xaxis=dict(tickangle=-45, nticks=25), legend=dict(orientation="h", y=1.14))
            st.plotly_chart(fig_cons, use_container_width=True)

            res_cons = resumo_ano[resumo_ano["periodo_ano"].isin(anos_ord)].sort_values("periodo_ano").copy()
            fig_bar_cons = make_subplots(specs=[[{"secondary_y": True}]])
            fig_bar_cons.add_trace(
                go.Bar(x=res_cons["periodo_ano"], y=res_cons["chuva_periodo_mm"], name="Chuva Acumulada (mm)", marker_color="rgba(75, 163, 211, 0.65)"),
                secondary_y=True,
            )
            fig_bar_cons.add_trace(
                go.Scatter(x=res_cons["periodo_ano"], y=res_cons["total_dias_em_onda"], name=f"Dias em Onda Calor (≥{min_dias_calor}d)", mode="lines+markers", line=dict(color="#d7301f", width=2.5)),
                secondary_y=False,
            )
            fig_bar_cons.add_trace(
                go.Scatter(x=res_cons["periodo_ano"], y=res_cons["total_dias_veranico"], name=f"Dias em Veranico (≥{min_dias_veranico}d)", mode="lines+markers", line=dict(color="#fe9929", width=2.5)),
                secondary_y=False,
            )
            fig_bar_cons.add_trace(
                go.Scatter(x=res_cons["periodo_ano"], y=res_cons["dias_estresse_comb"], name="Dias Calor + Veranico Juntos", mode="lines+markers", line=dict(color="#7d1935", width=3)),
                secondary_y=False,
            )
            fig_bar_cons.update_layout(
                title=f"Balanço Térmico e Pluviométrico por Ano — {municipio_sel}",
                height=420,
                xaxis=dict(type="category", categoryorder="array", categoryarray=sorted(anos_ord), tickangle=-45),
                legend=dict(orientation="h", y=1.14),
            )
            fig_bar_cons.update_yaxes(title_text="Dias sob Estresse", secondary_y=False)
            fig_bar_cons.update_yaxes(title_text="Chuva Acumulada (mm)", secondary_y=True)
            st.plotly_chart(fig_bar_cons, use_container_width=True)

        else:
            for idx, ano_atual in enumerate(anos_ord):
                if idx > 0:
                    st.divider()

                df_s = df_per[df_per["periodo_ano"] == ano_atual].sort_values("data")
                ev_cb = eventos_combinados[eventos_combinados["periodo_ano"] == ano_atual].sort_values("data_inicio")
                res_s = resumo_ano[resumo_ano["periodo_ano"] == ano_atual].iloc[0]

                st.markdown(f"### 📅 Ano {ano_atual} — {municipio_sel}")
                s1, s2, s3, s4, s5, s6 = st.columns(6)
                s1.metric(
                    "🔥 Ondas Calor",
                    f"{int(res_s['qtd_ondas_calor'])}x",
                    f"Máx seq: {int(res_s['maior_onda_dias'])}d ({int(res_s['total_dias_em_onda'])}d)",
                )
                s2.metric(
                    "🌵 Veranicos",
                    f"{int(res_s['qtd_veranicos'])}x",
                    f"Máx seq: {int(res_s['maior_veranico_dias'])}d ({int(res_s['total_dias_veranico'])}d)",
                )
                s3.metric(
                    "⚠️ Calor + Seca",
                    f"{int(res_s['dias_estresse_comb'])} dias",
                    f"{int(res_s['qtd_eventos_comb'])} período(s) simultâneo(s)",
                )
                s4.metric(
                    "🌡️ TMax Pico / Média",
                    f"{res_s['pico_periodo_c']:.1f} °C",
                    f"Média: {res_s['media_tmax_c']:.1f} °C",
                )
                s5.metric(
                    "🌙 TMin Média / Mín",
                    f"{res_s['media_tmin_c']:.1f} °C",
                    f"Menor mínima: {res_s['tmin_minima_c']:.1f} °C",
                )
                s6.metric(
                    "🌧️ Chuva Acumulada",
                    f"{res_s['chuva_periodo_mm']:.0f} mm",
                    f"{int(res_s['dias_chuva_relevante'])} dias > {limiar_chuva:.0f}mm",
                )

                fig_s = desenhar_grafico_periodo(
                    df_s=df_s,
                    municipio_sel=municipio_sel,
                    periodo_label=ano_atual,
                    janela_txt=janela_txt,
                    limiar_temp=limiar_temp,
                    mostrar_rotulos=mostrar_rotulos,
                )
                st.plotly_chart(fig_s, use_container_width=True, key=f"graf_ano_{ano_atual}")

                if not ev_cb.empty:
                    pior = ev_cb.sort_values(["dias_simultaneos", "temp_max_pico"], ascending=False).iloc[0]
                    st.warning(
                        f"⚠️ **Diagnóstico Crítico ({ano_atual}):** Foram detectados **{len(ev_cb)} período(s)** em que "
                        f"onda de calor e veranico ocorreram **simultaneamente** (total de **{int(res_s['dias_estresse_comb'])} dias**). "
                        f"Pior janela: **{pior['data_inicio'].strftime('%d/%m')} a {pior['data_fim'].strftime('%d/%m')}** "
                        f"(**{int(pior['dias_simultaneos'])} dias seguidos** com apenas **{pior['chuva_acum_mm']:.1f} mm** de chuva, "
                        f"máximas de até **{pior['temp_max_pico']:.1f} °C** e mínimas médias de **{pior['temp_min_media']:.1f} °C**)."
                    )
                else:
                    st.info(
                        f"ℹ️ **Diagnóstico ({ano_atual}):** Chuva acumulada de **{res_s['chuva_periodo_mm']:.0f} mm**, "
                        f"**{int(res_s['qtd_ondas_calor'])} onda(s) de calor** e **{int(res_s['qtd_veranicos'])} veranico(s)** "
                        f"sem sobreposição simultânea pelos critérios selecionados."
                    )

# ------------------------------------------
# ABA 2: DATAS EXATAS & CRUZAMENTO (3 TABELAS)
# ------------------------------------------
with aba2:
    st.subheader(f"⚠️ 1. Cruzamento Crítico: Onda de Calor + Veranico Simultâneos ({municipio_sel})")
    if eventos_combinados.empty:
        st.info("Nenhum período de sobreposição simultânea entre onda de calor e veranico encontrado.")
    else:
        tab_cb = eventos_combinados.copy()
        tab_cb["data_inicio"] = tab_cb["data_inicio"].dt.strftime("%d/%m/%Y")
        tab_cb["data_fim"] = tab_cb["data_fim"].dt.strftime("%d/%m/%Y")
        for col in ["temp_max_pico", "temp_max_media", "temp_min_media", "chuva_acum_mm"]:
            tab_cb[col] = tab_cb[col].round(1)
        tab_cb = tab_cb.rename(
            columns={
                "periodo_ano": "Ano", "data_inicio": "Início", "data_fim": "Fim",
                "dias_simultaneos": "Dias Simultâneos", "temp_max_pico": "Pico TMax (°C)",
                "temp_max_media": "Média TMax (°C)", "temp_min_media": "Média TMin (°C)",
                "chuva_acum_mm": "Chuva Acum. (mm)",
            }
        )
        st.dataframe(tab_cb, use_container_width=True, hide_index=True)

        st.download_button(
            label="⬇️ Baixar Cruzamento Calor + Veranico (CSV/Excel)",
            data=tab_cb.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
            file_name=f"cruzamento_calor_veranico_{municipio_sel.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )

    st.divider()
    c_tab1, c_tab2 = st.columns(2)

    with c_tab1:
        st.subheader(f"🔥 2. Ondas de Calor (≥{min_dias_calor}d ≥{limiar_temp:.0f}°C)")
        if eventos_calor.empty:
            st.info("Nenhuma onda de calor encontrada.")
        else:
            tab_ev = eventos_calor.copy()
            tab_ev["data_inicio"] = tab_ev["data_inicio"].dt.strftime("%d/%m/%Y")
            tab_ev["data_fim"] = tab_ev["data_fim"].dt.strftime("%d/%m/%Y")
            for col in ["temp_max_pico", "temp_max_media", "temp_min_media", "chuva_evento_mm"]:
                tab_ev[col] = tab_ev[col].round(1)
            tab_ev = tab_ev[["periodo_ano", "data_inicio", "data_fim", "dias_seguidos", "temp_max_pico", "chuva_evento_mm"]].rename(
                columns={"periodo_ano": "Ano", "data_inicio": "Início", "data_fim": "Fim", "dias_seguidos": "Dias", "temp_max_pico": "Pico (°C)", "chuva_evento_mm": "Chuva (mm)"}
            )
            st.dataframe(tab_ev, use_container_width=True, hide_index=True)

            st.download_button(
                label="⬇️ Baixar Ondas de Calor (CSV/Excel)",
                data=tab_ev.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name=f"ondas_calor_{municipio_sel.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )

    with c_tab2:
        st.subheader(f"🌵 3. Veranicos (≥{min_dias_veranico}d ≤{limiar_chuva:.1f}mm)")
        if eventos_veranico.empty:
            st.info("Nenhum veranico encontrado.")
        else:
            tab_ver = eventos_veranico.copy()
            tab_ver["data_inicio"] = tab_ver["data_inicio"].dt.strftime("%d/%m/%Y")
            tab_ver["data_fim"] = tab_ver["data_fim"].dt.strftime("%d/%m/%Y")
            for col in ["chuva_acum_mm", "temp_max_pico"]:
                tab_ver[col] = tab_ver[col].round(1)
            tab_ver = tab_ver[["periodo_ano", "data_inicio", "data_fim", "dias_secos", "chuva_acum_mm", "temp_max_pico"]].rename(
                columns={"periodo_ano": "Ano", "data_inicio": "Início", "data_fim": "Fim", "dias_secos": "Dias Secos", "chuva_acum_mm": "Chuva (mm)", "temp_max_pico": "Pico TMax (°C)"}
            )
            st.dataframe(tab_ver, use_container_width=True, hide_index=True)

            st.download_button(
                label="⬇️ Baixar Veranicos (CSV/Excel)",
                data=tab_ver.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"),
                file_name=f"veranicos_{municipio_sel.lower().replace(' ', '_')}.csv",
                mime="text/csv",
            )
