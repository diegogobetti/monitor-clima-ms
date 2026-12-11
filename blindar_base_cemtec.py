import os
import re
import time
import calendar
import unicodedata
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup
import pandas as pd
import duckdb

# ==========================================
# CONFIGURAÇÕES
# ==========================================
BASE_URL = "https://www.cemtec.ms.gov.br/bancodedados/"
PASTA_RAW = Path("dados_brutos")
PASTA_FINAL = Path("base_consolidada")
PASTA_FINAL.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) PipelineCemtecMS/2.0"
}

MAPA_ABAS = {
    "TEMPINST": "temp_inst_c",
    "TEMP INST": "temp_inst_c",
    "TEMPERATURA INSTANTANEA": "temp_inst_c",
    "TEMPMAX": "temp_max_c",
    "TEMP MAX": "temp_max_c",
    "TEMPERATURA MAXIMA": "temp_max_c",
    "TEMPMIN": "temp_min_c",
    "TEMP MIN": "temp_min_c",
    "TEMPERATURA MINIMA": "temp_min_c",
    "UMIDINST": "umid_inst_pct",
    "UMID INSTANTANEA": "umid_inst_pct",
    "UMID INST": "umid_inst_pct",
    "UMIDMAX": "umid_max_pct",
    "UMID MAXIMA": "umid_max_pct",
    "UMID MAX": "umid_max_pct",
    "UMIDMIN": "umid_min_pct",
    "UMID MINIMA": "umid_min_pct",
    "UMID MIN": "umid_min_pct",
    "VELVENTOMAX": "vel_vento_max",
    "VEL VENTO MAX": "vel_vento_max",
    "DIRVENTO": "dir_vento",
    "DIR VENTO": "dir_vento",
    "RAJADAVENTO": "rajada_vento",
    "RAJADA VENTO": "rajada_vento",
    "CHUVA": "chuva_mm",
    "PRECIPITACAO": "chuva_mm",
}

COLUNAS_FINAIS = [
    "data",
    "estacao",
    "municipio_base",
    "codigo_estacao",
    "rede",
    "latitude",
    "longitude",
    "altitude_m",
    "temp_inst_c",
    "temp_max_c",
    "temp_min_c",
    "umid_inst_pct",
    "umid_max_pct",
    "umid_min_pct",
    "vel_vento_max",
    "dir_vento",
    "rajada_vento",
    "chuva_mm",
    "arquivo_origem",
]

MESES_PT = {
    "jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6,
    "jul": 7, "ago": 8, "set": 9, "out": 10, "nov": 11, "dez": 12,
}

RODAPE_PREFIXOS = (
    "media registrada", "maxima registrada", "minima registrada",
    "total registrado", "fonte:", "obs.", "obs:", "(*)", "*", "municipios",
)

# Correções explícitas de erros de digitação conhecidos nas planilhas do CEMTEC
CORRECOES_NOMES = {
    "ARAL MOTREIRA": "ARAL MOREIRA",
    "SAO GABRIEL DO OESTE": "SAO GABRIEL D'OESTE",
    "SAO GABRIEL D OESTE": "SAO GABRIEL D'OESTE",
    "AMAMBAI - NOVO HORIZONTE": "AMAMBAI (NOVO HORIZONTE)",
    "NOVA ANDRADINA - CASA VERDE": "NOVA ANDRADINA (CASA VERDE)",
}


def norm_txt(s) -> str:
    if pd.isna(s):
        return ""
    s = str(s).strip()
    s = "".join(
        c for c in unicodedata.normalize("NFD", s)
        if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", s).strip().upper()


def limpar_nome_estacao(nome_bruto: str) -> str:
    s = norm_txt(nome_bruto)
    # Remove numeração inicial tipo "1. AGUA CLARA" ou "13.Campo Grande"
    s = re.sub(r"^\d+\s*[\.\-\)]\s*", "", s).strip()
    # Padroniza espaços antes de parênteses
    s = re.sub(r"\s*\(\s*", " (", s)
    s = re.sub(r"\s*\)\s*", ")", s).strip()
    return CORRECOES_NOMES.get(s, s)


def extrair_municipio_base(estacao_limpa: str) -> str:
    # Extrai o município principal antes de parênteses ou hífen de subestação
    base = re.split(r"\s*\(|\s+\-\s+", estacao_limpa)[0].strip()
    return CORRECOES_NOMES.get(base, base)


# ==========================================
# AJUSTE 1: BUSCAR ANOS/MESES FALTANTES (EX: 2022)
# ==========================================
def verificar_e_baixar_faltantes():
    print("[1/4] Verificando anos/meses faltantes no portal (ex: 2022 e meses recentes)...")
    urls_candidatas = {
        BASE_URL,
        "https://www.cemtec.ms.gov.br/bancodedados/2022/",
        "https://www.cemtec.ms.gov.br/2022-2/",
        "https://www.cemtec.ms.gov.br/banco-de-dados-2022/",
        "https://www.cemtec.ms.gov.br/bancodedados/2026/",
    }

    try:
        r = requests.get(BASE_URL, headers=HEADERS, timeout=30)
        if r.ok:
            soup = BeautifulSoup(r.text, "html.parser")
            for a in soup.find_all("a", href=True):
                href = urljoin(BASE_URL, a["href"])
                if "cemtec.ms.gov.br" in href and any(
                    k in href.lower() for k in ("2022", "2026", "banco", "boletim")
                ):
                    urls_candidatas.add(href)
    except Exception as e:
        print(f"  [Aviso] Falha ao consultar índice: {e}")

    novos = 0
    for page_url in sorted(urls_candidatas):
        if page_url.lower().endswith((".xls", ".xlsx")):
            links_arq = [page_url]
        else:
            try:
                resp = requests.get(page_url, headers=HEADERS, timeout=25)
                if not resp.ok:
                    continue
                s = BeautifulSoup(resp.text, "html.parser")
                links_arq = [
                    urljoin(page_url, a["href"])
                    for a in s.find_all("a", href=True)
                    if urlparse(urljoin(page_url, a["href"])).path.lower().endswith((".xls", ".xlsx"))
                ]
            except Exception:
                continue

        for file_url in links_arq:
            nome = os.path.basename(urlparse(file_url).path)
            m_ano = re.search(r"(20\d{2})", nome + " " + page_url)
            ano_pasta = m_ano.group(1) if m_ano else "outros"
            destino = PASTA_RAW / ano_pasta / nome
            destino.parent.mkdir(parents=True, exist_ok=True)
            if not destino.exists() or destino.stat().st_size == 0:
                try:
                    print(f"  -> Novo arquivo encontrado [{ano_pasta}]: {nome}")
                    with requests.get(file_url, headers=HEADERS, stream=True, timeout=60) as dl:
                        dl.raise_for_status()
                        with open(destino, "wb") as f:
                            for chunk in dl.iter_content(8192):
                                f.write(chunk)
                    novos += 1
                    time.sleep(0.3)
                except Exception as e:
                    print(f"  [Aviso] Falha ao baixar {nome}: {e}")

    print(f"  Novos arquivos baixados: {novos}")


# ==========================================
# AJUSTE 2: LEITOR RESILIENTE (RECUPERA JUNHO/2017)
# ==========================================
def abrir_planilha_resiliente(caminho: Path) -> dict[str, pd.DataFrame]:
    """Tenta múltiplos engines (openpyxl, calamine, xlrd, html) para não perder nenhum arquivo."""
    engines = ["calamine", None, "openpyxl", "xlrd"]
    for eng in engines:
        try:
            xls = pd.ExcelFile(caminho, engine=eng)
            return {
                sheet: pd.read_excel(xls, sheet_name=sheet, header=None)
                for sheet in xls.sheet_names
            }
        except Exception:
            continue

    # Fallback: alguns servidores salvam tabelas HTML com extensão .xls/.xlsx
    try:
        tabelas = pd.read_html(caminho)
        if tabelas:
            print(f"  [Recuperado via HTML] {caminho.name} ({len(tabelas)} tabelas)")
            return {f"Tabela_{idx}": df for idx, df in enumerate(tabelas)}
    except Exception:
        pass

    # Diagnóstico dos primeiros bytes caso realmente esteja corrompido
    with open(caminho, "rb") as f:
        cabecalho = f.read(120)
    print(f"  [Irrecuperável] {caminho.name} | Primeiros bytes: {cabecalho[:60]!r}")
    return {}


# ==========================================
# AJUSTE 3: CADASTRO MESTRE DE ESTAÇÕES (LAT/LON/ALT)
# ==========================================
def corrigir_coordenada(val, is_lat=True) -> float:
    """Corrige coordenadas do CEMTEC que vieram sem ponto decimal (ex: -22955028 -> -22.955028)."""
    if pd.isna(val):
        return float("nan")
    s = str(val).strip().replace(",", ".").replace(" ", "")
    num = pd.to_numeric(s, errors="coerce")
    if pd.isna(num) or num == 0:
        return float("nan")

    # MS fica entre latitudes -17 e -25, longitudes -50 e -59
    while abs(num) > 90:
        num = num / 10.0

    if is_lat and not (-26.0 <= num <= -16.0):
        return float("nan")
    if not is_lat and not (-60.0 <= num <= -49.0):
        return float("nan")
    return round(float(num), 6)


def extrair_cadastro_estacoes(abas: dict[str, pd.DataFrame], arquivo_nome: str) -> pd.DataFrame:
    registros = []
    for nome_aba, df_raw in abas.items():
        if "ESTACAO" not in norm_txt(nome_aba):
            continue
        if df_raw.shape[0] < 2 or df_raw.shape[1] < 5:
            continue

        for r in range(1, len(df_raw)):
            mun_raw = df_raw.iloc[r, 0]
            mun = limpar_nome_estacao(mun_raw)
            if not mun or mun.startswith(("MUNICIPIO", "FONTE", "OBS", "TOTAL")):
                continue

            rede = norm_txt(df_raw.iloc[r, 1]) if df_raw.shape[1] > 1 else ""
            codigo = re.sub(r"\s+", "", norm_txt(df_raw.iloc[r, 2])) if df_raw.shape[1] > 2 else ""
            lat = corrigir_coordenada(df_raw.iloc[r, 3], is_lat=True) if df_raw.shape[1] > 3 else float("nan")
            lon = corrigir_coordenada(df_raw.iloc[r, 4], is_lat=False) if df_raw.shape[1] > 4 else float("nan")
            alt = pd.to_numeric(str(df_raw.iloc[r, 5]).replace(",", "."), errors="coerce") if df_raw.shape[1] > 5 else float("nan")
            # Localização física pode estar na col 7 (boletins 2022+) ou col 8 (boletins 2016-2021)
            loc_fisica = ""
            for col_idx in [7, 8]:
                if df_raw.shape[1] > col_idx and pd.notna(df_raw.iloc[r, col_idx]):
                    val_loc = str(df_raw.iloc[r, col_idx]).strip()
                    if len(val_loc) > 3 and not val_loc.isdigit():
                        loc_fisica = val_loc
                        break

            if codigo or pd.notna(lat):
                registros.append({
                    "municipio_base": extrair_municipio_base(mun),
                    "estacao_cadastro": mun,
                    "codigo_estacao": codigo if codigo else None,
                    "rede": rede if rede else None,
                    "latitude": lat,
                    "longitude": lon,
                    "altitude_m": float(alt) if pd.notna(alt) else float("nan"),
                    "localizacao_fisica": loc_fisica if loc_fisica else None,
                    "fonte_cadastro": arquivo_nome,
                })

    return pd.DataFrame(registros)


def extrair_ano_mes(caminho: Path, df_raw: pd.DataFrame):
    nome = norm_txt(caminho.stem).lower()

    # 1. Prioridade máxima: Célula B2 interna (corrige arquivos com nome errado no site, ex: Outubro/2023)
    if df_raw.shape[0] > 1 and df_raw.shape[1] > 1:
        b2 = norm_txt(df_raw.iloc[1, 1]).lower()
        m_b2 = re.search(
            r"(jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)[a-z]*[/\-\s\.]+(20\d{2})",
            b2,
        )
        if m_b2:
            return int(m_b2.group(2)), MESES_PT[m_b2.group(1)]

    # 2. Nome do mês por extenso no arquivo (ex: Agosto-_2024-1 -> mes 8, ano 2024)
    m_mes_ano = re.search(
        r"(jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)[a-z]*[_\-\s\.]*(20\d{2})",
        nome,
    )
    if m_mes_ano:
        return int(m_mes_ano.group(2)), MESES_PT[m_mes_ano.group(1)]

    # 3. Padrão YYYY_MM com 2 dígitos obrigatórios (ex: Boletim_Mensal_MS_2026_08)
    m_num = re.search(r"(20\d{2})[_\-](0[1-9]|1[0-2])(?:\b|_|-)", nome)
    if m_num:
        return int(m_num.group(1)), int(m_num.group(2))

    # 4. Fallback pela pasta do ano + mês no nome (ex: pasta 2023 + 04_-Boletim-Abril)
    m_pasta = re.search(r"^(20\d{2})$", caminho.parent.name)
    m_mes_so = re.search(r"(jan|fev|mar|abr|mai|jun|jul|ago|set|out|nov|dez)", nome)
    if m_pasta and m_mes_so:
        return int(m_pasta.group(1)), MESES_PT[m_mes_so.group(1)]

    return None, None


def processar_boletim(caminho: Path):
    abas = abrir_planilha_resiliente(caminho)
    if not abas:
        return pd.DataFrame(), pd.DataFrame()

    df_cad = extrair_cadastro_estacoes(abas, caminho.name)
    dfs_vars = []

    for sheet, df_raw in abas.items():
        var_nome = MAPA_ABAS.get(norm_txt(sheet))
        if not var_nome:
            continue
        if df_raw.shape[0] < 5 or df_raw.shape[1] < 29:
            continue

        ano, mes = extrair_ano_mes(caminho, df_raw)
        if not ano or not mes:
            continue

        header_row = 2
        for r in range(min(6, len(df_raw))):
            vals = [
                pd.to_numeric(df_raw.iloc[r, c], errors="coerce")
                for c in range(1, min(10, df_raw.shape[1]))
            ]
            if vals[:3] == [1.0, 2.0, 3.0]:
                header_row = r
                break

        col_dias = {}
        max_dias_mes = calendar.monthrange(ano, mes)[1]
        for c in range(1, df_raw.shape[1]):
            dia_val = pd.to_numeric(df_raw.iloc[header_row, c], errors="coerce")
            if (
                pd.notna(dia_val)
                and 1 <= int(dia_val) <= max_dias_mes
                and int(dia_val) not in col_dias.values()
            ):
                col_dias[c] = int(dia_val)

        if not col_dias:
            continue

        df_dados = df_raw.iloc[header_row + 1 :].copy()
        cols_keep = [0] + list(col_dias.keys())
        df_dados = df_dados[cols_keep].copy()
        df_dados.columns = ["estacao"] + [col_dias[c] for c in col_dias.keys()]

        df_dados["estacao"] = df_dados["estacao"].apply(limpar_nome_estacao)
        df_dados = df_dados[df_dados["estacao"] != ""].copy()
        mask_rodape = df_dados["estacao"].str.lower().str.startswith(RODAPE_PREFIXOS)
        df_dados = df_dados[~mask_rodape].copy()
        df_dados = df_dados.dropna(subset=list(col_dias.values()), how="all")

        df_long = df_dados.melt(id_vars=["estacao"], var_name="dia", value_name=var_nome)
        df_long["data"] = pd.to_datetime(
            dict(year=ano, month=mes, day=df_long["dia"].astype(int)),
            errors="coerce",
        )
        df_long = df_long.dropna(subset=["data"]).drop(columns=["dia"])

        s_val = df_long[var_nome].astype(str).str.strip().str.replace(",", ".", regex=False)
        s_val = s_val.replace(
            {"*": None, "**": None, "***": None, "-": None, "nan": None, "None": None, "": None}
        )
        df_long[var_nome] = pd.to_numeric(s_val, errors="coerce")

        df_long = df_long.groupby(["data", "estacao"], as_index=False)[var_nome].first()
        dfs_vars.append(df_long)

    if not dfs_vars:
        return pd.DataFrame(), df_cad

    df_merged = dfs_vars[0]
    for df_v in dfs_vars[1:]:
        df_merged = pd.merge(df_merged, df_v, on=["data", "estacao"], how="outer")

    df_merged["arquivo_origem"] = caminho.name
    return df_merged, df_cad


def main():
    inicio = time.time()
    verificar_e_baixar_faltantes()

    arquivos = sorted(
        p for p in PASTA_RAW.rglob("*")
        if p.suffix.lower() in (".xls", ".xlsx") and not p.name.startswith("~$")
    )
    print(f"[2/4] Processando {len(arquivos)} boletins com leitor resiliente...")

    todos_dados = []
    todos_cadastros = []

    for i, arq in enumerate(arquivos, 1):
        df_b, df_c = processar_boletim(arq)
        if not df_b.empty:
            todos_dados.append(df_b)
        if not df_c.empty:
            todos_cadastros.append(df_c)
        if i % 50 == 0 or i == len(arquivos):
            print(f"  Progresso: {i}/{len(arquivos)}...")

    print("[3/4] Consolidando cadastro mestre de estações e coordenadas...")
    df_medicoes = pd.concat(todos_dados, ignore_index=True)
    df_medicoes["municipio_base"] = df_medicoes["estacao"].apply(extrair_municipio_base)

    if todos_cadastros:
        df_cad_all = pd.concat(todos_cadastros, ignore_index=True)
        # Mantém o registro mais recente/completo por município_base
        df_cad_unico = (
            df_cad_all.sort_values("fonte_cadastro")
            .dropna(subset=["codigo_estacao", "latitude"], how="all")
            .groupby("municipio_base", as_index=False)
            .last()
        )
    else:
        df_cad_unico = pd.DataFrame(
            columns=["municipio_base", "codigo_estacao", "rede", "latitude", "longitude", "altitude_m"]
        )

    # Enriquece as medições com código, rede, latitude, longitude e altitude
    df_medicoes = pd.merge(
        df_medicoes,
        df_cad_unico[["municipio_base", "codigo_estacao", "rede", "latitude", "longitude", "altitude_m"]],
        on="municipio_base",
        how="left",
    )

    for col in COLUNAS_FINAIS:
        if col not in df_medicoes.columns:
            df_medicoes[col] = pd.NA
    df_medicoes = (
        df_medicoes[COLUNAS_FINAIS]
        .drop_duplicates(subset=["data", "estacao"], keep="last")
        .sort_values(["data", "estacao"])
        .reset_index(drop=True)
    )

    arquivo_parquet = PASTA_FINAL / "cemtec_ms_blindado.parquet"
    arquivo_duckdb = PASTA_FINAL / "cemtec_ms.duckdb"

    df_medicoes.to_parquet(arquivo_parquet, index=False)

    con = duckdb.connect(str(arquivo_duckdb))
    con.execute(
        "CREATE OR REPLACE TABLE medicoes AS SELECT * FROM read_parquet(?)",
        [str(arquivo_parquet)],
    )
    if not df_cad_unico.empty:
        con.execute("CREATE OR REPLACE TABLE estacoes AS SELECT * FROM df_cad_unico")

    print(f"\n[4/4] Concluído em {time.time() - inicio:.1f}s!")
    print(f"Total de registros únicos: {len(df_medicoes):,}")
    print(f"Estações padronizadas:     {df_medicoes['estacao'].nunique()} (em {df_medicoes['municipio_base'].nunique()} municípios-base)")
    print(f"Registros com Lat/Lon:     {df_medicoes['latitude'].notna().mean()*100:.1f}%")

    print("\n=== COBERTURA POR ANO (MESES DISPONÍVEIS) ===")
    print(con.execute("""
        SELECT
            YEAR(data) AS ano,
            COUNT(DISTINCT MONTH(data)) AS qtd_meses,
            LIST(DISTINCT MONTH(data) ORDER BY MONTH(data)) AS meses,
            COUNT(DISTINCT estacao) AS estacoes,
            COUNT(*) AS registros
        FROM medicoes
        GROUP BY 1
        ORDER BY 1
    """).df().to_string(index=False))

    con.close()


if __name__ == "__main__":
    main()
