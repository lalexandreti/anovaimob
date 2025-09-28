# -*- coding: utf-8 -*-
# PPCA/UnB — Ames Housing
# ANOVA em SalePrice / Preço de venda — com escolha automática do teste e pós-hoc
# Seleção de 3 características exatas ou 3 presets (A/B/C) e dropdown de etiquetas.
# Inclui botão "Limpar" (reset), accordions nos resultados, tabela-resumo do Resultado 1
# e criação de YearBuilt_Q / YearRemodAdd_Q a partir de colunas EN/PT.

import os, io, math, re, unicodedata, traceback
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
import gradio as gr

import matplotlib
matplotlib.use("Agg")  # necessário em ambiente headless
import matplotlib.pyplot as plt
from PIL import Image

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway  # Welch

import scikit_posthocs as sp  # se posthoc_gameshowell não existir, caímos no pingouin

# =============== CONFIG ===============

AUTHOR_NAME = "Luiz Alexandre Rodrigues Silva"

ASSETS = {
    "top_logo": "assets/MARCADOR.png",
    "ppca_logo": "assets/logo_ppca.png",
}

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ames.csv"),
    os.path.join("data", "AmesHousing.csv"),
    os.path.join("data", "ames_traduzido.csv"),
    "ames.csv",
    "AmesHousing.csv",
    "ames_traduzido.csv",
]

# ============== PRESETS E LISTA CURADA ==============

PRESETS = {
    "A – Bairro / Estilo da Casa / Tipo de Telhado": [
        "Bairro", "Estilo da Casa", "Tipo de Telhado"
    ],
    "B – Aquecimento / Elétrica / Ar Condicionado Central": [
        "Aquecimento", "Elétrica", "Ar Condicionado Central"
    ],
    "C – Ano de Construção (Q1..Q4) / Ano de Reforma (Q1..Q4) / Condição Geral": [
        "Ano de Construção (Q1..Q4)", "Ano de Reforma (Q1..Q4)", "Condição Geral"
    ],
}

CURATED_FEATURES_EN = [
    "Neighborhood", "HouseStyle", "RoofStyle",
    "Heating", "Electrical", "CentralAir",
    "YearBuilt_Q", "YearRemodAdd_Q", "OverallCond",
]

# ================== UTILS ==================

def _file_or_none(p: str) -> Optional[str]:
    return p if os.path.exists(p) else None

def _msg_ok(s: str) -> str:   return f"✔️ {s}"
def _msg_warn(s: str) -> str: return f"⚠️ {s}"
def _msg_err(s: str) -> str:  return f"❌ {s}"

def _fig_to_numpy(fig) -> np.ndarray:
    """Converte fig matplotlib em ndarray para gr.Image(type='numpy') e libera memória."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    arr = np.array(im)
    im.close()
    buf.close()
    return arr

def _to_csv_bytes(df: Optional[pd.DataFrame]) -> Optional[bytes]:
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df.to_csv(index=True).encode("utf-8")
    return None

def _norm(s: str) -> str:
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s

def _fmt_num_pt(v: float, casas: int = 2) -> str:
    """Formata número no padrão pt-BR: milhar com ponto e decimal com vírgula."""
    try:
        if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
            return "-"
        s = f"{float(v):,.{casas}f}"
        # troca: 1,234,567.89  ->  1.234.567,89
        return s.replace(",", "§").replace(".", ",").replace("§", ".")
    except Exception:
        return str(v)



# ================== TARGET ==================

TARGET_ALIASES = [
    "SalePrice", "Sale Price", "Sale_Price",
    "PrecoVenda", "PreçoVenda", "Preço_Venda", "Preco_Venda",
    "Preco de Venda", "Preço de Venda", "ValorVenda", "Valor_Venda",
]

def detectar_target(df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    nmap = {_norm(c): c for c in cols}
    for alias in TARGET_ALIASES:
        key = _norm(alias)
        if key in nmap:
            return nmap[key]
    for c in cols:
        if "price" in _norm(c):
            return c
    return None

# ============== ETIQUETAS & ALIASES ==============

FEATURE_ALIASES: Dict[str, List[str]] = {
    # Localização
    "Bairro": ["Neighborhood", "Bairro", "Bairros"],
    # Garagem
    "Tipo de Garagem": ["GarageType", "TipoGaragem", "Tipo de Garagem"],
    "Acabamento da Garagem": ["GarageFinish", "AcabamentoGaragem", "Acabamento da Garagem"],
    "Condição da Garagem": ["GarageCond", "CondicaoGaragem", "CondiçãoGaragem", "Condição da Garagem"],
    "Qualidade da Garagem": ["GarageQual", "QualidadeGaragem", "Qualidade da Garagem"],
    # Lareira
    "Qualidade da Lareira": ["FireplaceQu", "QualidadeLareira", "Qualidade da Lareira"],
    # Condição/qualidade geral
    "Condição Geral": ["OverallCond", "Overall Cond", "CondicaoGeral", "CondiçãoGeral", "Condição Geral"],
    "Qualidade Geral": ["OverallQual", "Overall Qual", "QualidadeGeral", "Qualidade Geral"],
    # Estilo/Tipo construção
    "Estilo da Casa": ["HouseStyle", "House Style", "EstiloCasa", "Estilo da Casa"],
    "Tipo de Construção": ["BldgType", "Bldg Type", "TipoConstrucao", "Tipo de Construção"],
    # Sistemas e outros
    "Ar Condicionado Central": ["CentralAir", "ArCondicionadoCentral", "Ar Condicionado Central"],
    "Fundação": ["Foundation", "Fundacao", "Fundação"],
    "Aquecimento": ["Heating", "Aquecimento"],
    "Elétrica": ["Electrical", "Eletrica", "Elétrica"],
    # Materiais / exterior
    "Material Exterior (1)": ["Exterior1st", "MaterialExterior1", "RevestimentoExterno1", "Material Exterior 1"],
    "Material Exterior (2)": ["Exterior2nd", "MaterialExterior2", "RevestimentoExterno2", "Material Exterior 2"],
    "Material da Fachada": ["MasVnrType", "TipoRevestimentoAlvenaria", "Material de Alvenaria"],
    # Telhado
    "Tipo de Telhado": ["RoofStyle", "EstiloTelhado", "Tipo de Cobertura"],
    "Material do Telhado": ["RoofMatl", "MaterialTelhado", "Material da Cobertura"],
    # Porão / Cozinha
    "Qualidade da Cozinha": ["KitchenQual", "QualidadeCozinha"],
    "Qualidade do Porão": ["BsmtQual", "QualidadePorão", "QualidadePorao"],
    "Condição do Porão": ["BsmtCond", "CondicaoPorao", "CondiçãoPorão"],
    "Exposição do Porão": ["BsmtExposure", "ExposicaoPorao", "ExposiçãoPorão"],
    # Lote / Zona
    "Forma do Lote": ["LotShape", "FormaLote"],
    "Configuração do Lote": ["LotConfig", "ConfiguracaoLote"],
    "Zoneamento": ["MSZoning", "Zoneamento"],
    # Via pública / beco
    "Condição da Rua": ["Street", "Rua", "TipoRua"],
    "Condição do Beco": ["Alley", "Beco"],
    # Quartis (criadas no carregamento)
    "Ano de Construção (Q1..Q4)": ["YearBuilt_Q"],
    "Ano de Reforma (Q1..Q4)": ["YearRemodAdd_Q"],
}

LEGACY_TAGS_EN = [
    "Neighborhood", "GarageType", "GarageFinish", "GarageCond", "GarageQual",
    "FireplaceQu", "OverallCond", "OverallQual", "Electrical",
    "HouseStyle", "BldgType", "CentralAir", "Foundation", "Heating",
    "YearBuilt_Q", "YearRemodAdd_Q",
    "Exterior1st", "Exterior2nd", "MasVnrType", "RoofStyle", "RoofMatl",
    "KitchenQual", "BsmtQual", "BsmtCond", "BsmtExposure", "LotShape",
    "LotConfig", "MSZoning", "Street", "Alley",
]

def resolve_feature(display_or_column: str, df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    normmap = {_norm(c): c for c in cols}
    # Já é coluna real?
    if _norm(display_or_column) in normmap:
        return normmap[_norm(display_or_column)]
    # Mapa PT→EN/coluna real
    if display_or_column in FEATURE_ALIASES:
        for al in FEATURE_ALIASES[display_or_column]:
            if _norm(al) in normmap:
                return normmap[_norm(al)]
    # Legacy EN diretos
    for al in LEGACY_TAGS_EN:
        if _norm(display_or_column) == _norm(al) and _norm(al) in normmap:
            return normmap[_norm(al)]
    # Heurística
    key = _norm(display_or_column)
    for c in cols:
        if key and (key in _norm(c) or _norm(c) in key):
            return c
    return None

def listar_categoricas(df: pd.DataFrame, max_card: int = 30) -> List[str]:
    out = []
    for c in df.columns:
        if df[c].dtype.name in ("object", "category", "bool"):
            k = df[c].nunique(dropna=True)
            if 2 <= k <= max_card:
                out.append(c)
    return sorted(out)

# ============== QUARTIS (EN ↔ PT) ==============

YEARBUILT_ALIASES = [
    "YearBuilt", "AnoConstrucao", "AnoConstrução", "Ano de Construção",
    "Ano_Construcao", "Ano_Construção"
]
YEARREMOD_ALIASES = [
    "YearRemodAdd", "AnoReforma", "Ano de Reforma", "AnoReformaOuAdicao",
    "Ano Reforma ou Adição", "Ano_Reforma", "Ano_Reforma_ou_Adicao",
    "Ano de Reforma ou Adição"
]

def _find_col(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cand_norm = {_norm(x) for x in candidates}
    for c in df.columns:
        if _norm(c) in cand_norm:
            return c
    return None

def _ensure_quartile_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # YearBuilt_Q
    if "YearBuilt_Q" not in df.columns:
        src_yb = "YearBuilt" if "YearBuilt" in df.columns else _find_col(df, YEARBUILT_ALIASES)
        if src_yb is not None:
            s = pd.to_numeric(df[src_yb], errors="coerce")
            try:
                df["YearBuilt_Q"] = pd.qcut(s, 4, labels=["Q1","Q2","Q3","Q4"])
            except Exception:
                df["YearBuilt_Q"] = pd.cut(s, bins=4, labels=["Q1","Q2","Q3","Q4"])

    # YearRemodAdd_Q
    if "YearRemodAdd_Q" not in df.columns:
        src_yr = "YearRemodAdd" if "YearRemodAdd" in df.columns else _find_col(df, YEARREMOD_ALIASES)
        if src_yr is not None:
            s = pd.to_numeric(df[src_yr], errors="coerce")
            try:
                df["YearRemodAdd_Q"] = pd.qcut(s, 4, labels=["Q1","Q2","Q3","Q4"])
            except Exception:
                df["YearRemodAdd_Q"] = pd.cut(s, bins=4, labels=["Q1","Q2","Q3","Q4"])

    return df

# ============== DADOS & EDA ==============

def carregar_dados(arquivo: Optional[gr.File]):
    try:
        if arquivo is not None and hasattr(arquivo, "name"):
            df = pd.read_csv(arquivo.name)
            df = _ensure_quartile_cols(df)
            return df, _msg_ok(f"CSV carregado do upload: {os.path.basename(arquivo.name)}")
        for p in DEFAULT_DATA_CANDIDATES:
            if os.path.exists(p):
                df = pd.read_csv(p)
                df = _ensure_quartile_cols(df)
                return df, _msg_ok(f"CSV carregado de: {p}")
        return None, _msg_warn("Nenhum CSV encontrado. Envie um arquivo ou coloque data/ames*.csv no repositório.")
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

def eda_basica(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        return _msg_err(f"Coluna alvo '{target_col}' não encontrada."), None, None

    y = pd.to_numeric(df[target_col], errors="coerce")
    y_valid = y.dropna()

    # estatísticos
    desc = y_valid.describe(percentiles=[0.25, 0.5, 0.75])
    faltantes = int(y.isna().sum())
    skew = float(y_valid.skew()) if len(y_valid) > 2 else float("nan")
    kurt = float(y_valid.kurtosis()) if len(y_valid) > 3 else float("nan")

    # tabela markdown
    linhas = [
        f"### Resumo estatístico de **{target_col}**",
        "",
        "| Medida | Valor |",
        "|---:|---:|",
        f"| Contagem | {int(desc['count']):,}".replace(",", "."),
        f"| Média | { _fmt_num_pt(desc['mean'], 2) } |",
        f"| Desvio-padrão | { _fmt_num_pt(desc['std'], 2) } |",
        f"| Mínimo | { _fmt_num_pt(desc['min'], 2) } |",
        f"| 1º quartil (Q1) | { _fmt_num_pt(desc['25%'], 2) } |",
        f"| Mediana (Q2) | { _fmt_num_pt(desc['50%'], 2) } |",
        f"| 3º quartil (Q3) | { _fmt_num_pt(desc['75%'], 2) } |",
        f"| Máximo | { _fmt_num_pt(desc['max'], 2) } |",
        f"| Faltantes | {faltantes:,}".replace(",", "."),
        f"| Assimetria (skew) | { _fmt_num_pt(skew, 3) } |",
        f"| Curtose | { _fmt_num_pt(kurt, 3) } |",
        "",
    ]
    texto_md = "\n".join(linhas)

    # figuras
    fig1 = plt.figure(figsize=(6, 4))
    plt.hist(y_valid, bins=40)
    plt.title(f"Histograma de {target_col}")
    plt.xlabel(target_col); plt.ylabel("Frequência")
    hist_np = _fig_to_numpy(fig1)

    fig2 = plt.figure(figsize=(5, 4))
    plt.boxplot(y_valid, vert=True, showmeans=True)
    plt.title(f"Boxplot de {target_col}"); plt.ylabel(target_col)
    box_np = _fig_to_numpy(fig2)

    return texto_md, hist_np, box_np


# ============== TESTES =================

def _qqplot(residuos: np.ndarray, titulo: str) -> np.ndarray:
    fig = plt.figure(figsize=(5,5))
    ax = fig.add_subplot(111)
    sm.ProbPlot(residuos).qqplot(line="45", ax=ax)
    ax.set_title(titulo)
    return _fig_to_numpy(fig)

def teste_pressupostos(y: pd.Series, g: pd.Series, run_ks=False):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    model = smf.ols("y ~ C(g)", data=df_tmp).fit()
    residuos = model.resid
    sh_stat, sh_p = stats.shapiro(residuos)
    groups = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in df_tmp["g"].unique()]
    lev_stat, lev_p = stats.levene(*groups, center="median")
    ks_stat, ks_p = (np.nan, np.nan)
    if run_ks:
        std = residuos.std(ddof=1) or 1.0
        z = (residuos - residuos.mean()) / std
        ks_stat, ks_p = stats.kstest(z, "norm")
    return {
        "model": model,
        "residuos": residuos,
        "shapiro": (float(sh_stat), float(sh_p)),
        "levene": (float(lev_stat), float(lev_p)),
        "ks": (float(ks_stat) if not math.isnan(ks_stat) else np.nan,
               float(ks_p) if not math.isnan(ks_p) else np.nan),
        "qq_np": _qqplot(residuos, "QQ-Plot dos Resíduos (OLS)"),
    }

def anova_classica(model):
    return anova_lm(model, typ=2)

def anova_welch(y: pd.Series, g: pd.Series):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    res = anova_oneway(df_tmp["y"].values, df_tmp["g"].values, use_var="unequal")
    df_between = res.df[0] if isinstance(res.df, tuple) else res.df
    return float(res.statistic), float(res.pvalue), int(df_between)

def kruskal_test(y, g):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    groups = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in df_tmp["g"].unique()]
    H, p = stats.kruskal(*groups)
    return float(H), float(p)

def posthoc_tukey(y, g):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    tuk = pairwise_tukeyhsd(endog=df_tmp["y"], groups=df_tmp["g"], alpha=0.05)
    return pd.DataFrame(tuk.summary().data[1:], columns=tuk.summary().data[0])

def posthoc_games_howell(y, g):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    try:
        return sp.posthoc_gameshowell(df_tmp, val_col="y", group_col="g", p_adjust=None)
    except AttributeError:
        import pingouin as pg
        res = pg.pairwise_gameshowell(dv="y", between="g", data=df_tmp)
        res = res.rename(columns={
            "A": "Grupo A", "B": "Grupo B",
            "mean(A)": "Média A", "mean(B)": "Média B",
            "diff": "Diferença", "se": "Erro-padrão",
            "T": "Estatística T", "df": "gl",
            "pval": "p-valor", "hedges": "Hedges g"
        })
        return res

def grafico_box(y, g, titulo) -> np.ndarray:
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    ordem = df_tmp.groupby("g")["y"].median().sort_values().index.tolist()
    data_plot = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in ordem]
    fig = plt.figure(figsize=(max(6, min(12, len(ordem) * 0.5)), 4.8))
    plt.boxplot(data_plot, showmeans=True)
    plt.xticks(range(1, len(ordem) + 1), ordem, rotation=45, ha="right")
    plt.title(titulo); plt.ylabel("Alvo")
    return _fig_to_numpy(fig)

def montar_resumo(carac_exib: str, carac_col: str, explic_md: str, target_col: str) -> str:
    linhas = [l.strip() for l in explic_md.splitlines() if l.strip()]
    metodo = next((l for l in linhas if l.startswith("**Método escolhido**")), "")
    sh = next((l for l in linhas if l.startswith("Shapiro-Wilk")), "")
    le = next((l for l in linhas if l.startswith("Levene")), "")
    return (f"Para a característica '{carac_exib}' (coluna: {carac_col}), com alvo '{target_col}', "
            f"os pressupostos foram avaliados ({sh}; {le}). "
            f"Adotou-se {metodo.replace('**','')}. Detalhes e comparações no apêndice.")

# ============== PIPELINE de 1 CARACTERÍSTICA ==============

def analisar_caracteristica(df, carac_exib_ou_col, target_col, max_niveis, alpha=0.05, run_ks=False):
    """Retorna (texto, box_np, qq_np, tab_princ, tab_post, csv_princ, csv_post, resumo, tab_resumo_min)"""
    try:
        carac_col = resolve_feature(carac_exib_ou_col, df)
        if carac_col is None or target_col not in df.columns:
            return _msg_err("Colunas inválidas (verifique etiqueta e alvo)."), None, None, None, None, None, None, "", pd.DataFrame()

        cont = df[carac_col].value_counts(dropna=False)
        niveis = cont.head(max_niveis).index.tolist()
        aviso = _msg_warn(f"{carac_col} tem {len(cont)} níveis; truncado para Top-{max_niveis}.") if len(cont) > max_niveis else ""
        df_ = df.loc[df[carac_col].isin(niveis), [target_col, carac_col]].dropna().copy()
        df_[carac_col] = df_[carac_col].astype("category")
        y, g = df_[target_col], df_[carac_col]

        tst = teste_pressupostos(y, g, run_ks)
        sh_stat, sh_p = tst["shapiro"]
        lev_stat, lev_p = tst["levene"]
        ks_stat, ks_p = tst["ks"]
        normal_ok, homoc_ok = (sh_p >= alpha), (lev_p >= alpha)

        explic = []
        if aviso: explic.append(aviso)
        explic += [
            f"Característica analisada: **{carac_exib_ou_col}** (coluna real: {carac_col})",
            f"Níveis considerados: {len(niveis)} (α={alpha:.3f})",
            f"Shapiro-Wilk (resíduos): estat={sh_stat:.3f}, p={sh_p:.4g} → {'Normalidade OK' if normal_ok else 'Violação'}",
            f"Levene: estat={lev_stat:.3f}, p={lev_p:.4g} → {'Homogeneidade OK' if homoc_ok else 'Heterocedasticidade'}",
        ]
        if run_ks and not math.isnan(ks_p):
            explic.append(f"KS(resíduos): estat={ks_stat:.3f}, p={ks_p:.4g} (diagnóstico complementar)")

        box_np = grafico_box(y, g, f"{target_col} por níveis de {carac_col}")
        qq_np  = tst["qq_np"]

        tab_princ, tab_post, metodo, posthoc = None, None, "", "—"
        if normal_ok and homoc_ok:
            aov = anova_classica(tst["model"]); tab_princ = aov
            p_glob = float(aov["PR(>F)"][0]); metodo = "ANOVA clássica"
            if p_glob < alpha: tab_post, posthoc = posthoc_tukey(y, g), "Tukey HSD"
        elif normal_ok and not homoc_ok:
            Fw, pw, dfb = anova_welch(y, g)
            tab_princ = pd.DataFrame({"F (Welch)":[Fw], "p-valor":[pw], "df_between":[dfb]})
            metodo = "Welch ANOVA"
            if pw < alpha: tab_post, posthoc = posthoc_games_howell(y, g), "Games-Howell"
        else:
            H, pk = kruskal_test(y, g)
            tab_princ = pd.DataFrame({"H (Kruskal-Wallis)":[H], "p-valor":[pk]})
            metodo = "Kruskal–Wallis"
            if pk < alpha: tab_post, posthoc = posthoc_games_howell(y, g), "Games-Howell"

        explic.append(f"**Método escolhido**: {metodo} | Pós-hoc: {posthoc}")

        csv_princ = _to_csv_bytes(tab_princ)
        csv_post  = _to_csv_bytes(tab_post)
        resumo = montar_resumo(carac_exib_ou_col, carac_col, "\n".join(explic), target_col)

        # Tabela-resumo compacta (para mostrar no Resultado 1)
        tab_resumo_min = pd.DataFrame([{
            "Característica": str(carac_exib_ou_col),
            "Coluna real": str(carac_col),
            "N níveis": int(len(niveis)),
            "Normalidade (Shapiro)": "OK" if normal_ok else "Violada",
            "Homogeneidade (Levene)": "OK" if homoc_ok else "Violada",
            "Método": metodo,
            "Pós-hoc": posthoc
        }])

        return "\n".join(explic), box_np, qq_np, tab_princ, tab_post, csv_princ, csv_post, resumo, tab_resumo_min
    except Exception as e:
        return _msg_err(f"Erro ao analisar '{carac_exib_ou_col}': {e}\n{traceback.format_exc()}"), None, None, None, None, None, None, "", pd.DataFrame()

# ============== UI TEXTOS ==============

HEADER_MD = f"""
# 🧪 ANOVA — Ames Housing, usando uma tabela traduzida (UnB/PPCA)

Aplicação desenvolvida pelo Mestrando **{AUTHOR_NAME}**.

Selecione **exatamente 3 características** ou use um **preset (A/B/C)**. O botão **RODAR** só habilita com 3.
Há também um **Dropdown de Etiqueta** com todas as colunas categóricas possíveis (inclui *_Q).
"""

FOOTER_MD = """
Compatível com bases Ames em inglês ou traduzidas (colunas com acentos/espaços).
Programa de Pós-Graduação em Computação Aplicada (PPCA) — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
label.svelte-1ipelgc input[type="checkbox"] + span {
  border-radius: 999px !important;
  padding: 6px 12px !important;
  border: 1px solid var(--border-color-primary);
}
.svelte-1ipelgc img, .gr-image img {
  margin-left: auto; margin-right: auto; display: block;
}
# Ajusta os textareas dos resumos #
#resumo1 textarea,
#resumo2 textarea,
#resumo3 textarea {
  min-height: 220px !important;
  max-height: none !important;
  overflow-y: auto !important;
  font-size: 0.95rem;
  line-height: 1.35;
  resize: vertical !important;

# Tabelas do resumo: bordas suaves e espaçamento melhor no tema escuro #
.markdown-body table {
  border-collapse: collapse;
}
.markdown-body table td, 
.markdown-body table th {
  border: 1px solid var(--border-color-primary);
  padding: 6px 10px;
  
}
"""

# ============== VALIDAÇÃO EXTRA ==============

def validar_features(df: pd.DataFrame, labels: List[str]) -> Tuple[List[str], List[str]]:
    """Retorna (ok, faltando) com base no mapeamento resolve_feature."""
    ok, faltando = [], []
    for lab in labels:
        if resolve_feature(lab, df) is not None:
            ok.append(lab)
        else:
            faltando.append(lab)
    return ok, faltando

# ============== UI CALLBACKS ==============

def _all_categorical_columns(df: pd.DataFrame, max_card: int = 30) -> List[str]:
    cats = []
    for c in df.columns:
        if df[c].dtype == "object" or str(df[c].dtype) == "category" or c.endswith("_Q") or df[c].dtype == "bool":
            k = df[c].nunique(dropna=True) if hasattr(df[c], "nunique") else 0
            if 2 <= k <= max_card:
                cats.append(c)
    return sorted(set(cats))

def ui_run(arquivo, max_niveis, alpha, do_ks, chosen_tags, etiqueta_col):
    df, msg = carregar_dados(arquivo)
    if df is None:
        return (msg, None, None,
                "", None, None, pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame(),
                "", None, None, pd.DataFrame(), pd.DataFrame(), "",
                "", None, None, pd.DataFrame(), pd.DataFrame(), "",
                gr.update(choices=[], value=None),  # dropdown
                gr.update(interactive=False))       # botão

    target_col = detectar_target(df)
    if target_col is None:
        return (_msg_err("Não encontrei a coluna alvo (ex.: 'SalePrice' ou 'Preço de Venda')."), None, None,
                "", None, None, pd.DataFrame(), pd.DataFrame(), "", pd.DataFrame(),
                "", None, None, pd.DataFrame(), pd.DataFrame(), "",
                "", None, None, pd.DataFrame(), pd.DataFrame(), "",
                gr.update(choices=_all_categorical_columns(df, int(max_niveis)), value=None),
                gr.update(interactive=False))

    resumo, hist_np, box_np = eda_basica(df, target_col)
    status = msg + "\n\n" + resumo

    selected = list(chosen_tags or [])
    selected_ok, faltando = validar_features(df, selected)
    if faltando:
        status += "\n\n" + _msg_warn(f"As seguintes características não foram encontradas na base: {', '.join(faltando)}")
    enable_btn = (len(selected_ok) == 3)

    outs = []
    if enable_btn:
        for lab in selected_ok:
            outs.append(analisar_caracteristica(df, lab, target_col, int(max_niveis), float(alpha), bool(do_ks)))
    while len(outs) < 3:
        outs.append(("", None, None, None, None, None, None, "", pd.DataFrame()))

    (t1, b1, q1, tab1, ph1, csv1a, csv1b, r1, sum1), \
    (t2, b2, q2, tab2, ph2, csv2a, csv2b, r2, _), \
    (t3, b3, q3, tab3, ph3, csv3a, csv3b, r3, _) = outs[:3]

    etiqueta_choices = _all_categorical_columns(df, int(max_niveis))
    return (
        status, hist_np, box_np,
        t1, b1, q1, (tab1 if isinstance(tab1, pd.DataFrame) else pd.DataFrame()),
        (ph1 if isinstance(ph1, pd.DataFrame) else pd.DataFrame()), r1, (sum1 if isinstance(sum1, pd.DataFrame) else pd.DataFrame()),
        t2, b2, q2, (tab2 if isinstance(tab2, pd.DataFrame) else pd.DataFrame()),
        (ph2 if isinstance(ph2, pd.DataFrame) else pd.DataFrame()), r2,
        t3, b3, q3, (tab3 if isinstance(tab3, pd.DataFrame) else pd.DataFrame()),
        (ph3 if isinstance(ph3, pd.DataFrame) else pd.DataFrame()), r3,
        gr.update(choices=etiqueta_choices, value=None),   # atualiza dropdown (choices)
        gr.update(interactive=enable_btn)                  # habilita/desabilita botão
    )

def on_tags_change(selected_list):
    n = 0 if selected_list is None else len(selected_list)
    return gr.update(interactive=(n == 3))

def on_preset_change(preset_key, df_tag_labels):
    chosen_display = PRESETS.get(preset_key, [])
    chosen_display = [x for x in chosen_display if x in df_tag_labels]
    return (
        gr.update(value=chosen_display, choices=df_tag_labels),
        gr.update(interactive=(len(chosen_display) == 3))
    )

def ui_clear():
    """Reseta outputs, desmarca seleções/preset e desabilita botão Rodar."""
    empty_df = pd.DataFrame()
    none_img = None
    empty_txt = ""
    return (
        empty_txt, none_img, none_img,                     # status, hist, box do alvo
        empty_txt, none_img, none_img, empty_df, empty_df, empty_txt, empty_df,  # bloco 1 + sum1
        empty_txt, none_img, none_img, empty_df, empty_df, empty_txt,            # bloco 2
        empty_txt, none_img, none_img, empty_df, empty_df, empty_txt,            # bloco 3
        gr.update(choices=[], value=None),                 # etiqueta_col
        gr.update(interactive=False),                      # btn (desabilita)
        gr.update(value=[]),                               # tags (desmarca)
        gr.update(value=None)                              # preset (limpa)
    )

# ============== UI BUILD ==============

with gr.Blocks(title="ANOVA — Ames Housing (UnB/PPCA)", css=CUSTOM_CSS) as demo:
    with gr.Column():
        if _file_or_none(ASSETS["top_logo"]):
            gr.Image(value=ASSETS["top_logo"], show_download_button=False, interactive=False, label="", height=140)
        if _file_or_none(ASSETS["ppca_logo"]):
            gr.Image(value=ASSETS["ppca_logo"], show_download_button=False, interactive=False, label="", height=60)

    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV (opcional; se data/ames*.csv existir, carrega automático)")
            max_niveis = gr.Slider(2, 30, value=12, step=1, label="Máx. de níveis por característica (Top-N)")
            alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.001, label="Nível de significância (α)")
            do_ks = gr.Checkbox(value=False, label="Rodar KS nos resíduos (diagnóstico extra)")

            preset = gr.Radio(
                label="Situações pré-definidas",
                choices=list(PRESETS.keys()),
                value=None
            )

            tags = gr.CheckboxGroup(
                label="Características (escolha exatamente 3)",
                choices=list(FEATURE_ALIASES.keys()),
                value=[]
            )

            etiqueta_col = gr.Dropdown(
                label="Etiqueta (lista com todas as colunas categóricas)",
                choices=[], value=None, allow_custom_value=False
            )

            with gr.Row():
                btn = gr.Button("RODAR", variant="primary", interactive=False)
                btn_clear = gr.Button("Limpar", variant="secondary")

        with gr.Column(scale=2):
            status_md = gr.Markdown()
            gr.Markdown("### EDA do alvo (Preço de venda / SalePrice)")
            img_hist = gr.Image(type="numpy", label="Histograma do alvo",
                                interactive=False, show_download_button=False)
            img_box  = gr.Image(type="numpy", label="Boxplot do alvo",
                                interactive=False, show_download_button=False)

            gr.Markdown("---")
            gr.Markdown("## Resultados por característica")

            # ===== Resultado 1 =====
            with gr.Accordion("📊 Resultado 1 — Detalhes", open=True):
                out_txt1 = gr.Markdown()
                with gr.Row():
                    out_box1 = gr.Image(type="numpy", label="Boxplot por níveis",
                                        interactive=False, show_download_button=False)
                    out_qq1  = gr.Image(type="numpy", label="QQ-plot dos resíduos",
                                        interactive=False, show_download_button=False)
                with gr.Row():
                    out_tab1 = gr.Dataframe(label="Teste global (ANOVA / Welch / Kruskal)", interactive=False)
                    out_ph1  = gr.Dataframe(label="Pós-hoc (Tukey / Games-Howell)", interactive=False)
                resumo1  = gr.Textbox(label="Resumo para relatório", lines=10, max_lines=50,
                                      show_copy_button=True, elem_id="resumo1")
                sum_tab1 = gr.Dataframe(label="Resumo compacto", interactive=False)

            # ===== Resultado 2 =====
            with gr.Accordion("📊 Resultado 2 — Detalhes", open=False):
                out_txt2 = gr.Markdown()
                with gr.Row():
                    out_box2 = gr.Image(type="numpy", interactive=False, show_download_button=False)
                    out_qq2  = gr.Image(type="numpy", interactive=False, show_download_button=False)
                with gr.Row():
                    out_tab2 = gr.Dataframe(interactive=False)
                    out_ph2  = gr.Dataframe(interactive=False)
                resumo2  = gr.Textbox(label="Resumo para relatório", lines=10, max_lines=50,
                                      show_copy_button=True, elem_id="resumo2")

            # ===== Resultado 3 =====
            with gr.Accordion("📊 Resultado 3 — Detalhes", open=False):
                out_txt3 = gr.Markdown()
                with gr.Row():
                    out_box3 = gr.Image(type="numpy", interactive=False, show_download_button=False)
                    out_qq3  = gr.Image(type="numpy", interactive=False, show_download_button=False)
                with gr.Row():
                    out_tab3 = gr.Dataframe(interactive=False)
                    out_ph3  = gr.Dataframe(interactive=False)
                resumo3  = gr.Textbox(label="Resumo para relatório", lines=10, max_lines=50,
                                      show_copy_button=True, elem_id="resumo3")

    # Clique do botão — retorna também as choices para o dropdown e o estado do botão
    evt = btn.click(
        fn=ui_run,
        inputs=[arquivo, max_niveis, alpha, do_ks, tags, etiqueta_col],
        outputs=[
            status_md, img_hist, img_box,
            out_txt1, out_box1, out_qq1, out_tab1, out_ph1, resumo1, sum_tab1,
            out_txt2, out_box2, out_qq2, out_tab2, out_ph2, resumo2,
            out_txt3, out_box3, out_qq3, out_tab3, out_ph3, resumo3,
            etiqueta_col,  # atualiza choices (via gr.update)
            btn            # atualiza habilitação (interactive, via gr.update)
        ]
    )

    # Habilita/desabilita o botão quando o usuário muda as tags
    tags.change(fn=on_tags_change, inputs=[tags], outputs=[btn])

    # Aplicar preset: troca seleção de 'tags' e já define o estado do botão
    preset.change(
        fn=on_preset_change,
        inputs=[preset, gr.State(list(FEATURE_ALIASES.keys()))],
        outputs=[tags, btn]
    )

    # Limpar tudo
    btn_clear.click(
        fn=ui_clear,
        inputs=None,
        outputs=[
            status_md, img_hist, img_box,
            out_txt1, out_box1, out_qq1, out_tab1, out_ph1, resumo1, sum_tab1,
            out_txt2, out_box2, out_qq2, out_tab2, out_ph2, resumo2,
            out_txt3, out_box3, out_qq3, out_tab3, out_ph3, resumo3,
            etiqueta_col, btn, tags, preset
        ]
    )

    gr.Markdown(FOOTER_MD)

# ============== LAUNCH ==============
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
