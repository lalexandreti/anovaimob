# -*- coding: utf-8 -*-
# PPCA/UnB — Tarefa 3 (Ames Housing)
# ANOVA em SalePrice / Preço de venda — com escolha automática do teste e pós-hoc
# Compatível com base original (EN) e traduzida (PT). Inclui menu rápido, extras como dropdowns,
# limite de 5 etiquetas e gráficos sem opção de upload/download.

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
    "top_logo": "assets/MARCADOR.png",     # marcador UnB (topo)
    "ppca_logo": "assets/logo_ppca.png",   # logo PPCA logo abaixo
}

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ames.csv"),
    os.path.join("data", "AmesHousing.csv"),
    os.path.join("data", "ames_traduzido.csv"),
    "ames.csv",
    "AmesHousing.csv",
    "ames_traduzido.csv",
]

# ================== UTILS ==================

def _file_or_none(p: str) -> Optional[str]:
    return p if os.path.exists(p) else None

def _msg_ok(s: str) -> str:   return f"✔️ {s}"
def _msg_warn(s: str) -> str: return f"⚠️ {s}"
def _msg_err(s: str) -> str:  return f"❌ {s}"

def _fig_to_numpy(fig) -> np.ndarray:
    """Converte fig matplotlib em ndarray para gr.Image(type='numpy')."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    return np.array(im)

def _to_csv_bytes(df: Optional[pd.DataFrame]) -> Optional[bytes]:
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df.to_csv(index=True).encode("utf-8")
    return None

def _norm(s: str) -> str:
    """Normaliza texto: minúsculas, sem acento, alfanumérico apenas."""
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", "", s)
    return s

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
}

LEGACY_TAGS_EN = [
    "Neighborhood", "GarageType", "GarageFinish", "GarageCond", "GarageQual",
    "FireplaceQu", "OverallCond", "OverallQual",
    "HouseStyle", "BldgType", "CentralAir", "Foundation", "Heating",
    "Exterior1st", "Exterior2nd", "MasVnrType", "RoofStyle", "RoofMatl",
    "KitchenQual", "BsmtQual", "BsmtCond", "BsmtExposure", "LotShape",
    "LotConfig", "MSZoning", "Street", "Alley",
]

def resolve_feature(display_or_column: str, df: pd.DataFrame) -> Optional[str]:
    cols = list(df.columns)
    normmap = {_norm(c): c for c in cols}

    # já é uma coluna real?
    if _norm(display_or_column) in normmap:
        return normmap[_norm(display_or_column)]

    # procurar nas etiquetas PT
    if display_or_column in FEATURE_ALIASES:
        for al in FEATURE_ALIASES[display_or_column]:
            if _norm(al) in normmap:
                return normmap[_norm(al)]

    # nomes EN comuns
    for al in LEGACY_TAGS_EN:
        if _norm(display_or_column) == _norm(al) and _norm(al) in normmap:
            return normmap[_norm(al)]

    # heurística simples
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

def build_available_tags(df: pd.DataFrame, max_card: int) -> Tuple[List[str], List[str]]:
    """Retorna (etiquetas PT que mapeiam no DF, lista de categóricas reais p/ extras)."""
    cols = list(df.columns)
    normmap = {_norm(c): c for c in cols}
    display_tags = []
    for display_name, aliases in FEATURE_ALIASES.items():
        for al in aliases:
            if _norm(al) in normmap:
                col = normmap[_norm(al)]
                k = df[col].nunique(dropna=True)
                if 2 <= k <= max_card:
                    display_tags.append(display_name)
                    break
    extra_choices = listar_categoricas(df, max_card=max_card)
    if not display_tags:
        display_tags = extra_choices[:10]
    return display_tags, extra_choices

# ============== DADOS & EDA ==============

def carregar_dados(arquivo: Optional[gr.File]):
    try:
        if arquivo is not None and hasattr(arquivo, "name"):
            df = pd.read_csv(arquivo.name)
            return df, _msg_ok(f"CSV carregado do upload: {os.path.basename(arquivo.name)}")
        for p in DEFAULT_DATA_CANDIDATES:
            if os.path.exists(p):
                df = pd.read_csv(p)
                return df, _msg_ok(f"CSV carregado de: {p}")
        return None, _msg_warn("Nenhum CSV encontrado. Envie um arquivo ou coloque data/ames*.csv no repositório.")
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

def eda_basica(df: pd.DataFrame, target_col: str):
    if target_col not in df.columns:
        return _msg_err(f"Coluna alvo '{target_col}' não encontrada."), None, None
    y = df[target_col].dropna()
    texto = []
    texto.append(f"**Resumo estatístico de {target_col}**")
    texto.append(str(y.describe()))

    fig1 = plt.figure(figsize=(6,4))
    plt.hist(y, bins=40)
    plt.title(f"Histograma de {target_col}")
    plt.xlabel(target_col); plt.ylabel("Frequência")
    hist_np = _fig_to_numpy(fig1)

    fig2 = plt.figure(figsize=(5,4))
    plt.boxplot(y, vert=True, showmeans=True)
    plt.title(f"Boxplot de {target_col}"); plt.ylabel(target_col)
    box_np = _fig_to_numpy(fig2)

    return "\n".join(texto), hist_np, box_np

# ============== TESTES =================

def _qqplot(residuos: np.ndarray, titulo: str) -> np.ndarray:
    """QQ-plot corrigido: desenha no ax passado (evita figura em branco)."""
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
    """Usa scikit-posthocs; se indisponível, fallback para pingouin."""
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
    try:
        carac_col = resolve_feature(carac_exib_ou_col, df)
        if carac_col is None or target_col not in df.columns:
            return _msg_err("Colunas inválidas (verifique etiqueta e alvo)."), None, None, None, None, None, None, ""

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

        return "\n".join(explic), box_np, qq_np, tab_princ, tab_post, csv_princ, csv_post, resumo
    except Exception as e:
        return _msg_err(f"Erro ao analisar '{carac_exib_ou_col}': {e}\n{traceback.format_exc()}"), None, None, None, None, None, None, ""

# ============== UI TEXTOS ==============

HEADER_MD = f"""
# 🧪 ANOVA — Ames Housing / Ames traduzido (UnB/PPCA)

Aplicação desenvolvida pelo Mestrando **{AUTHOR_NAME}**.

Investiga, via **ANOVA**, se características (ex.: **Bairro**, **Tipo de Garagem**, **Qualidade da Lareira**, **Condição/Qualidade Geral**)
influenciam o **preço médio de venda**. A aplicação verifica os **pressupostos** (normalidade/homocedasticidade).
Se violados, usa **alternativas robustas** (Welch, Kruskal–Wallis) e **pós-hoc** adequado (Tukey / Games-Howell), com justificativa automática.

**Como usar:**
1) Carregue a base (EN ou PT).  
2) Selecione até **5 etiquetas**; use também o **menu rápido** e/ou os **extras**.  
3) Ajuste **Top-N** (máx. de níveis) para categorias com muitos níveis (ex.: Bairro).  
4) Clique **RODAR** para ver EDA, teste global e pós-hoc.
"""

FOOTER_MD = """
Compatível com bases Ames em inglês ou traduzidas (colunas com acentos/espaços).
Programa de Pós-Graduação em Computação Aplicada (PPCA) — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
/* Estilo "pill" nas etiquetas e centralização de logos */
label.svelte-1ipelgc input[type="checkbox"] + span {
  border-radius: 999px !important;
  padding: 6px 12px !important;
  border: 1px solid var(--border-color-primary);
}
.svelte-1ipelgc img, .gr-image img {
  margin-left: auto; margin-right: auto; display: block;
}
"""

# ============== UI CALLBACK ==============

def ui_run(arquivo, max_niveis, alpha, do_ks, chosen_tags, menu_rapido, extra1, extra2):
    df, msg = carregar_dados(arquivo)
    if df is None:
        return (msg, None, None,
                "", None, None, None, None, "",
                "", None, None, None, None, "",
                "", None, None, None, None, "",
                [], [], [])

    target_col = detectar_target(df)
    if target_col is None:
        return (_msg_err("Não encontrei a coluna alvo (ex.: 'SalePrice' ou 'Preço de Venda')."), None, None,
                "", None, None, None, None, "",
                "", None, None, None, None, "",
                "", None, None, None, None, "",
                [], [], [])

    resumo, hist_np, box_np = eda_basica(df, target_col)
    status = msg + "\n\n" + resumo

    # etiquetas disponíveis e sugestões para extras (dinâmicos)
    display_tags, extra_choices = build_available_tags(df, max_card=int(max_niveis))

    # --- LIMITE DE 5 ETIQUETAS ---
    selected = list(chosen_tags or [])
    note = ""
    if len(selected) > 5:
        note = _msg_warn(f"Você selecionou {len(selected)} etiquetas; apenas as 5 primeiras foram consideradas.")
        selected = selected[:5]

    # montar lista de features (etiquetas + menu rápido + extras)
    features_in = []
    for lab in selected:
        features_in.append(lab)
    if menu_rapido:
        features_in.append(menu_rapido)
    for lab in [extra1, extra2]:
        if lab:
            features_in.append(lab)

    # resolve cada uma para a coluna real do DF
    features_cols = []
    for lab in features_in:
        col = resolve_feature(lab, df)
        if col and col not in features_cols:
            features_cols.append(col)
    # ainda garante no máximo 5
    features_cols = features_cols[:5]

    outs = []
    for col in features_cols[:3]:  # mostramos 3 blocos
        label = next((d for d, aliases in FEATURE_ALIASES.items()
                      if col in [resolve_feature(a, df) for a in aliases]), col)
        outs.append(analisar_caracteristica(df, label, target_col, int(max_niveis), float(alpha), bool(do_ks)))
    while len(outs) < 3:
        outs.append(("", None, None, None, None, None, None, ""))

    (t1, b1, q1, tab1, ph1, csv1a, csv1b, r1), \
    (t2, b2, q2, tab2, ph2, csv2a, csv2b, r2), \
    (t3, b3, q3, tab3, ph3, csv3a, csv3b, r3) = outs[:3]

    if note:
        status = status + "\n\n" + note

    # devolve também as listas para atualizar os choices dinâmicos
    return (
        status, hist_np, box_np,
        t1, b1, q1, tab1, ph1, r1,
        t2, b2, q2, tab2, ph2, r2,
        t3, b3, q3, tab3, ph3, r3,
        display_tags,     # choices do CheckboxGroup (etiquetas PT)
        display_tags,     # choices do menu rápido (mesma lista)
        extra_choices     # choices dos extras (colunas categóricas reais)
    )

# ============== UI BUILD ==============

with gr.Blocks(title="ANOVA — Ames Housing (UnB/PPCA)", css=CUSTOM_CSS) as demo:
    # Logos (MARCADOR em cima, PPCA logo logo abaixo)
    with gr.Column():
        if _file_or_none(ASSETS["top_logo"]):
            gr.Image(value=ASSETS["top_logo"], show_download_button=False, interactive=False, label="", height=110)
        if _file_or_none(ASSETS["ppca_logo"]):
            gr.Image(value=ASSETS["ppca_logo"], show_download_button=False, interactive=False, label="", height=40)

    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV (opcional; se data/ames*.csv existir, carrega automático)")
            max_niveis = gr.Slider(2, 30, value=12, step=1, label="Máx. de níveis por característica (Top-N)")
            alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.001, label="Nível de significância (α)")
            do_ks = gr.Checkbox(value=False, label="Rodar KS nos resíduos (diagnóstico extra)")

            gr.Markdown("### Escolha por **etiquetas** (até 5) ou use o **menu rápido** / **extras**:")
            tags = gr.CheckboxGroup(choices=list(FEATURE_ALIASES.keys()), label="Etiquetas de características (PT)")

            # >>> Botão imediatamente após as etiquetas <<<
            btn = gr.Button("RODAR", variant="primary")

            # Depois do botão, o menu rápido e os extras
            menu_rapido = gr.Dropdown(
                choices=[], label="Características do imóvel (menu rápido)",
                multiselect=False, allow_custom_value=False
            )
            extra1 = gr.Dropdown(
                choices=[], label="Característica extra 1 (pode digitar outro nome)",
                multiselect=False, allow_custom_value=True
            )
            extra2 = gr.Dropdown(
                choices=[], label="Característica extra 2 (pode digitar outro nome)",
                multiselect=False, allow_custom_value=True
            )

        with gr.Column(scale=2):
            status_md = gr.Markdown()
            gr.Markdown("### EDA do alvo (Preço de venda / SalePrice)")
            img_hist = gr.Image(type="numpy", label="Histograma do alvo",
                                interactive=False, show_download_button=False)
            img_box  = gr.Image(type="numpy", label="Boxplot do alvo",
                                interactive=False, show_download_button=False)

            gr.Markdown("---")
            gr.Markdown("## Resultados por característica")

            # Resultado 1
            gr.Markdown("### Resultado 1")
            out_txt1 = gr.Markdown()
            out_box1 = gr.Image(type="numpy", label="Boxplot por níveis",
                                interactive=False, show_download_button=False)
            out_qq1  = gr.Image(type="numpy", label="QQ-plot dos resíduos",
                                interactive=False, show_download_button=False)
            out_tab1 = gr.Dataframe(label="Teste global (ANOVA / Welch / Kruskal)", wrap=True)
            out_ph1  = gr.Dataframe(label="Pós-hoc (Tukey / Games-Howell)", wrap=True)
            resumo1  = gr.Textbox(label="Resumo para relatório")

            # Resultado 2
            gr.Markdown("### Resultado 2")
            out_txt2 = gr.Markdown()
            out_box2 = gr.Image(type="numpy",
                                interactive=False, show_download_button=False)
            out_qq2  = gr.Image(type="numpy",
                                interactive=False, show_download_button=False)
            out_tab2 = gr.Dataframe(wrap=True)
            out_ph2  = gr.Dataframe(wrap=True)
            resumo2  = gr.Textbox(label="Resumo para relatório")

            # Resultado 3
            gr.Markdown("### Resultado 3")
            out_txt3 = gr.Markdown()
            out_box3 = gr.Image(type="numpy",
                                interactive=False, show_download_button=False)
            out_qq3  = gr.Image(type="numpy",
                                interactive=False, show_download_button=False)
            out_tab3 = gr.Dataframe(wrap=True)
            out_ph3  = gr.Dataframe(wrap=True)
            resumo3  = gr.Textbox(label="Resumo para relatório")

    # Clique do botão — devolve também as listas para atualizar choices dinamicamente
    evt = btn.click(
        fn=ui_run,
        inputs=[arquivo, max_niveis, alpha, do_ks, tags, menu_rapido, extra1, extra2],
        outputs=[
            status_md, img_hist, img_box,
            out_txt1, out_box1, out_qq1, out_tab1, out_ph1, resumo1,
            out_txt2, out_box2, out_qq2, out_tab2, out_ph2, resumo2,
            out_txt3, out_box3, out_qq3, out_tab3, out_ph3, resumo3,
            tags,          # novas choices para CheckboxGroup
            menu_rapido,   # novas choices para menu rápido
            extra1         # usaremos esta saída para abastecer ambos os extras
        ]
    )

    # Atualiza os choices do CheckboxGroup e dos Dropdowns com as listas retornadas
    def _update_choices_dynamic(*args):
        # últimas 3 entradas são: choices_tags, choices_menu, choices_extras
        choices_tags = args[-3]
        choices_menu = args[-2]
        choices_extras = args[-1]
        return (
            gr.CheckboxGroup.update(choices=choices_tags),
            gr.Dropdown.update(choices=choices_menu),
            gr.Dropdown.update(choices=choices_extras),
            gr.Dropdown.update(choices=choices_extras),
        )

    evt.then(
        fn=_update_choices_dynamic,
        inputs=[status_md, img_hist, img_box,
                out_txt1, out_box1, out_qq1, out_tab1, out_ph1, resumo1,
                out_txt2, out_box2, out_qq2, out_tab2, out_ph2, resumo2,
                out_txt3, out_box3, out_qq3, out_tab3, out_ph3, resumo3,
                tags, menu_rapido, extra1],
        outputs=[tags, menu_rapido, extra1, extra2]
    )

    gr.Markdown(FOOTER_MD)

# ============== LAUNCH ==============
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
