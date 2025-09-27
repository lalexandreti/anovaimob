# -*- coding: utf-8 -*-
# AEDI/PPCA UnB – Tarefa 3
# ANOVA x SalePrice no Ames Housing (com árvore de decisão + pós-hoc)
# UI: logo MARCADOR (UnB) em cima, texto com seu nome e logo PPCA logo abaixo.
# Etiquetas (tags) para seleção rápida de características.

import os, io, math, traceback
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
import gradio as gr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from PIL import Image
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.oneway import anova_oneway   # Welch ANOVA

import scikit_posthocs as sp

# ---------- Config de autor e caminhos ----------
AUTHOR_NAME = "Luiz Alexandre Rodrigues Silva"

ASSETS = {
    "top_logo": "assets/MARCADOR.png",     # UnB marcador em cima
    "bottom_logo": "assets/logo_ppca.png",  # PPCA logo logo abaixo
}

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ames.csv"),
    os.path.join("data", "AmesHousing.csv"),
    "ames.csv",
    "AmesHousing.csv",
]

TAG_CHOICES = [
    # Localização
    "Neighborhood",
    # Garagem
    "GarageType", "GarageFinish", "GarageCond", "GarageQual",
    # Lareira
    "FireplaceQu",
    # Condição/qualidade geral (sem espaços)
    "OverallCond", "OverallQual",
    # Outros (sem espaços)
    "HouseStyle", "BldgType", "CentralAir", "Foundation", "Heating",
]

# ---------- Utils ----------
def _file_or_none(p: str) -> Optional[str]:
    return p if os.path.exists(p) else None

def _msg_ok(s: str) -> str:   return f"✔️ {s}"
def _msg_warn(s: str) -> str: return f"⚠️ {s}"
def _msg_err(s: str) -> str:  return f"❌ {s}"

def _fig_to_numpy(fig) -> np.ndarray:
    """Converte figura matplotlib em ndarray (compatível com gr.Image(type='numpy'))."""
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

# ---------- Dados ----------
def carregar_dados(arquivo: Optional[gr.File]):
    try:
        if arquivo is not None and hasattr(arquivo, "name"):
            df = pd.read_csv(arquivo.name)
            return df, _msg_ok(f"CSV carregado do upload: {os.path.basename(arquivo.name)}")
        for p in DEFAULT_DATA_CANDIDATES:
            if os.path.exists(p):
                df = pd.read_csv(p)
                return df, _msg_ok(f"CSV carregado de: {p}")
        return None, _msg_warn(
            "Nenhum CSV encontrado. Envie um arquivo (lado esquerdo) ou coloque "
            "data/ames.csv (ou AmesHousing.csv) no repositório."
        )
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

# ---------- Estatística ----------
def _qqplot(residuos: np.ndarray, titulo: str) -> np.ndarray:
    fig = plt.figure(figsize=(5,5))
    sm.ProbPlot(residuos).qqplot(line="45")
    plt.title(titulo)
    return _fig_to_numpy(fig)

def listar_categoricas(df: pd.DataFrame, max_card: int = 30) -> List[str]:
    out = []
    for c in df.columns:
        if df[c].dtype.name in ("object", "category", "bool"):
            k = df[c].nunique(dropna=True)
            if 2 <= k <= max_card:
                out.append(c)
    return sorted(out)

def eda_basica(df: pd.DataFrame, target: str = "SalePrice"):
    if target not in df.columns:
        return _msg_err(f"Coluna alvo '{target}' não encontrada."), None, None
    y = df[target].dropna()
    # resumo
    texto = []
    texto.append("**Resumo estatístico de SalePrice**")
    texto.append(str(y.describe()))
    # hist
    fig1 = plt.figure(figsize=(6,4))
    plt.hist(y, bins=40)
    plt.title("Histograma de SalePrice")
    plt.xlabel("SalePrice"); plt.ylabel("Frequência")
    hist_np = _fig_to_numpy(fig1)
    # box
    fig2 = plt.figure(figsize=(5,4))
    plt.boxplot(y, vert=True, showmeans=True)
    plt.title("Boxplot de SalePrice"); plt.ylabel("SalePrice")
    box_np = _fig_to_numpy(fig2)
    return "\n".join(texto), hist_np, box_np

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
    # chamada posicional (mais robusta entre versões)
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
    """
    Tenta usar scikit-posthocs; se a função não existir na versão instalada,
    faz fallback para pingouin.pairwise_gameshowell (formato long).
    """
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    # 1) tentativa com scikit-posthocs (formato matriz)
    try:
        return sp.posthoc_gameshowell(df_tmp, val_col="y", group_col="g", p_adjust=None)
    except AttributeError:
        # 2) fallback com pingouin (formato long, mais fácil de ler)
        import pingouin as pg
        res = pg.pairwise_gameshowell(dv="y", between="g", data=df_tmp)
        # renomear colunas para ficar claro na UI
        res = res.rename(columns={
            "A": "Grupo A",
            "B": "Grupo B",
            "mean(A)": "Média A",
            "mean(B)": "Média B",
            "diff": "Diferença",
            "se": "Erro-padrão",
            "T": "Estatística T",
            "df": "gl",
            "pval": "p-valor",
            "hedges": "Hedges g"
        })
        return res


def grafico_box(y, g, titulo) -> np.ndarray:
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    ordem = df_tmp.groupby("g")["y"].median().sort_values().index.tolist()
    data_plot = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in ordem]
    fig = plt.figure(figsize=(max(6, min(12, len(ordem) * 0.5)), 4.8))
    plt.boxplot(data_plot, showmeans=True)
    plt.xticks(range(1, len(ordem) + 1), ordem, rotation=45, ha="right")
    plt.title(titulo); plt.ylabel("SalePrice")
    return _fig_to_numpy(fig)

def montar_resumo(carac: str, explic_md: str) -> str:
    linhas = [l.strip() for l in explic_md.splitlines() if l.strip()]
    metodo = next((l for l in linhas if l.startswith("**Método escolhido**")), "")
    sh = next((l for l in linhas if l.startswith("Shapiro-Wilk")), "")
    le = next((l for l in linhas if l.startswith("Levene")), "")
    return (f"Para '{carac}', os pressupostos foram avaliados ({sh}; {le}). "
            f"Adotou-se {metodo.replace('**','')}. Resultados e comparações estão nas tabelas anexas.")

# ---------- Pipeline de 1 característica ----------
def analisar_caracteristica(df, carac, target, max_niveis, alpha=0.05, run_ks=False):
    try:
        if target not in df.columns or carac not in df.columns:
            return _msg_err("Colunas inválidas."), None, None, None, None, None, None, ""
        cont = df[carac].value_counts(dropna=False)
        niveis = cont.head(max_niveis).index.tolist()
        aviso = _msg_warn(f"{carac} tem {len(cont)} níveis; truncado para Top-{max_niveis}.") if len(cont) > max_niveis else ""
        df_ = df.loc[df[carac].isin(niveis), [target, carac]].dropna().copy()
        df_[carac] = df_[carac].astype("category")
        y, g = df_[target], df_[carac]

        tst = teste_pressupostos(y, g, run_ks)
        sh_stat, sh_p = tst["shapiro"]
        lev_stat, lev_p = tst["levene"]
        ks_stat, ks_p = tst["ks"]
        normal_ok, homoc_ok = (sh_p >= alpha), (lev_p >= alpha)

        explic = []
        if aviso: explic.append(aviso)
        explic += [
            f"Característica analisada: **{carac}**",
            f"Níveis considerados: {len(niveis)} (α={alpha:.3f})",
            f"Shapiro-Wilk (resíduos): estat={sh_stat:.3f}, p={sh_p:.4g} → {'Normalidade OK' if normal_ok else 'Violação'}",
            f"Levene: estat={lev_stat:.3f}, p={lev_p:.4g} → {'Homogeneidade OK' if homoc_ok else 'Heterocedasticidade'}",
        ]
        if run_ks and not math.isnan(ks_p):
            explic.append(f"KS(resíduos): estat={ks_stat:.3f}, p={ks_p:.4g} (diagnóstico complementar)")

        box_np = grafico_box(y, g, f"SalePrice por níveis de {carac}")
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
        resumo = montar_resumo(carac, "\n".join(explic))

        return "\n".join(explic), box_np, qq_np, tab_princ, tab_post, csv_princ, csv_post, resumo
    except Exception as e:
        return _msg_err(f"Erro ao analisar '{carac}': {e}\n{traceback.format_exc()}"), None, None, None, None, None, None, ""

# ---------- UI ----------
HEADER_MD = f"""
# 🧪 ANOVA — Ames Housing (UnB/PPCA)

Aplicação desenvolvida pelo Mestrando **{AUTHOR_NAME}**.

Investiga, via **ANOVA**, se características como **garagem**, **lareira**, **bairro** ou **condição da casa** influenciam o **preço médio de venda (SalePrice)**.  
A app verifica os **pressupostos da ANOVA** (normalidade, homocedasticidade, independência). Se violados, usa **alternativas robustas** (Welch, Kruskal–Wallis) e **pós-hoc** apropriado (Tukey / Games-Howell), com justificativa automática.

**Entregáveis**:
- Análise exploratória 📊  
- Testes de ANOVA (tradicional ou alternativos)  
- Interpretação dos resultados + export de tabelas (CSV)
"""

FOOTER_MD = """
**Dataset**: Ames Housing (CSV local ou upload).  
**Programa**: PPCA — Universidade de Brasília (UnB).
"""

CUSTOM_CSS = """
/* "Pills" nas etiquetas do CheckboxGroup */
label.svelte-1ipelgc input[type="checkbox"] + span {
  border-radius: 999px !important;
  padding: 6px 12px !important;
  border: 1px solid var(--border-color-primary);
}
/* centralizar imagens (logos) */
.svelte-1ipelgc img, .gr-image img { margin-left: auto; margin-right: auto; display: block; }
"""

def ui_run(arquivo, max_niveis, alpha, do_ks, tags, extra1, extra2):
    df, msg = carregar_dados(arquivo)
    if df is None:
        return (msg, None, None, "", None, None, None, None, "", None, None, None, None, "", None, None, None, None, "")

    resumo, hist_np, box_np = eda_basica(df, "SalePrice")
    status = msg + "\n\n" + resumo

    features = []
    for t in (tags or []):
        if t in df.columns and t not in features:
            features.append(t)
    for t in [extra1, extra2]:
        if t and t in df.columns and t not in features:
            features.append(t)
    features = features[:3]

    outs = []
    for feat in features + [None, None, None]:
        if feat:
            outs.append(analisar_caracteristica(df, feat, "SalePrice", int(max_niveis), float(alpha), bool(do_ks)))
        else:
            outs.append(("", None, None, None, None, None, None, ""))

    (t1, b1, q1, tab1, ph1, csv1a, csv1b, r1), \
    (t2, b2, q2, tab2, ph2, csv2a, csv2b, r2), \
    (t3, b3, q3, tab3, ph3, csv3a, csv3b, r3) = outs[:3]

    return (
        status, hist_np, box_np,
        t1, b1, q1, tab1, ph1, r1,
        t2, b2, q2, tab2, ph2, r2,
        t3, b3, q3, tab3, ph3, r3,
    )

# ===================== UI / BLOCO PRINCIPAL =====================
with gr.Blocks(title="ANOVA — Ames Housing (UnB/PPCA)", css=CUSTOM_CSS) as demo:
    # TOP: MARCADOR (UnB) em cima + PPCA logo imediatamente abaixo (mesma coluna)
    with gr.Column():
        top_logo = _file_or_none(ASSETS["top_logo"])
        if top_logo:
            gr.Image(value=top_logo, show_download_button=False, interactive=False, label="", height=110)
        ppca_logo = _file_or_none(ASSETS["bottom_logo"])
        if ppca_logo:
            gr.Image(value=ppca_logo, show_download_button=False, interactive=False, label="", height=40)

    # Texto de apresentação (com seu nome)
    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV do Ames (opcional se data/ames.csv / AmesHousing.csv existir)")
            max_niveis = gr.Slider(2, 30, value=12, step=1, label="Máx. de níveis por característica (Top-N)")
            alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.001, label="Nível de significância (α)")
            do_ks = gr.Checkbox(value=False, label="Rodar KS nos resíduos (diagnóstico extra)")

            gr.Markdown("### Selecione as **etiquetas** (até 3) ou complete com campos extras:")
            tags = gr.CheckboxGroup(choices=TAG_CHOICES, label="Etiquetas de características")
            extra1 = gr.Textbox(label="Característica extra 1 (opcional)")
            extra2 = gr.Textbox(label="Característica extra 2 (opcional)")
            btn = gr.Button("Rodar", variant="primary")

        with gr.Column(scale=2):
            status_md = gr.Markdown()
            gr.Markdown("### EDA do alvo (SalePrice)")
            img_hist = gr.Image(type="numpy", label="Histograma de SalePrice")
            img_box  = gr.Image(type="numpy", label="Boxplot de SalePrice")

            gr.Markdown("---")
            gr.Markdown("## Resultados por característica")

            # Bloco 1
            gr.Markdown("### Resultado 1")
            out_txt1 = gr.Markdown()
            out_box1 = gr.Image(type="numpy", label="Boxplot por níveis")
            out_qq1  = gr.Image(type="numpy", label="QQ-plot dos resíduos")
            out_tab1 = gr.Dataframe(label="Teste global (ANOVA/Welch/Kruskal)", wrap=True)
            out_ph1  = gr.Dataframe(label="Pós-hoc (Tukey/Games-Howell)", wrap=True)
            resumo1  = gr.Textbox(label="Resumo para relatório (copiar/colar)")

            # Bloco 2
            gr.Markdown("### Resultado 2")
            out_txt2 = gr.Markdown()
            out_box2 = gr.Image(type="numpy")
            out_qq2  = gr.Image(type="numpy")
            out_tab2 = gr.Dataframe(wrap=True)
            out_ph2  = gr.Dataframe(wrap=True)
            resumo2  = gr.Textbox(label="Resumo para relatório (copiar/colar)")

            # Bloco 3
            gr.Markdown("### Resultado 3")
            out_txt3 = gr.Markdown()
            out_box3 = gr.Image(type="numpy")
            out_qq3  = gr.Image(type="numpy")
            out_tab3 = gr.Dataframe(wrap=True)
            out_ph3  = gr.Dataframe(wrap=True)
            resumo3  = gr.Textbox(label="Resumo para relatório (copiar/colar)")

    # Conexão do botão
    btn.click(
        fn=ui_run,
        inputs=[arquivo, max_niveis, alpha, do_ks, tags, extra1, extra2],
        outputs=[
            status_md, img_hist, img_box,
            out_txt1, out_box1, out_qq1, out_tab1, out_ph1, resumo1,
            out_txt2, out_box2, out_qq2, out_tab2, out_ph2, resumo2,
            out_txt3, out_box3, out_qq3, out_tab3, out_ph3, resumo3,
        ]
    )

    # Rodapé textual (sem imagem do PPCA aqui, pois já está no topo)
    gr.Markdown(FOOTER_MD)

# ===================== LAUNCH =====================
if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
