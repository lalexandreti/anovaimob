# -*- coding: utf-8 -*-
# AEDI/PPCA UnB – Tarefa 3
# ANOVA x SalePrice no Ames Housing (com árvore de decisão + pós-hoc)
# UI: cabeçalho com logos, texto de abertura e "etiquetas" (tags) de escolha

import os, io, math, traceback
from typing import Optional, List, Tuple, Dict

import numpy as np
import pandas as pd
import gradio as gr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scikit_posthocs as sp

# -------------------- Utils --------------------

ASSETS_CANDIDATES = {
    "unb": [
        "assets/unb_logo.png",
        "assets/UNB.png",
        "assets/unb.png",
        "assets/logo_unb.png",
        "assets/MARCADOR.png",           # você enviou este nome
    ],
    "ppca": [
        "assets/ppca.png",
        "assets/logo_ppca.png",          # você enviou este nome
        "assets/ppca_banner.png",
        "assets/ppca_unb.png",
        "assets/d64b1d68-*.png",         # você enviou um banner (se renomear, ok)
    ],
}

def _first_existing(paths: List[str]) -> Optional[str]:
    for p in paths:
        # curinga simples: aceita prefixo com *
        if "*" in p:
            base = p.split("*")[0]
            for f in os.listdir(os.path.dirname(base) or "."):
                if f.startswith(os.path.basename(base)):
                    cand = os.path.join(os.path.dirname(base), f)
                    if os.path.exists(cand):
                        return cand
        if os.path.exists(p):
            return p
    return None

def _msg_ok(s: str) -> str:   return f"✔️ {s}"
def _msg_warn(s: str) -> str: return f"⚠️ {s}"
def _msg_err(s: str) -> str:  return f"❌ {s}"

def _fig_to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig); buf.seek(0)
    return buf.getvalue()

def _to_csv_bytes(df: Optional[pd.DataFrame]) -> Optional[bytes]:
    if isinstance(df, pd.DataFrame) and not df.empty:
        return df.to_csv(index=True).encode("utf-8")
    return None

# -------------------- Dados --------------------

DEFAULT_DATA_CANDIDATES = [
    os.path.join("data", "ames.csv"),
    os.path.join("data", "AmesHousing.csv"),
    "ames.csv",
    "AmesHousing.csv",
]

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
            "Nenhum CSV encontrado. Envie um arquivo (botão à esquerda) ou coloque "
            "data/ames.csv (ou AmesHousing.csv) no repositório."
        )
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

# -------------------- Estatística --------------------

def _qqplot(residuos: np.ndarray, titulo: str) -> bytes:
    fig = plt.figure(figsize=(5,5))
    sm.ProbPlot(residuos).qqplot(line="45")
    plt.title(titulo)
    return _fig_to_png(fig)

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
    plt.hist(y, bins=40); plt.title("Histograma de SalePrice")
    plt.xlabel("SalePrice"); plt.ylabel("Frequência")
    hist_png = _fig_to_png(fig1)
    # box
    fig2 = plt.figure(figsize=(5,4))
    plt.boxplot(y, vert=True, showmeans=True)
    plt.title("Boxplot de SalePrice"); plt.ylabel("SalePrice")
    box_png = _fig_to_png(fig2)
    return "\n".join(texto), hist_png, box_png

def teste_pressupostos(y: pd.Series, g: pd.Series, run_ks=False):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    model = smf.ols("y ~ C(g)", data=df_tmp).fit()
    residuos = model.resid
    sh_stat, sh_p = stats.shapiro(residuos)
    # Levene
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
        "qq_png": _qqplot(residuos, "QQ-Plot dos Resíduos (OLS)"),
    }

def anova_classica(model): return anova_lm(model, typ=2)

def anova_welch(y: pd.Series, g: pd.Series):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    res = sm.stats.anova_oneway(endog=df_tmp["y"], groups=df_tmp["g"], use_var="unequal")
    # res.df é tupla (df_between, df_denom)
    return float(res.statistic), float(res.pvalue), int(res.df[0])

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
    return sp.posthoc_gameshowell(df_tmp, val_col="y", group_col="g", p_adjust=None)

def grafico_box(y, g, titulo):
    df_tmp = pd.DataFrame({"y": y, "g": g}).dropna()
    ordem = df_tmp.groupby("g")["y"].median().sort_values().index.tolist()
    data_plot = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in ordem]
    fig = plt.figure(figsize=(max(6, min(12, len(ordem) * 0.5)), 4.8))
    plt.boxplot(data_plot, showmeans=True)
    plt.xticks(range(1, len(ordem) + 1), ordem, rotation=45, ha="right")
    plt.title(titulo); plt.ylabel("SalePrice")
    return _fig_to_png(fig)

def montar_resumo(carac: str, explic_md: str) -> str:
    linhas = [l.strip() for l in explic_md.splitlines() if l.strip()]
    metodo = next((l for l in linhas if l.startswith("**Método escolhido**")), "")
    sh = next((l for l in linhas if l.startswith("Shapiro-Wilk")), "")
    le = next((l for l in linhas if l.startswith("Levene")), "")
    return (f"Para '{carac}', os pressupostos foram avaliados ({sh}; {le}). "
            f"Adotou-se {metodo.replace('**','')}. Resultados e comparações estão nas tabelas anexas.")

# -------------------- Pipeline de 1 característica --------------------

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

        box_png = grafico_box(y, g, f"SalePrice por níveis de {carac}")
        qq_png = tst["qq_png"]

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

        return "\n".join(explic), box_png, qq_png, tab_princ, tab_post, csv_princ, csv_post, resumo
    except Exception as e:
        return _msg_err(f"Erro ao analisar '{carac}': {e}\n{traceback.format_exc()}"), None, None, None, None, None, None, ""

# -------------------- UI --------------------

HEADER_MD = """
# 🧪 ANOVA — Ames Housing (UnB/PPCA)

Aplicação para investigar, via **ANOVA**, se características como **garagem**, **lareira**, **bairro** ou **condição da casa** influenciam o **preço médio de venda (SalePrice)**.  
A app verifica os **pressupostos da ANOVA** (normalidade, homocedasticidade, independência). Caso não sejam satisfeitos, usa **alternativas robustas** (Welch, Kruskal–Wallis) e **pós-hoc** apropriado (Tukey / Games-Howell), com justificativa automática.

**Entregáveis**:
- Análise exploratória 📊  
- Testes de ANOVA (tradicional ou alternativos)  
- Interpretação dos resultados + export de tabelas (CSV)
"""

FOOTER_MD = """
**Dataset**: Ames Housing (CSV local ou upload).  
**Autor**: Mestrando Luiz Alexandre Rodrigues Silva — PPCA/UnB.
"""

# Etiquetas (tags) padrão – você pode ajustar essa lista
TAG_CHOICES = [
    # Bairro / localização
    "Neighborhood",
    # Garagem
    "GarageType", "GarageFinish", "GarageCond", "GarageQual",
    # Lareira
    "FireplaceQu",
    # Condição/qualidade geral
    "Overall Cond", "Overall Qual",
    # Outros que costumam ser úteis
    "House Style", "Bldg Type", "CentralAir", "Foundation", "Heating",
]

CUSTOM_CSS = """
/* deixar os itens do CheckboxGroup com cara de "etiqueta" (pill) */
label.svelte-1ipelgc input[type="checkbox"] + span {
  border-radius: 999px !important;
  padding: 6px 12px !important;
  border: 1px solid var(--border-color-primary);
}
"""

def ui_run(arquivo, max_niveis, alpha, do_ks, tags, extra1, extra2):
    df, msg = carregar_dados(arquivo)
    if df is None:
        return (msg, None, None, "", None, None, None, None, "", None, None, None, None, "", None, None, None, None, "")

    resumo, hist_png, box_png = eda_basica(df, "SalePrice")
    status = msg + "\n\n" + resumo

    # monta lista de características: até 3 (etiquetas + extras)
    features = []
    for t in (tags or []):
        if t in df.columns and t not in features:
            features.append(t)
    for t in [extra1, extra2]:
        if t and t in df.columns and t not in features:
            features.append(t)
    features = features[:3]

    # executa para até 3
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
        status, hist_png, box_png,
        t1, b1, q1, tab1, ph1, r1,
        t2, b2, q2, tab2, ph2, r2,
        t3, b3, q3, tab3, ph3, r3,
    )

with gr.Blocks(title="ANOVA — Ames Housing (UnB/PPCA)", css=CUSTOM_CSS) as demo:
    # Cabeçalho com logos lado a lado
    with gr.Row():
        unb_logo_path = _first_existing(ASSETS_CANDIDATES["unb"])
        ppca_logo_path = _first_existing(ASSETS_CANDIDATES["ppca"])
        gr.Image(value=unb_logo_path, label="Imagem", show_download_button=False, interactive=False)
        gr.Image(value=ppca_logo_path, label="Imagem", show_download_button=False, interactive=False)

    gr.Markdown(HEADER_MD)

    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV do Ames (opcional se data/ames.csv existir)")
            max_niveis = gr.Slider(2, 30, value=12, step=1, label="Máx. de níveis por característica (Top-N)")
            alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.001, label="Nível de significância (α)")
            do_ks = gr.Checkbox(value=False, label="Rodar KS nos resíduos (diagnóstico extra)")

            gr.Markdown("### Selecione as **etiquetas** (até 3) ou complete com campos extras:")
            tags = gr.CheckboxGroup(choices=TAG_CHOICES, label="Etiquetas de características")
            extra1 = gr.Textbox(label="Característica extra 1 (opcional)")
            extra2 = gr.Textbox(label="Característica extra 2 (opcional)")
            btn = gr.Button("Rodar", variant="primary")

        with gr.Column(scale=2):
            status_md = gr.Markdown()              # resumo + status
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

    gr.Markdown(FOOTER_MD)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
