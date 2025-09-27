# -*- coding: utf-8 -*-
# ============================================================
# AEDI - Tarefa 3 (PPCA/UnB)
# ANOVA no Ames Housing (com escolha automática do teste)
# - ANOVA clássica (pressupostos OK)
# - Welch ANOVA (heterocedasticidade)
# - Kruskal–Wallis (violação severa de normalidade)
# Pós-hoc:
# - Tukey HSD (paramétrico)
# - Games-Howell (robusto)
#
# Extras v2:
# - Controle de α (nível de significância)
# - KS (opcional) nos resíduos como diagnóstico
# - Export CSV das tabelas (teste global e post-hoc)
# - Texto-resumo pronto para relatório
# - Limite de níveis por característica (Top-N por frequência)
# ============================================================

import os
import io
import math
import traceback
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import gradio as gr
import matplotlib
matplotlib.use("Agg")  # backend para ambientes headless (HF Spaces)
import matplotlib.pyplot as plt

from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import scikit_posthocs as sp

# ---------- Utilidades básicas ----------

def _msg_ok(s: str) -> str:
    return f"✔️ {s}"

def _msg_warn(s: str) -> str:
    return f"⚠️ {s}"

def _msg_err(s: str) -> str:
    return f"❌ {s}"

def _to_buf_fig(fig) -> bytes:
    """Converte figura matplotlib em PNG (bytes) para exibir sem salvar em disco."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()

def _to_csv_bytes(df: pd.DataFrame) -> Optional[bytes]:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return None
    return df.to_csv(index=True).encode("utf-8")

# ---------- Carregamento de dados ----------

DEFAULT_DATA_PATH = os.path.join("data", "ames.csv")

def carregar_dados(arquivo: Optional[gr.File]) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Carrega CSV a partir do upload OU de data/ames.csv.
    """
    try:
        if arquivo is not None and hasattr(arquivo, "name"):
            df = pd.read_csv(arquivo.name)
            return df, _msg_ok(f"CSV carregado do upload: {os.path.basename(arquivo.name)}")
        if os.path.exists(DEFAULT_DATA_PATH):
            df = pd.read_csv(DEFAULT_DATA_PATH)
            return df, _msg_ok(f"CSV carregado de: {DEFAULT_DATA_PATH}")
        return None, _msg_warn("Nenhum CSV encontrado. Envie um arquivo ou inclua data/ames.csv no repositório.")
    except Exception as e:
        return None, _msg_err(f"Falha ao ler CSV: {e}")

# ---------- EDA ----------

def listar_categoricas(df: pd.DataFrame, max_card: int = 30) -> List[str]:
    """
    Lista colunas categóricas (object/category/bool) com 2..max_card níveis.
    """
    cats = []
    for c in df.columns:
        if df[c].dtype.name in ("object", "category", "bool"):
            card = df[c].nunique(dropna=True)
            if 2 <= card <= max_card:
                cats.append(c)
    return sorted(cats)

def eda_basica(df: pd.DataFrame, target: str = "SalePrice") -> Tuple[str, Optional[bytes], Optional[bytes]]:
    """
    Resumo do alvo + histograma + boxplot.
    """
    if target not in df.columns:
        return _msg_err(f"Coluna alvo '{target}' não encontrada."), None, None

    y = df[target].dropna()
    descr = y.describe()

    texto = []
    texto.append("**Resumo estatístico de SalePrice**")
    texto.append(str(descr))

    # Histograma
    fig1 = plt.figure(figsize=(6, 4))
    plt.hist(y, bins=40)
    plt.title("Histograma de SalePrice")
    plt.xlabel("SalePrice")
    plt.ylabel("Frequência")
    hist_png = _to_buf_fig(fig1)

    # Boxplot
    fig2 = plt.figure(figsize=(5, 4))
    plt.boxplot(y, vert=True, showmeans=True)
    plt.title("Boxplot de SalePrice")
    plt.ylabel("SalePrice")
    box_png = _to_buf_fig(fig2)

    return "\n".join(texto), hist_png, box_png

# ---------- Estatística: pressupostos e testes ----------

def _qqplot(residuos: np.ndarray, titulo: str) -> bytes:
    fig = plt.figure(figsize=(5, 5))
    sm.ProbPlot(residuos).qqplot(line="45")
    plt.title(titulo)
    return _to_buf_fig(fig)

def teste_pressupostos(y: pd.Series, grupos: pd.Series, run_ks: bool=False) -> Dict[str, object]:
    """
    Ajuste OLS y ~ C(g), depois:
      - Shapiro-Wilk nos resíduos
      - Levene para variâncias
      - (opcional) KS nos resíduos padronizados
    """
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    model = smf.ols("y ~ C(g)", data=df_tmp).fit()
    residuos = model.resid

    sh_stat, sh_p = stats.shapiro(residuos)

    grupos_vals = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in df_tmp["g"].unique()]
    lev_stat, lev_p = stats.levene(*grupos_vals, center="median")

    ks_stat, ks_p = (np.nan, np.nan)
    if run_ks:
        std = residuos.std(ddof=1)
        z = (residuos - residuos.mean()) / (std if std > 0 else 1.0)
        ks_stat, ks_p = stats.kstest(z, "norm")

    qq_png = _qqplot(residuos, "QQ-Plot dos Resíduos (OLS)")

    return {
        "modelo_ols": model,
        "residuos": residuos,
        "shapiro": (float(sh_stat), float(sh_p)),
        "levene": (float(lev_stat), float(lev_p)),
        "ks": (float(ks_stat) if not np.isnan(ks_stat) else np.nan,
               float(ks_p) if not np.isnan(ks_p) else np.nan),
        "qq_png": qq_png,
    }

def anova_classica(modelo_ols) -> pd.DataFrame:
    return anova_lm(modelo_ols, typ=2)

def anova_welch(y: pd.Series, grupos: pd.Series) -> Tuple[float, float, int]:
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    res = sm.stats.anova_oneway(endog=df_tmp["y"], groups=df_tmp["g"], use_var="unequal")
    return float(res.statistic), float(res.pvalue), int(res.df)

def kruskal_test(y: pd.Series, grupos: pd.Series) -> Tuple[float, float]:
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    grupos_vals = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in df_tmp["g"].unique()]
    H, p = stats.kruskal(*grupos_vals)
    return float(H), float(p)

def posthoc_tukey(y: pd.Series, grupos: pd.Series) -> pd.DataFrame:
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    tuk = pairwise_tukeyhsd(endog=df_tmp["y"], groups=df_tmp["g"], alpha=0.05)
    return pd.DataFrame(data=tuk.summary().data[1:], columns=tuk.summary().data[0])

def posthoc_games_howell(y: pd.Series, grupos: pd.Series) -> pd.DataFrame:
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    ph = sp.posthoc_gameshowell(df_tmp, val_col="y", group_col="g", p_adjust=None)
    return ph

def grafico_boxpor_grupo(y: pd.Series, grupos: pd.Series, titulo: str) -> bytes:
    df_tmp = pd.DataFrame({"y": y, "g": grupos}).dropna()
    ordem = df_tmp.groupby("g")["y"].median().sort_values().index.tolist()
    data_plot = [df_tmp.loc[df_tmp["g"] == lvl, "y"].values for lvl in ordem]

    fig = plt.figure(figsize=(max(6, min(12, len(ordem) * 0.5)), 4.8))
    plt.boxplot(data_plot, showmeans=True)
    plt.xticks(range(1, len(ordem) + 1), ordem, rotation=45, ha="right")
    plt.title(titulo)
    plt.ylabel("SalePrice")
    return _to_buf_fig(fig)

# ---------- Pipeline de uma característica ----------

def analisar_caracteristica(
    df: pd.DataFrame,
    caracteristica: str,
    target: str,
    max_niveis: int,
    alpha: float = 0.05,
    run_ks: bool = False
) -> Tuple[str, Optional[bytes], Optional[bytes], Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[bytes], Optional[bytes], str]:
    """
    Retorna:
      - explicação (MD), boxplot PNG, QQ PNG,
      - tabela principal (DF), pós-hoc (DF),
      - CSV principal (bytes), CSV pós-hoc (bytes),
      - resumo para relatório (string)
    """
    try:
        if target not in df.columns or caracteristica not in df.columns:
            return _msg_err("Colunas inválidas."), None, None, None, None, None, None, ""

        # Top-N níveis por frequência (para evitar explosão visual)
        contagem = df[caracteristica].value_counts(dropna=False)
        niveis_escolhidos = contagem.head(max_niveis).index.tolist()
        if len(contagem) > max_niveis:
            aviso = _msg_warn(f"{caracteristica} tem {len(contagem)} níveis; análise truncada para Top-{max_niveis} por frequência.")
        else:
            aviso = ""

        df_ = df.loc[df[caracteristica].isin(niveis_escolhidos), [target, caracteristica]].dropna()
        df_ = df_.copy()
        df_[caracteristica] = df_[caracteristica].astype("category")

        y = df_[target]
        g = df_[caracteristica]

        # Diagnóstico de pressupostos
        tst = teste_pressupostos(y, g, run_ks)
        sh_stat, sh_p = tst["shapiro"]
        lev_stat, lev_p = tst["levene"]
        ks_stat, ks_p = tst["ks"]
        qq_png = tst["qq_png"]

        normal_ok = (sh_p >= alpha)
        homoc_ok  = (lev_p >= alpha)

        explic = []
        if aviso:
            explic.append(aviso)
        explic.append(f"Característica analisada: **{caracteristica}**")
        explic.append(f"Níveis considerados: {len(niveis_escolhidos)} (α={alpha:.3f})")
        explic.append(f"Shapiro-Wilk (resíduos): estat={sh_stat:.3f}, p={sh_p:.4f} → {'Normalidade OK' if normal_ok else 'Normalidade violada'}")
        if run_ks and not (math.isnan(ks_p)):
            explic.append(f"KS(resíduos padronizados): estat={ks_stat:.3f}, p={ks_p:.4f} (diagnóstico complementar)")
        explic.append(f"Levene: estat={lev_stat:.3f}, p={lev_p:.4f} → {'Homogeneidade OK' if homoc_ok else 'Heterocedasticidade'}")

        # Boxplot por níveis
        box_png = grafico_boxpor_grupo(y, g, f"SalePrice por níveis de {caracteristica}")

        # Escolha do teste e pós-hoc
        tabela_principal = None
        tabela_posthoc   = None
        posthoc_txt      = "—"
        metodo           = ""

        if normal_ok and homoc_ok:
            aov = anova_classica(tst["modelo_ols"])
            tabela_principal = aov
            p_global = float(aov["PR(>F)"][0])
            metodo = "ANOVA clássica"
            if p_global < alpha:
                tabela_posthoc = posthoc_tukey(y, g)
                posthoc_txt = "Tukey HSD"
        elif normal_ok and not homoc_ok:
            Fw, pw, dfb = anova_welch(y, g)
            tabela_principal = pd.DataFrame({"F (Welch)":[Fw], "p-valor":[pw], "df_between":[dfb]})
            metodo = "Welch ANOVA"
            if pw < alpha:
                tabela_posthoc = posthoc_games_howell(y, g)
                posthoc_txt = "Games-Howell"
        else:
            H, pk = kruskal_test(y, g)
            tabela_principal = pd.DataFrame({"H (Kruskal-Wallis)":[H], "p-valor":[pk]})
            metodo = "Kruskal–Wallis"
            if pk < alpha:
                tabela_posthoc = posthoc_games_howell(y, g)
                posthoc_txt = "Games-Howell"

        explic.append(f"**Método escolhido**: {metodo} | Pós-hoc: {posthoc_txt}")

        # CSVs
        csv_princ = _to_csv_bytes(tabela_principal)
        csv_posth = _to_csv_bytes(tabela_posthoc)

        # Resumo para relatório
        resumo = montar_resumo_relatorio(caracteristica, "\n".join(explic))

        return "\n".join(explic), box_png, qq_png, tabela_principal, tabela_posthoc, csv_princ, csv_posth, resumo

    except Exception as e:
        return _msg_err(f"Erro ao analisar '{caracteristica}': {e}\n{traceback.format_exc()}"), None, None, None, None, None, None, ""

def montar_resumo_relatorio(caracteristica: str, explica_md: str) -> str:
    """
    Gera 1 parágrafo objetivo para colar no PDF/HTML.
    """
    linhas = [l.strip() for l in explica_md.splitlines() if l.strip()]
    metodo = next((l for l in linhas if l.startswith("**Método escolhido**")), "")
    sh = next((l for l in linhas if l.startswith("Shapiro-Wilk")), "")
    le = next((l for l in linhas if l.startswith("Levene:")), "")
    return (
        f"Para a característica '{caracteristica}', os pressupostos foram avaliados "
        f"({sh}; {le}). Com base nessa verificação, adotou-se {metodo.replace('**','')}. "
        f"Resultados detalhados e comparações múltiplas constam nas tabelas em anexo."
    )

# ---------- UI (Gradio) ----------

INTRO = """
# ANOVA no Ames Housing (AEDI - Tarefa 3)

Selecione até **três** características categóricas para comparar **SalePrice** entre seus níveis.
A aplicação verifica pressupostos (normalidade dos resíduos, homogeneidade das variâncias) e escolhe automaticamente:
- **ANOVA clássica**, ou
- **Welch ANOVA** (heterocedasticidade), ou
- **Kruskal–Wallis** (violação severa de normalidade).

Havendo diferença global significativa, aplica **Tukey HSD** (paramétrico) **ou** **Games-Howell** (robusto).
"""

def ui_inicializar(arquivo, max_niveis, feat1, feat2, feat3, alpha, do_ks):
    df, msg = carregar_dados(arquivo)
    if df is None:
        return (
            msg, INTRO, None, None,
            "", None, None, None, None, None, None, "",
            "", None, None, None, None, None, None, "",
            "", None, None, None, None, None, None, "",
        )

    # EDA
    resumo, hist_png, box_png = eda_basica(df, target="SalePrice")

    # Candidatas categóricas
    cats = listar_categoricas(df, max_card=max_niveis)
    sugestao = _msg_ok(f"Encontradas {len(cats)} colunas categóricas (cardinalidade ≤ {max_niveis}). Ex.: {', '.join(cats[:8])} ...") if cats else _msg_warn("Nenhuma coluna categórica adequada para o limite atual.")

    # Executar até 3 análises
    saidas = []
    for feat in [feat1, feat2, feat3]:
        if feat and feat in df.columns:
            res = analisar_caracteristica(df, feat, "SalePrice", max_niveis=int(max_niveis), alpha=float(alpha), run_ks=bool(do_ks))
            saidas.append(res)
        else:
            saidas.append(("", None, None, None, None, None, None, ""))

    # Desempacotar
    (txt1, box1, qq1, t1, ph1, csv1a, csv1b, r1), \
    (txt2, box2, qq2, t2, ph2, csv2a, csv2b, r2), \
    (txt3, box3, qq3, t3, ph3, csv3a, csv3b, r3) = saidas

    # Preparar downloads (DownloadButton aceita bytes diretamente)
    dl1a = gr.DownloadButton.update(value=csv1a, visible=csv1a is not None, label="Baixar teste global (CSV)", file_name=f"teste_global_{feat1}.csv" if feat1 else "teste_global.csv")
    dl1b = gr.DownloadButton.update(value=csv1b, visible=csv1b is not None, label="Baixar pós-hoc (CSV)", file_name=f"posthoc_{feat1}.csv" if feat1 else "posthoc.csv")
    dl2a = gr.DownloadButton.update(value=csv2a, visible=csv2a is not None, label="Baixar teste global (CSV)", file_name=f"teste_global_{feat2}.csv" if feat2 else "teste_global.csv")
    dl2b = gr.DownloadButton.update(value=csv2b, visible=csv2b is not None, label="Baixar pós-hoc (CSV)", file_name=f"posthoc_{feat2}.csv" if feat2 else "posthoc.csv")
    dl3a = gr.DownloadButton.update(value=csv3a, visible=csv3a is not None, label="Baixar teste global (CSV)", file_name=f"teste_global_{feat3}.csv" if feat3 else "teste_global.csv")
    dl3b = gr.DownloadButton.update(value=csv3b, visible=csv3b is not None, label="Baixar pós-hoc (CSV)", file_name=f"posthoc_{feat3}.csv" if feat3 else "posthoc.csv")

    status_md = msg + "\n\n" + resumo + "\n\n" + sugestao

    return (
        status_md, INTRO, hist_png, box_png,
        txt1, box1, qq1, t1, ph1, dl1a, dl1b, r1,
        txt2, box2, qq2, t2, ph2, dl2a, dl2b, r2,
        txt3, box3, qq3, t3, ph3, dl3a, dl3b, r3,
    )

with gr.Blocks(title="Ames ANOVA - AEDI Tarefa 3") as demo:
    gr.Markdown("# Ames ANOVA - AEDI (Tarefa 3)")
    with gr.Row():
        with gr.Column(scale=1):
            arquivo = gr.File(label="Envie o CSV do Ames (opcional se data/ames.csv existir)")
            max_niveis = gr.Slider(2, 30, value=12, step=1, label="Limite máximo de níveis por característica")
            alpha = gr.Slider(0.001, 0.10, value=0.05, step=0.001, label="Nível de significância (α)")
            do_ks = gr.Checkbox(label="Rodar KS nos resíduos (diagnóstico extra)", value=False)
            feat1 = gr.Textbox(label="Característica 1 (ex.: Neighborhood, CentralAir, GarageType)")
            feat2 = gr.Textbox(label="Característica 2 (opcional)")
            feat3 = gr.Textbox(label="Característica 3 (opcional)")
            btn = gr.Button("Analisar")

        with gr.Column(scale=2):
            saida_status = gr.Markdown()
            gr.Markdown("## Instruções")
            saida_intro = gr.Markdown()

            gr.Markdown("### EDA do alvo (SalePrice)")
            img_hist = gr.Image(type="numpy", label="Histograma de SalePrice")
            img_box = gr.Image(type="numpy", label="Boxplot de SalePrice")

            gr.Markdown("---")
            gr.Markdown("## Resultados por característica")

            # ----- Bloco 1 -----
            gr.Markdown("### Característica 1")
            out_txt1 = gr.Markdown()
            out_box1 = gr.Image(type="numpy", label="Boxplot por níveis")
            out_qq1 = gr.Image(type="numpy", label="QQ-plot dos resíduos")
            out_tab1 = gr.Dataframe(label="Teste global (ANOVA / Welch / Kruskal)", wrap=True)
            out_ph1 = gr.Dataframe(label="Post-hoc (Tukey / Games-Howell)", wrap=True)
            dl1a = gr.DownloadButton(label="Baixar teste global (CSV)", visible=False)
            dl1b = gr.DownloadButton(label="Baixar pós-hoc (CSV)", visible=False)
            resumo1 = gr.Textbox(label="Resumo para o relatório (copiar/colar)")

            # ----- Bloco 2 -----
            gr.Markdown("### Característica 2")
            out_txt2 = gr.Markdown()
            out_box2 = gr.Image(type="numpy")
            out_qq2 = gr.Image(type="numpy")
            out_tab2 = gr.Dataframe(wrap=True)
            out_ph2 = gr.Dataframe(wrap=True)
            dl2a = gr.DownloadButton(label="Baixar teste global (CSV)", visible=False)
            dl2b = gr.DownloadButton(label="Baixar pós-hoc (CSV)", visible=False)
            resumo2 = gr.Textbox(label="Resumo para o relatório (copiar/colar)")

            # ----- Bloco 3 -----
            gr.Markdown("### Característica 3")
            out_txt3 = gr.Markdown()
            out_box3 = gr.Image(type="numpy")
            out_qq3 = gr.Image(type="numpy")
            out_tab3 = gr.Dataframe(wrap=True)
            out_ph3 = gr.Dataframe(wrap=True)
            dl3a = gr.DownloadButton(label="Baixar teste global (CSV)", visible=False)
            dl3b = gr.DownloadButton(label="Baixar pós-hoc (CSV)", visible=False)
            resumo3 = gr.Textbox(label="Resumo para o relatório (copiar/colar)")

    btn.click(
        fn=ui_inicializar,
        inputs=[arquivo, max_niveis, feat1, feat2, feat3, alpha, do_ks],
        outputs=[
            # Status + intro + EDA
            saida_status, saida_intro, img_hist, img_box,
            # Bloco 1
            out_txt1, out_box1, out_qq1, out_tab1, out_ph1, dl1a, dl1b, resumo1,
            # Bloco 2
            out_txt2, out_box2, out_qq2, out_tab2, out_ph2, dl2a, dl2b, resumo2,
            # Bloco 3
            out_txt3, out_box3, out_qq3, out_tab3, out_ph3, dl3a, dl3b, resumo3,
        ]
    )

if __name__ == "__main__":
    # Para rodar localmente: python app.py
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
