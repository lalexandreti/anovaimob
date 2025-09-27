---
title: Anovaimob
emoji: 😻
colorFrom: pink
colorTo: indigo
sdk: gradio
sdk_version: 5.47.2
app_file: app.py
pinned: false
---

# Ames ANOVA App (AEDI - Tarefa 3)

Aplicação interativa para comparar preços de venda (SalePrice) entre níveis de características do Ames Housing Dataset via:
- ANOVA tradicional (se pressupostos ok),
- Welch ANOVA (heterocedasticidade),
- Kruskal–Wallis (violação severa de normalidade).

Inclui: testes de Shapiro (resíduos), Levene (homogeneidade), QQ-plot, Boxplots, Tukey HSD ou Games-Howell.

## Uso no Hugging Face Spaces
1) Faça push destes arquivos.
2) (Opcional) Coloque `data/ames.csv` já no repo. Se não, suba o CSV pela UI da app.
3) Clique em "Run".

## CSV esperado
- Coluna de preço alvo: `SalePrice`.
- Demais colunas categóricas como `Neighborhood`, `CentralAir`, `GarageType`, etc.

## Export
A app mostra tabelas e gráficos; para relatório (PDF/HTML) exporte do seu notebook principal conforme orientações da disciplina.

---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
