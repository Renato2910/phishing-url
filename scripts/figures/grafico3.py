from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from matplotlib.patches import Patch

# ==========================================
# 1. DADOS DO EXPERIMENTO
# ==========================================

modelos = [
    "Reg. Logística — Lexical",
    "Reg. Logística — TF-IDF",
    "SVM linear — Lexical",
    "SVM linear — TF-IDF",
    "Random Forest — Lexical",
    "XGBoost — Lexical"
]

# Recall (%) em URLs recentes do PhishTank
recall = [
    92.9714,
    89.3151,
    93.2902,
    89.9427,
    94.3811,
    94.1121
]

# ==========================================
# 2. ESTILO VISUAL
# ==========================================

FUNDO = "#F2F1EB"
CINZA = "#898989"
AMARELO = "#FFD54F"
TEXTO = "#303030"
GRADE = "#D5D3CB"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.edgecolor": TEXTO,
    "axes.labelcolor": TEXTO,
    "xtick.color": TEXTO,
    "ytick.color": TEXTO,
    "text.color": TEXTO,
    "savefig.facecolor": FUNDO,
})

# ==========================================
# 3. CRIAÇÃO DO GRÁFICO
# ==========================================

fig, ax = plt.subplots(figsize=(13, 6.5))

fig.patch.set_facecolor(FUNDO)
ax.set_facecolor(FUNDO)

y = np.arange(len(modelos))

# Cinza: características lexicais
# Amarelo: TF-IDF
cores = [
    CINZA,
    AMARELO,
    CINZA,
    AMARELO,
    CINZA,
    CINZA
]

barras = ax.barh(
    y,
    recall,
    height=0.55,
    color=cores,
    zorder=3
)

# ==========================================
# 4. VALORES NAS BARRAS
# ==========================================

for barra in barras:
    valor = barra.get_width()

    ax.annotate(
        f"{valor:.2f}".replace(".", ","),
        xy=(
            valor,
            barra.get_y() + barra.get_height() / 2
        ),
        xytext=(5, 0),
        textcoords="offset points",
        ha="left",
        va="center",
        fontsize=11,
        fontweight="bold",
        color=TEXTO
    )

# ==========================================
# 5. META DE RECALL
# ==========================================

ax.axvline(
    x=95,
    color="#D6A800",
    linestyle="--",
    linewidth=1.6,
    dashes=(6, 4),
    zorder=4
)

ax.text(
    95,
    -0.65,
    "Meta: 95%",
    ha="center",
    va="bottom",
    fontsize=10,
    fontweight="bold",
    color="#BA9200"
)

# ==========================================
# 6. EIXOS
# ==========================================

ax.set_xlim(0, 105)

ax.set_yticks(y)
ax.set_yticklabels(modelos, fontsize=11)

ax.invert_yaxis()

ax.set_xlabel("Recall em dados recentes (%)", fontsize=12)

ax.xaxis.set_major_locator(MultipleLocator(10))

ax.grid(
    axis="x",
    color=GRADE,
    linewidth=0.8,
    zorder=0
)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color(TEXTO)
ax.spines["bottom"].set_color(TEXTO)

# ==========================================
# 7. LEGENDA
# ==========================================

legenda = [
    Patch(
        facecolor=CINZA,
        label="Características lexicais"
    ),
    Patch(
        facecolor=AMARELO,
        label="TF-IDF"
    )
]

ax.legend(
    handles=legenda,
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False,
    fontsize=12
)

# ==========================================
# 8. EXPORTAÇÃO
# ==========================================

plt.subplots_adjust(
    left=0.25,
    right=0.97,
    top=0.96,
    bottom=0.20
)

output_dir = Path(__file__).resolve().parents[2] / ".repro" / "figures-tcc"
output_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(
    output_dir / "grafico_dados_recentes.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=FUNDO
)

plt.show()
