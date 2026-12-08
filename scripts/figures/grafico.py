from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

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

# Recall (%) nos conjuntos de avaliação
recall_interno = [
    93.8510,
    84.7397,
    94.0305,
    87.7469,
    94.1652,
    93.4919
]

recall_externo = [
    98.2375,
    95.5489,
    97.9524,
    94.3550,
    98.1273,
    97.7855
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
altura = 0.32

barras_interno = ax.barh(
    y - altura / 2,
    recall_interno,
    altura,
    color=CINZA,
    label="Teste interno",
    zorder=3
)

barras_externo = ax.barh(
    y + altura / 2,
    recall_externo,
    altura,
    color=AMARELO,
    label="Validação externa",
    zorder=3
)

# ==========================================
# 4. VALORES NAS BARRAS
# ==========================================

def adicionar_valores(barras):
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
            fontsize=10,
            fontweight="bold",
            color=TEXTO
        )

adicionar_valores(barras_interno)
adicionar_valores(barras_externo)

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

# ==========================================
# 6. EIXOS E LEGENDAS
# ==========================================

# Espaço adicional para os valores das barras
ax.set_xlim(0, 107)

ax.set_yticks(y)
ax.set_yticklabels(modelos, fontsize=11)

# Primeiro modelo no topo
ax.invert_yaxis()

ax.set_xlabel("Recall (%)", fontsize=12)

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

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=2,
    frameon=False,
    fontsize=12
)

# ==========================================
# 7. EXPORTAÇÃO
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
    output_dir / "grafico_teste_interno_externo.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=FUNDO
)

plt.show()
