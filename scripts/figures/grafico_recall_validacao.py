from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

# ==========================================
# 1. DADOS DO EXPERIMENTO
# ==========================================

modelos = [
    "Reg. Logística",
    "SVM linear",
    "Random Forest",
    "XGBoost"
]

# Recall (%) no conjunto de validação
recall_padrao = [77.16, 73.46, 89.67, 90.18]
recall_ajustado = [95.12, 95.01, 95.06, 95.06]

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

x = np.arange(len(modelos))
largura = 0.32

barras_padrao = ax.bar(
    x - largura / 2,
    recall_padrao,
    largura,
    color=CINZA,
    label="Limiar padrão",
    zorder=3
)

barras_ajustado = ax.bar(
    x + largura / 2,
    recall_ajustado,
    largura,
    color=AMARELO,
    label="Limiar selecionado",
    zorder=3
)

# ==========================================
# 4. VALORES NAS BARRAS
# ==========================================

def adicionar_valores(barras):
    for barra in barras:
        valor = barra.get_height()

        ax.annotate(
            f"{valor:.2f}".replace(".", ","),
            xy=(
                barra.get_x() + barra.get_width() / 2,
                valor
            ),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color=TEXTO
        )

adicionar_valores(barras_padrao)
adicionar_valores(barras_ajustado)

# ==========================================
# 5. META DE RECALL
# ==========================================

ax.axhline(
    y=95,
    color="#D6A800",
    linestyle="--",
    linewidth=1.6,
    dashes=(6, 4),
    zorder=4
)

ax.text(
    1.01,
    95,
    "Meta: 95%",
    transform=ax.get_yaxis_transform(),
    va="center",
    ha="left",
    fontsize=11,
    fontweight="bold",
    color="#BA9200"
)

# ==========================================
# 6. EIXOS E LEGENDAS
# ==========================================

ax.set_ylim(0, 105)
ax.set_xticks(x)
ax.set_xticklabels(modelos, fontsize=12)

ax.set_ylabel("Recall (%)", fontsize=12)

ax.yaxis.set_major_locator(MultipleLocator(10))

ax.grid(
    axis="y",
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
    left=0.08,
    right=0.88,
    top=0.94,
    bottom=0.22
)

output_dir = Path(__file__).resolve().parents[2] / ".repro" / "figures-tcc"
output_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(
    output_dir / "grafico_recall_validacao.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=FUNDO
)

plt.show()
