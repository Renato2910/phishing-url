from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# Salve este arquivo em scripts/gerar_graficos_tcc.py.
# Execute na raiz do projeto: python scripts/gerar_graficos_tcc.py
# As figuras serão salvas em reports/figures/.
# Dados transcritos dos relatórios finais de threshold e robustez.

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / ".repro" / "figures-tcc"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Figura 1: ganho de recall versus aumento de falsos positivos na validação.
models = [
    "Reg. Logística + lexical",
    "Reg. Logística + TF-IDF",
    "SVM linear + lexical",
    "SVM linear + TF-IDF",
    "Random Forest + lexical",
    "XGBoost + lexical",
]
recall_before = np.array([0.771605, 0.927048, 0.734568, 0.948373, 0.896745, 0.901796])
recall_after = np.array([0.951178, 0.950056, 0.950056, 0.950056, 0.950617, 0.950617])
fp_increase = np.array([553, 23, 647, 5, 151, 153])
recall_gain_pp = (recall_after - recall_before) * 100

fig, ax = plt.subplots(figsize=(10.5, 6.5))
ax.scatter(fp_increase, recall_gain_pp)
offsets = [(-100, 10), (18, 8), (-125, -18), (18, 10), (-20, 14), (18, -18)]
for x, y, label, offset in zip(fp_increase, recall_gain_pp, models, offsets):
    ax.annotate(label, (x, y), xytext=offset, textcoords="offset points",
                fontsize=8, arrowprops={"arrowstyle": "-", "linewidth": 0.6})
ax.set_xlabel("Aumento de falsos positivos na validação (quantidade)")
ax.set_ylabel("Aumento do recall após seleção do limiar (pontos percentuais)")
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)
ax.grid(True, linestyle=":", linewidth=0.7)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "figura1_tradeoff_limiar.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Figura 2: recall por tipo de perturbação controlada.
perturbations = ["Esquema", "Hostname", "Porta padrão", "Fragmento vazio", "Composta"]
robustness = {
    "Reg. Logística + lexical": [0.952873, 0.955405, 0.999088, 0.951910, 0.999102],
    "Reg. Logística + TF-IDF": [0.701526, 0.965315, 0.856752, 0.848539, 0.966338],
    "SVM linear + lexical": [0.950180, 0.950901, 0.995438, 0.959101, 0.998205],
    "SVM linear + TF-IDF": [0.720377, 0.963514, 0.893704, 0.880449, 0.966786],
    "Random Forest + lexical": [0.957361, 0.959459, 0.954836, 0.944719, 0.963196],
    "XGBoost + lexical": [0.951077, 0.955405, 0.949818, 0.940674, 0.963196],
}
fig, ax = plt.subplots(figsize=(11, 6.5))
x = np.arange(len(perturbations))
for model, values in robustness.items():
    ax.plot(x, values, marker="o", linewidth=1.7, markersize=4, label=model)
ax.axhline(0.95, linestyle="--", linewidth=1.0, label="Referência: recall = 0,95")
ax.set_xticks(x)
ax.set_xticklabels(perturbations)
ax.set_ylabel("Recall (eixo vertical de 0,65 a 1,00)")
ax.set_xlabel("Tipo de perturbação controlada")
ax.set_ylim(0.65, 1.02)
ax.set_yticks([0.65, 0.70, 0.80, 0.90, 0.95, 1.00])
ax.grid(True, axis="y", linestyle=":", linewidth=0.7)
ax.set_axisbelow(True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "figura2_recall_perturbacoes.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Gráficos gerados em:", OUTPUT_DIR)