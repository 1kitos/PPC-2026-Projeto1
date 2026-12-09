import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu


def carregar_json_parcial(caminho):
    with open(caminho, "r", encoding="utf-8") as f:
        conteudo = f.read().strip()
    try:
        return json.loads(conteudo)
    except json.JSONDecodeError:
        pos = len(conteudo)
        while pos > 0:
            pos = conteudo.rfind("}", 0, pos)
            if pos == -1:
                break
            tentativa = conteudo[: pos + 1] + "\n]"
            try:
                return json.loads(tentativa)
            except json.JSONDecodeError:
                continue
        return []


def vargha_delaney_a12(samples_a, samples_b):
    """
    Computes Vargha-Delaney A12 for execution times (lower is faster).
    Returns P(T_A < T_B) + 0.5 * P(T_A == T_B).
    A12 > 0.50 means A is faster than B; A12 < 0.50 means A is slower than B;
    A12 ~ 0.50 means no consistent directional advantage.
    """
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return np.nan

    # Vectorized comparison: (m, 1) vs (1, n)
    diff = a[:, None] - b[None, :]
    less = np.sum(diff < 0)
    equal = np.sum(diff == 0)
    return float((less + 0.5 * equal) / (m * n))


def fmt_p_csv(p):
    if pd.isna(p):
        return np.nan
    if p < 1e-6:
        return f"{p:.2e}"
    return f"{p:.6f}"


def fmt_p_latex(p):
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$"


def fmt_a12(a):
    if pd.isna(a):
        return "--"
    return f"{a:.2f}"


# Paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR.parent / "results"

dados1 = carregar_json_parcial(RESULTS_DIR / "raw/results-final.json")
dados2 = carregar_json_parcial(RESULTS_DIR / "raw/results-parte2.json")
todos_dados = dados1 + dados2

# Extract raw samples per iteration
registos = []
for item in todos_dados:
    params = item.get("params", {})
    metric = item.get("primaryMetric", {})
    raw_nested = metric.get("rawData", [])
    amostras = [val for fork in raw_nested for val in fork]

    registos.append({
        "numberOfItems": int(params.get("numberOfItems", 0)),
        "payloadClass": params.get("payloadClass"),
        "strategyType": params.get("strategyType"),
        "workloadType": params.get("workloadType"),
        "score_ms": metric.get("score", np.nan),
        "error_ms": metric.get("scoreError", np.nan),
        "samples": amostras,
        "n_samples": len(amostras),
    })

df = pd.DataFrame(registos)
df = df.drop_duplicates(subset=["numberOfItems", "payloadClass", "strategyType", "workloadType"])
df = df[~((df["workloadType"] == "DISK_HASHING") & (df["payloadClass"] != "SMALL"))]
df = df.sort_values(by=["workloadType", "payloadClass", "numberOfItems", "strategyType"])

# 1. Pairwise Statistical Comparisons
rows = []
grouped = df.groupby(["workloadType", "payloadClass", "numberOfItems"])

for (wl, payload, n_items), group in grouped:
    by_strat = {
        row["strategyType"]: row
        for _, row in group.iterrows()
    }

    missing = [s for s in ("SEQUENTIAL", "PARALLEL", "VIRTUAL") if s not in by_strat]
    if missing:
        print(f"[AVISO] Falta(m) {missing} em {wl} | {payload} | N={n_items}")

    seq = by_strat.get("SEQUENTIAL")
    par = by_strat.get("PARALLEL")
    virt = by_strat.get("VIRTUAL")

    # PARALLEL vs SEQUENTIAL (A12 > 0.5 => PARALLEL faster than SEQUENTIAL)
    if par is not None and seq is not None:
        t_par, t_seq = par["score_ms"], seq["score_ms"]
        s_par, s_seq = par["samples"], seq["samples"]
        speedup_p = (t_seq / t_par) if t_par > 0 else np.nan
        if len(s_par) > 0 and len(s_seq) > 0:
            _, p_val = mannwhitneyu(s_par, s_seq, alternative="two-sided")
            a12 = vargha_delaney_a12(s_par, s_seq)
        else:
            p_val, a12 = np.nan, np.nan

        rows.append({
            "Workload": wl,
            "Payload": payload,
            "N": n_items,
            "Comparison": "PARALLEL_vs_SEQUENTIAL",
            "Time_A_ms": round(t_par, 4),
            "Time_B_ms": round(t_seq, 4),
            "Speedup_or_Ratio": round(speedup_p, 2) if not np.isnan(speedup_p) else np.nan,
            "p_value": fmt_p_csv(p_val),
            "p_value_num": p_val,
            "A12": round(a12, 3) if not np.isnan(a12) else np.nan,
            "Faster_Strategy": "PARALLEL" if (not np.isnan(a12) and a12 > 0.5) else (
                "SEQUENTIAL" if (not np.isnan(a12) and a12 < 0.5) else "TIE/NA"
            ),
        })

    # VIRTUAL vs SEQUENTIAL (A12 > 0.5 => VIRTUAL faster than SEQUENTIAL)
    if virt is not None and seq is not None:
        t_virt, t_seq = virt["score_ms"], seq["score_ms"]
        s_virt, s_seq = virt["samples"], seq["samples"]
        speedup_v = (t_seq / t_virt) if t_virt > 0 else np.nan
        if len(s_virt) > 0 and len(s_seq) > 0:
            _, p_val = mannwhitneyu(s_virt, s_seq, alternative="two-sided")
            a12 = vargha_delaney_a12(s_virt, s_seq)
        else:
            p_val, a12 = np.nan, np.nan

        rows.append({
            "Workload": wl,
            "Payload": payload,
            "N": n_items,
            "Comparison": "VIRTUAL_vs_SEQUENTIAL",
            "Time_A_ms": round(t_virt, 4),
            "Time_B_ms": round(t_seq, 4),
            "Speedup_or_Ratio": round(speedup_v, 2) if not np.isnan(speedup_v) else np.nan,
            "p_value": fmt_p_csv(p_val),
            "p_value_num": p_val,
            "A12": round(a12, 3) if not np.isnan(a12) else np.nan,
            "Faster_Strategy": "VIRTUAL" if (not np.isnan(a12) and a12 > 0.5) else (
                "SEQUENTIAL" if (not np.isnan(a12) and a12 < 0.5) else "TIE/NA"
            ),
        })

    # VIRTUAL vs PARALLEL (A12 > 0.5 and Ratio > 1.0 => VIRTUAL faster than PARALLEL)
    if virt is not None and par is not None:
        t_virt, t_par = virt["score_ms"], par["score_ms"]
        s_virt, s_par = virt["samples"], par["samples"]
        ratio_v_over_p = (t_par / t_virt) if t_virt > 0 else np.nan
        if len(s_virt) > 0 and len(s_par) > 0:
            _, p_val = mannwhitneyu(s_virt, s_par, alternative="two-sided")
            a12 = vargha_delaney_a12(s_virt, s_par)
        else:
            p_val, a12 = np.nan, np.nan

        rows.append({
            "Workload": wl,
            "Payload": payload,
            "N": n_items,
            "Comparison": "VIRTUAL_vs_PARALLEL",
            "Time_A_ms": round(t_virt, 4),
            "Time_B_ms": round(t_par, 4),
            "Speedup_or_Ratio": round(ratio_v_over_p, 2) if not np.isnan(ratio_v_over_p) else np.nan,
            "p_value": fmt_p_csv(p_val),
            "p_value_num": p_val,
            "A12": round(a12, 3) if not np.isnan(a12) else np.nan,
            "Faster_Strategy": "VIRTUAL" if (not np.isnan(a12) and a12 > 0.5) else (
                "PARALLEL" if (not np.isnan(a12) and a12 < 0.5) else "TIE/NA"
            ),
        })

df_stats = pd.DataFrame(rows)
df_stats.drop(columns=["p_value_num"]).to_csv(
    RESULTS_DIR / "estatisticas_mann_whitney.csv", index=False
)
print("Saved clean pairwise tests to results/estatisticas_mann_whitney.csv")

# 2. Generate LaTeX Table 1
latex_lines = [
    r"\begin{table*}[t]",
    r"\centering",
    r"\caption{Speedup over \texttt{SEQUENTIAL} and pairwise Mann--Whitney $U$ ($p$-value) / Vargha--Delaney $\hat{A}_{12}$ effect sizes across $N \in \{10, 500, 5000\}$. All $\hat{A}_{12}$ values use execution time (lower is faster): $\hat{A}_{12} > 0.50$ means the first strategy in each pair is faster than the second.}",
    r"\label{tab:results_summary}",
    r"\small",
    r"\begin{tabular}{llrrrrrrr}",
    r"\toprule",
    r"\textbf{Workload (Payload)} & \textbf{$N$} & \textbf{Seq (ms)} & \textbf{Spd\textsubscript{P}} & \textbf{$p$ / $\hat{A}_{12}$ (Par vs.\ Seq)} & \textbf{Spd\textsubscript{V}} & \textbf{$p$ / $\hat{A}_{12}$ (Virt vs.\ Seq)} & \textbf{$p$ / $\hat{A}_{12}$ (Virt vs.\ Par)} \\",
    r"\midrule",
]

selecao = [
    ("HASHING", "SMALL"),
    ("HASHING", "LARGE"),
    ("JSON", "SMALL"),
    ("JSON", "LARGE"),
    ("TEXT", "SMALL"),
    ("TEXT", "LARGE"),
    ("DISK_HASHING", "SMALL"),
]

for idx_s, (wl, pay) in enumerate(selecao):
    wl_label = r"\texttt{DISK\_HASHING} (Disk)" if wl == "DISK_HASHING" else f"\\texttt{{{wl}}} ({pay})"
    for n_val in [10, 500, 5000]:
        sub_p = df_stats[
            (df_stats["Workload"] == wl)
            & (df_stats["Payload"] == pay)
            & (df_stats["N"] == n_val)
            & (df_stats["Comparison"] == "PARALLEL_vs_SEQUENTIAL")
        ]
        sub_v = df_stats[
            (df_stats["Workload"] == wl)
            & (df_stats["Payload"] == pay)
            & (df_stats["N"] == n_val)
            & (df_stats["Comparison"] == "VIRTUAL_vs_SEQUENTIAL")
        ]
        sub_vp = df_stats[
            (df_stats["Workload"] == wl)
            & (df_stats["Payload"] == pay)
            & (df_stats["N"] == n_val)
            & (df_stats["Comparison"] == "VIRTUAL_vs_PARALLEL")
        ]

        if sub_p.empty or sub_v.empty or sub_vp.empty:
            continue

        rp = sub_p.iloc[0]
        rv = sub_v.iloc[0]
        rvp = sub_vp.iloc[0]

        seq_ms = rp["Time_B_ms"]
        seq_str = f"{seq_ms:.2f}" if seq_ms >= 1 else f"{seq_ms:.4f}"

        row_str = (
            f"{wl_label if n_val == 10 else ''} & {n_val} & {seq_str} & "
            f"{rp['Speedup_or_Ratio']:.2f}$\\times$ & {fmt_p_latex(rp['p_value_num'])} / {fmt_a12(rp['A12'])} & "
            f"{rv['Speedup_or_Ratio']:.2f}$\\times$ & {fmt_p_latex(rv['p_value_num'])} / {fmt_a12(rv['A12'])} & "
            f"{fmt_p_latex(rvp['p_value_num'])} / {fmt_a12(rvp['A12'])} \\\\"
        )
        latex_lines.append(row_str)
    if idx_s < len(selecao) - 1:
        latex_lines.append(r"\midrule")

latex_lines.extend([
    r"\bottomrule",
    r"\end{tabular}",
    r"\end{table*}",
])

tabela_path = RESULTS_DIR / "tabela1_latex.tex"
with open(tabela_path, "w", encoding="utf-8") as f:
    f.write("\n".join(latex_lines))
print(f"Generated updated LaTeX Table 1 at: {tabela_path}")

# 3. Clean Speedup Scalability Curves (1 panel per Payload + 1 panel for DISK_HASHING)
plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
})

colors = {"PARALLEL": "#1f77b4", "VIRTUAL": "#ff7f0e"}
markers = {"PARALLEL": "o", "VIRTUAL": "s"}
linestyles = {"PARALLEL": "-", "VIRTUAL": "--"}
x_ticks = [10, 50, 100, 500, 1000, 5000]

# --- Figura A: Workloads em memória (3 linhas = HASHING, JSON, TEXT; 3 colunas = SMALL, MEDIUM, LARGE) ---
mem_workloads = ["HASHING", "JSON", "TEXT"]
payloads_order = ["SMALL", "MEDIUM", "LARGE"]

fig, axes = plt.subplots(len(mem_workloads), len(payloads_order), figsize=(11.5, 8.2), sharex=True, sharey=False)

for r_idx, wl in enumerate(mem_workloads):
    for c_idx, payload in enumerate(payloads_order):
        ax = axes[r_idx, c_idx]
        sub = df_stats[
            (df_stats["Workload"] == wl)
            & (df_stats["Payload"] == payload)
            & (df_stats["Comparison"].isin(["PARALLEL_vs_SEQUENTIAL", "VIRTUAL_vs_SEQUENTIAL"]))
        ]

        for strat, comp in [("PARALLEL", "PARALLEL_vs_SEQUENTIAL"), ("VIRTUAL", "VIRTUAL_vs_SEQUENTIAL")]:
            line_df = sub[sub["Comparison"] == comp].sort_values("N")
            if line_df.empty:
                continue
            ax.plot(
                line_df["N"],
                line_df["Speedup_or_Ratio"],
                label=strat,
                color=colors[strat],
                marker=markers[strat],
                linestyle=linestyles[strat],
                linewidth=1.8,
                markersize=5,
            )

        ax.axhline(1.0, color="#d62728", linestyle="-.", linewidth=1.0, label="Break-even (1.0x)")
        ax.axhline(4.0, color="#666666", linestyle=":", linewidth=1.1, label="Physical Cores (4x)")

        ax.set_xscale("log")
        ax.set_xticks(x_ticks)
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.tick_params(axis="x", rotation=25)
        ax.set_ylim(bottom=0.0)
        ax.grid(True, which="major", linestyle="--", alpha=0.35)

        if r_idx == 0:
            ax.set_title(f"Payload: {payload}", fontweight="bold", pad=8)
        if c_idx == 0:
            ax.set_ylabel(f"{wl}\nSpeedup (x)", fontweight="bold")
        if r_idx == len(mem_workloads) - 1:
            ax.set_xlabel("Number of Items (N, log scale)")

# Legenda única no topo
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(RESULTS_DIR / "fig_speedup_memory.pdf", bbox_inches="tight")
plt.savefig(RESULTS_DIR / "fig_speedup_memory.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# --- Figura B: DISK_HASHING isolado ---
fig_d, ax_d = plt.subplots(figsize=(6.2, 4.0))
sub_disk = df_stats[
    (df_stats["Workload"] == "DISK_HASHING")
    & (df_stats["Comparison"].isin(["PARALLEL_vs_SEQUENTIAL", "VIRTUAL_vs_SEQUENTIAL"]))
]

for strat, comp in [("PARALLEL", "PARALLEL_vs_SEQUENTIAL"), ("VIRTUAL", "VIRTUAL_vs_SEQUENTIAL")]:
    line_df = sub_disk[sub_disk["Comparison"] == comp].sort_values("N")
    if line_df.empty:
        continue
    ax_d.plot(
        line_df["N"],
        line_df["Speedup_or_Ratio"],
        label=strat,
        color=colors[strat],
        marker=markers[strat],
        linestyle=linestyles[strat],
        linewidth=1.8,
        markersize=5.5,
    )

ax_d.axhline(1.0, color="#d62728", linestyle="-.", linewidth=1.0, label="Break-even (1.0x)")
ax_d.axhline(4.0, color="#666666", linestyle=":", linewidth=1.1, label="Physical Cores (4x)")
ax_d.set_xscale("log")
ax_d.set_xticks(x_ticks)
ax_d.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax_d.set_ylim(bottom=0.0)
ax_d.set_title("Speedup Curve: DISK_HASHING (SMALL)", fontweight="bold")
ax_d.set_xlabel("Number of Items (N, log scale)")
ax_d.set_ylabel("Speedup over Sequential (x)")
ax_d.grid(True, which="major", linestyle="--", alpha=0.35)
ax_d.legend(loc="best", frameon=True)

plt.tight_layout()
plt.savefig(RESULTS_DIR / "fig_speedup_disk.pdf", bbox_inches="tight")
plt.savefig(RESULTS_DIR / "fig_speedup_disk.png", dpi=300, bbox_inches="tight")
plt.close(fig_d)

print("Generated fig_speedup_memory (.pdf/.png) and fig_speedup_disk (.pdf/.png)")