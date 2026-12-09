#!/usr/bin/env python3
"""
Análise Estatística e Geração de Gráficos para Benchmarks JMH (Java 21)
Unidade Curricular: Programação Paralela e Concorrente (MEI - FCUL)

Funcionalidades:
1. Leitura robusta e validação de todos os ficheiros JSON do JMH em results/raw.
2. Preservação integral das medições individuais (fork, iteração, valor) sem perdas silenciosas.
3. Análise estatística dupla:
   - Nível da Iteração (n = 15: 3 forks x 5 iterações) -> análise exploratória distributiva.
   - Nível do Fork (n = 3: mediana por fork) -> unidade experimental independente.
4. Mann-Whitney U bilateral + Correção de Holm-Bonferroni real + Vargha-Delaney A12.
5. Cálculo de Speedup (T_seq / T_strat) e Eficiência Relativa de CPU, distinguindo ICs do JMH de testes formais.
6. Exportação automática de CSVs, Tabelas LaTeX, Resumo Textual e Gráficos PNG (300 DPI).
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu


# ==============================================================================
# 1. LEITURA ROBUSTA E VALIDAÇÃO DOS JSON DO JMH
# ==============================================================================

def carregar_json_robusto(caminho: Path) -> list:
    """Lê um ficheiro JSON do JMH, recuperando registos válidos caso o ficheiro esteja truncado."""
    with open(caminho, "r", encoding="utf-8") as f:
        conteudo = f.read().strip()
    if not conteudo:
        return []
    try:
        dados = json.loads(conteudo)
        return dados if isinstance(dados, list) else [dados]
    except json.JSONDecodeError:
        pos = len(conteudo)
        while pos > 0:
            pos = conteudo.rfind("}", 0, pos)
            if pos == -1:
                break
            tentativa = conteudo[: pos + 1] + "\n]"
            try:
                dados = json.loads(tentativa)
                print(f"[AVISO] Ficheiro truncado recuperado parcialmente: {caminho.name} ({len(dados)} entradas)")
                return dados
            except json.JSONDecodeError:
                continue
        print(f"[ERRO] Não foi possível interpretar o JSON: {caminho.name}")
        return []


def descobrir_e_carregar_jsons(raw_dir: Path, fonte: str = "todos") -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Lê os ficheiros JSON do JMH e extrai:
      - df_configs: resumo por configuração (score, scoreError, CPU, contagens)
      - df_obs: medições individuais preservando fork_idx e iter_idx
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Diretório de dados brutos não encontrado: {raw_dir}")

    todos_jsons = sorted(raw_dir.glob("*.json"))
    if fonte == "cpu":
        ficheiros = [f for f in todos_jsons if "cpu" in f.name.lower()]
    elif fonte == "sem_cpu":
        ficheiros = [f for f in todos_jsons if "cpu" not in f.name.lower()]
    else:
        ficheiros = todos_jsons

    if not ficheiros:
        raise FileNotFoundError(f"Nenhum ficheiro JSON encontrado em {raw_dir} para o filtro '{fonte}'.")

    logs_validacao = [f"Ficheiros JSON carregados ({len(ficheiros)}): {[f.name for f in ficheiros]}"]

    registos_cfg = []
    registos_obs = []

    for arq in ficheiros:
        entradas = carregar_json_robusto(arq)
        for entry_idx, item in enumerate(entradas):
            params = item.get("params", {})
            if not params:
                continue

            wl = params.get("workloadType")
            pay = params.get("payloadClass")
            strat = params.get("strategyType")
            n_items = int(params.get("numberOfItems", 0))

            metric = item.get("primaryMetric", {})
            sec_metrics = item.get("secondaryMetrics", {})
            cpu_metric = sec_metrics.get("cpu.utilization.pct", {})

            raw_nested = metric.get("rawData", [])
            cpu_raw_nested = cpu_metric.get("rawData", [])

            n_forks = len(raw_nested)
            iters_por_fork = [len(fk) for fk in raw_nested]
            total_obs = sum(iters_por_fork)

            registos_cfg.append({
                "source_file": arq.name,
                "entry_idx": entry_idx,
                "benchmark": item.get("benchmark", "").split(".")[-1],
                "workloadType": wl,
                "payloadClass": pay,
                "numberOfItems": n_items,
                "strategyType": strat,
                "score_ms": metric.get("score", np.nan),
                "error_ms": metric.get("scoreError", np.nan),
                "score_unit": metric.get("scoreUnit", "ms/op"),
                "has_cpu": bool(cpu_metric),
                "cpu_pct": cpu_metric.get("score", np.nan),
                "cpu_err": cpu_metric.get("scoreError", np.nan),
                "n_forks": n_forks,
                "n_samples": total_obs,
                "rawData": raw_nested,
                "cpu_rawData": cpu_raw_nested,
            })

            # Preservar cada medição individual com identificação explícita de fork e iteração
            for f_idx, fork_vals in enumerate(raw_nested):
                for i_idx, val in enumerate(fork_vals):
                    cpu_val = np.nan
                    if f_idx < len(cpu_raw_nested) and i_idx < len(cpu_raw_nested[f_idx]):
                        cpu_val = cpu_raw_nested[f_idx][i_idx]
                    registos_obs.append({
                        "source_file": arq.name,
                        "workloadType": wl,
                        "payloadClass": pay,
                        "numberOfItems": n_items,
                        "strategyType": strat,
                        "fork_idx": f_idx + 1,
                        "iter_idx": i_idx + 1,
                        "time_ms": float(val),
                        "cpu_pct_iter": float(cpu_val) if pd.notna(cpu_val) else np.nan,
                    })

    df_cfg_raw = pd.DataFrame(registos_cfg)
    df_obs_raw = pd.DataFrame(registos_obs)

    # Identificar e auditar configurações duplicadas antes de qualquer filtragem
    chave_cfg = ["workloadType", "payloadClass", "numberOfItems", "strategyType"]
    duplicados = df_cfg_raw[df_cfg_raw.duplicated(subset=chave_cfg, keep=False)]
    if not duplicados.empty:
        n_dups = len(duplicados)
        logs_validacao.append(
            f"[AUDITORIA] Detetadas {n_dups} linhas envolvidas em configurações duplicadas "
            f"entre ficheiros: {duplicados['source_file'].unique().tolist()}. "
            f"Priorizando registos com métrica de CPU presente e maior número de amostras (keep='last')."
        )

    # Ordenar para que registos completos (com CPU e mais amostras) fiquem por último e sejam mantidos
    df_cfg_sorted = df_cfg_raw.sort_values(
        by=["has_cpu", "n_samples", "source_file", "entry_idx"],
        ascending=[True, True, True, True]
    )
    df_cfg = df_cfg_sorted.drop_duplicates(subset=chave_cfg, keep="last").copy()

    # Filtrar observações individuais correspondentes exatamente às execuções selecionadas
    chaves_validas = df_cfg[chave_cfg + ["source_file"]].drop_duplicates()
    df_obs = df_obs_raw.merge(chaves_validas, on=chave_cfg + ["source_file"], how="inner")

    # Excluir explicitamente DISK_HASHING com payloads MEDIUM/LARGE (não aplicáveis ao desenho experimental)
    mask_invalido_cfg = (df_cfg["workloadType"] == "DISK_HASHING") & (df_cfg["payloadClass"] != "SMALL")
    if mask_invalido_cfg.any():
        logs_validacao.append(
            f"[AUDITORIA] Excluídas {mask_invalido_cfg.sum()} configurações não aplicáveis "
            f"(DISK_HASHING com payload != SMALL)."
        )
    df_cfg = df_cfg[~mask_invalido_cfg].copy()
    df_obs = df_obs[~((df_obs["workloadType"] == "DISK_HASHING") & (df_obs["payloadClass"] != "SMALL"))].copy()

    # Ordenação canónica
    df_cfg = df_cfg.sort_values(by=chave_cfg).reset_index(drop=True)
    df_obs = df_obs.sort_values(by=chave_cfg + ["fork_idx", "iter_idx"]).reset_index(drop=True)

    # Validar completude dos cenários (3 estratégias por cenário) e número de amostras
    for (wl, pay, n_it), grp in df_cfg.groupby(["workloadType", "payloadClass", "numberOfItems"]):
        presentes = set(grp["strategyType"])
        faltam = {"SEQUENTIAL", "PARALLEL", "VIRTUAL"} - presentes
        if faltam:
            logs_validacao.append(f"[ALERTA] Estratégias em falta em {wl} | {pay} | N={n_it}: {sorted(faltam)}")

    amostras_anomalas = df_cfg[df_cfg["n_samples"] != 15]
    if not amostras_anomalas.empty:
        logs_validacao.append(
            f"[ALERTA] {len(amostras_anomalas)} configurações têm n_samples != 15:\n"
            + amostras_anomalas[["workloadType", "payloadClass", "numberOfItems", "strategyType", "n_forks", "n_samples"]].to_string(index=False)
        )
    else:
        logs_validacao.append("[OK] Todas as configurações válidas possuem exatamente 15 medições (3 forks x 5 iterações).")

    return df_cfg, df_obs, logs_validacao


# ==============================================================================
# 2. MÉTRICAS ESTATÍSTICAS (HOLM-BONFERRONI, MANN-WHITNEY U, VARGHA-DELANEY A12)
# ==============================================================================

def aplicar_correcao_holm(p_values: np.ndarray) -> np.ndarray:
    """
    Implementação exata do procedimento sequencial de Holm-Bonferroni (step-down).
    Ajusta os p-values para controlar a Family-Wise Error Rate (FWER) numa família de m testes:
        p_adj_(k) = min(1.0, max_{j <= k} [ (m - j + 1) * p_(j) ])
    Lida corretamente com valores NaN mantendo-os como NaN.
    """
    p_arr = np.asarray(p_values, dtype=float)
    ajustados = np.full_like(p_arr, np.nan)

    valid_mask = ~np.isnan(p_arr)
    p_valid = p_arr[valid_mask]
    m = len(p_valid)
    if m == 0:
        return ajustados

    ordem = np.argsort(p_valid)
    p_ordenado = p_valid[ordem]

    multiplicadores = np.arange(m, 0, -1, dtype=float)
    p_mult = p_ordenado * multiplicadores
    # Garantir monotonicidade não-decrescente nos p-values ordenados
    p_monotono = np.maximum.accumulate(p_mult)
    p_monotono = np.clip(p_monotono, 0.0, 1.0)

    # Repor na ordem original
    p_final = np.empty_like(p_valid)
    p_final[ordem] = p_monotono
    ajustados[valid_mask] = p_final
    return ajustados


def vargha_delaney_a12(samples_a: np.ndarray, samples_b: np.ndarray) -> float:
    """
    Calcula o tamanho de efeito não-paramétrico Vargha-Delaney A12 para tempos de execução.
    Fórmula: A12 = P(T_A < T_B) + 0.5 * P(T_A == T_B)

    Direção da métrica (menor tempo = melhor desempenho):
      - A12 > 0.50: A amostra A tende a apresentar tempos MENORES (é mais rápida) do que B.
      - A12 < 0.50: A amostra A tende a apresentar tempos MAIORES (é mais lenta) do que B.
      - A12 = 0.50: Ausência de vantagem direcional entre A e B.
    """
    a = np.asarray(samples_a, dtype=float)
    b = np.asarray(samples_b, dtype=float)
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return np.nan

    diff = a[:, None] - b[None, :]
    less = np.sum(diff < 0)
    equal = np.sum(diff == 0)
    return float((less + 0.5 * equal) / (m * n))


def interpretar_magnitude_a12(a12: float) -> str:
    """Classifica a magnitude do efeito segundo os limiares padrão de Vargha & Delaney (2000)."""
    if pd.isna(a12):
        return "NA"
    d = abs(a12 - 0.5)
    if d < 0.06:
        return "Negligenciável"
    elif d < 0.14:
        return "Pequeno"
    elif d < 0.21:
        return "Médio"
    else:
        return "Grande"


def executar_analise_estatistica(df_cfg: pd.DataFrame, df_obs: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """
    Executa os testes pareados (PARALLEL vs SEQUENTIAL, VIRTUAL vs SEQUENTIAL, PARALLEL vs VIRTUAL)
    em duas escalas:
      1. Nível da Iteração (n = 15 amostras por estratégia)
      2. Nível do Fork (n = 3 medianas por fork independente)
    Aplica a correção de Holm separadamente à família completa de testes (ex: 70 cenários x 3 pares = 210 testes).
    """
    pares = [
        ("PARALLEL_vs_SEQUENTIAL", "PARALLEL", "SEQUENTIAL"),
        ("VIRTUAL_vs_SEQUENTIAL", "VIRTUAL", "SEQUENTIAL"),
        ("PARALLEL_vs_VIRTUAL", "PARALLEL", "VIRTUAL"),
    ]

    # Pré-calcular medianas por fork (unidade experimental independente: 3 observações por configuração)
    df_fork_med = (
        df_obs.groupby(["workloadType", "payloadClass", "numberOfItems", "strategyType", "fork_idx"], as_index=False)["time_ms"]
        .median()
        .rename(columns={"time_ms": "fork_median_ms"})
    )

    resultados = []
    cenarios = df_cfg.groupby(["workloadType", "payloadClass", "numberOfItems"])

    for (wl, pay, n_items), grp_cfg in cenarios:
        cfg_by_strat = {r["strategyType"]: r for _, r in grp_cfg.iterrows()}

        for comp_name, strat_a, strat_b in pares:
            if strat_a not in cfg_by_strat or strat_b not in cfg_by_strat:
                continue

            row_a = cfg_by_strat[strat_a]
            row_b = cfg_by_strat[strat_b]

            # 1) Amostras ao nível da iteração (n = 15)
            iter_a = df_obs[
                (df_obs["workloadType"] == wl)
                & (df_obs["payloadClass"] == pay)
                & (df_obs["numberOfItems"] == n_items)
                & (df_obs["strategyType"] == strat_a)
            ]["time_ms"].to_numpy()

            iter_b = df_obs[
                (df_obs["workloadType"] == wl)
                & (df_obs["payloadClass"] == pay)
                & (df_obs["numberOfItems"] == n_items)
                & (df_obs["strategyType"] == strat_b)
            ]["time_ms"].to_numpy()

            u_iter, p_iter = mannwhitneyu(iter_a, iter_b, alternative="two-sided")
            a12_iter = vargha_delaney_a12(iter_a, iter_b)

            # 2) Amostras ao nível do fork (n = 3 medianas de fork)
            fork_a = df_fork_med[
                (df_fork_med["workloadType"] == wl)
                & (df_fork_med["payloadClass"] == pay)
                & (df_fork_med["numberOfItems"] == n_items)
                & (df_fork_med["strategyType"] == strat_a)
            ]["fork_median_ms"].to_numpy()

            fork_b = df_fork_med[
                (df_fork_med["workloadType"] == wl)
                & (df_fork_med["payloadClass"] == pay)
                & (df_fork_med["numberOfItems"] == n_items)
                & (df_fork_med["strategyType"] == strat_b)
            ]["fork_median_ms"].to_numpy()

            u_fork, p_fork = mannwhitneyu(fork_a, fork_b, alternative="two-sided")
            a12_fork = vargha_delaney_a12(fork_a, fork_b)

            # Verificar sobreposição dos ICs 99.9% reportados pelo JMH (apenas critério descritivo/visual)
            low_a, high_a = row_a["score_ms"] - row_a["error_ms"], row_a["score_ms"] + row_a["error_ms"]
            low_b, high_b = row_b["score_ms"] - row_b["error_ms"], row_b["score_ms"] + row_b["error_ms"]
            jmh_ci_overlap = bool(max(low_a, low_b) <= min(high_a, high_b))

            # Rácio de médias: T_B / T_A (> 1.0 significa que A é mais rápida do que B)
            speedup_a_over_b = row_b["score_ms"] / row_a["score_ms"] if row_a["score_ms"] > 0 else np.nan

            resultados.append({
                "Workload": wl,
                "Payload": pay,
                "N": int(n_items),
                "Comparison": comp_name,
                "Strategy_A": strat_a,
                "Strategy_B": strat_b,
                "Mean_A_ms": row_a["score_ms"],
                "JMH_Err_A_ms": row_a["error_ms"],
                "Mean_B_ms": row_b["score_ms"],
                "JMH_Err_B_ms": row_b["error_ms"],
                "Median_Fork_A_ms": float(np.median(fork_a)),
                "Median_Fork_B_ms": float(np.median(fork_b)),
                "Speedup_A_over_B": speedup_a_over_b,
                # Nível da Iteração (n = 15)
                "n_iter_A": len(iter_a),
                "n_iter_B": len(iter_b),
                "U_iter": float(u_iter),
                "p_raw_iter": float(p_iter),
                "A12_iter": a12_iter,
                "A12_iter_magnitude": interpretar_magnitude_a12(a12_iter),
                # Nível do Fork (n = 3)
                "n_fork_A": len(fork_a),
                "n_fork_B": len(fork_b),
                "U_fork": float(u_fork),
                "p_raw_fork": float(p_fork),
                "A12_fork": a12_fork,
                "A12_fork_magnitude": interpretar_magnitude_a12(a12_fork),
                # Critério descritivo de intervalos JMH
                "JMH_999_CI_Overlap": jmh_ci_overlap,
            })

    df_stats = pd.DataFrame(resultados)

    # Aplicar correção de Holm à família completa (ex: 70 cenários x 3 pares = 210 testes)
    df_stats["p_holm_iter"] = aplicar_correcao_holm(df_stats["p_raw_iter"].to_numpy())
    df_stats["sig_iter_holm_005"] = df_stats["p_holm_iter"] < alpha

    df_stats["p_holm_fork"] = aplicar_correcao_holm(df_stats["p_raw_fork"].to_numpy())
    df_stats["sig_fork_holm_005"] = df_stats["p_holm_fork"] < alpha

    def classificar_resultado_iter(r):
        if not r["sig_iter_holm_005"]:
            return "Sem diferença significativa (Holm p >= 0.05)"
        if r["A12_iter"] > 0.5:
            return f"{r['Strategy_A']} significativamente mais rápida"
        elif r["A12_iter"] < 0.5:
            return f"{r['Strategy_B']} significativamente mais rápida"
        return "Empate exato na mediana/postos"

    df_stats["Conclusao_Iter_Holm"] = df_stats.apply(classificar_resultado_iter, axis=1)
    return df_stats


# ==============================================================================
# 3. SPEEDUP E EFICIÊNCIA RELATIVA DE CPU
# ==============================================================================

def calcular_speedups_e_eficiencia(df_cfg: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula:
      - Speedup = T_sequential / T_strategy
      - Propagação aproximada das semi-amplitudes do JMH (apenas indicador visual heurístico)
      - Eficiência relativa ao consumo de CPU = (Speedup / (CPU_strategy / CPU_sequential)) * 100
    """
    seq = df_cfg[df_cfg["strategyType"] == "SEQUENTIAL"][
        ["workloadType", "payloadClass", "numberOfItems", "score_ms", "error_ms", "cpu_pct", "cpu_err"]
    ].rename(columns={
        "score_ms": "seq_ms",
        "error_ms": "seq_err_ms",
        "cpu_pct": "seq_cpu_pct",
        "cpu_err": "seq_cpu_err",
    })

    df_spd = df_cfg[df_cfg["strategyType"].isin(["PARALLEL", "VIRTUAL"])].merge(
        seq, on=["workloadType", "payloadClass", "numberOfItems"], how="left"
    )

    df_spd["speedup"] = df_spd["seq_ms"] / df_spd["score_ms"]
    # Nota: propagação de erro de primeira ordem a partir das margens de erro JMH (99.9%)
    df_spd["speedup_jmh_err_approx"] = df_spd["speedup"] * np.sqrt(
        (df_spd["seq_err_ms"] / df_spd["seq_ms"]) ** 2
        + (df_spd["error_ms"] / df_spd["score_ms"]) ** 2
    )

    df_spd["cpu_ratio_vs_seq"] = df_spd["cpu_pct"] / df_spd["seq_cpu_pct"]
    df_spd["relative_cpu_efficiency_pct"] = (df_spd["speedup"] / df_spd["cpu_ratio_vs_seq"]) * 100.0
    return df_spd


# ==============================================================================
# 4. GERAÇÃO DE GRÁFICOS ACADÉMICOS (CORRIGIDOS E SEM FALSA EQUIVALÊNCIA)
# ==============================================================================

def formatar_rotulos_barras(ax, sufixo="x", decimais=2, fontsize=8.0, padding=3):
    for container in ax.containers:
        if hasattr(container, "datavalues"):
            labels = [
                f"{v:.{decimais}f}{sufixo}" if (pd.notna(v) and v > 0) else ""
                for v in container.datavalues
            ]
            ax.bar_label(container, labels=labels, padding=padding, fontsize=fontsize, rotation=90)


def gerar_todos_graficos(df_cfg: pd.DataFrame, df_spd: pd.DataFrame, df_stats: pd.DataFrame, plots_dir: Path):
    plots_dir.mkdir(parents=True, exist_ok=True)
    colors_spd = ["#1f77b4", "#ff7f0e"]  # PARALLEL, VIRTUAL
    colors_cpu = ["#2ca02c", "#1f77b4", "#ff7f0e"]  # SEQUENTIAL, PARALLEL, VIRTUAL

    # --------------------------------------------------------------------------
    # Gráfico 1: Speedup para DISK_HASHING (SMALL)
    # --------------------------------------------------------------------------
    df_disk = df_spd[df_spd["workloadType"] == "DISK_HASHING"]
    if not df_disk.empty:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        piv_spd = df_disk.pivot_table(index="numberOfItems", columns="strategyType", values="speedup")
        piv_err = df_disk.pivot_table(index="numberOfItems", columns="strategyType", values="speedup_jmh_err_approx").fillna(0)

        piv_spd.plot(
            kind="bar", yerr=piv_err, capsize=3.5, ax=ax, rot=0, width=0.72,
            color=colors_spd, edgecolor="black", linewidth=0.6
        )
        ax.axhline(1.0, color="#d62728", linestyle="-.", linewidth=1.1, label="Break-even (1.0x)")
        ax.axhline(4.0, color="#555555", linestyle=":", linewidth=1.1, label="Physical Cores (4.0x)")

        topo = (piv_spd + piv_err).max().max()
        ax.set_ylim(0, max(topo * 1.24, 5.5))
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True, fontsize=9)
        ax.set_title("Speedup over SEQUENTIAL: DISK_HASHING (SMALL Payload)", fontsize=12, fontweight="bold", pad=34)
        ax.set_ylabel("Speedup (T_seq / T_strategy)", fontsize=10.5)
        ax.set_xlabel("Number of Files / Items (N)", fontsize=10.5)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        formatar_rotulos_barras(ax, sufixo="x", decimais=2, fontsize=8.5, padding=3)

        plt.tight_layout()
        plt.savefig(plots_dir / "grafico_cpu_speedup_disk.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --------------------------------------------------------------------------
    # Gráficos 2A-2C: Speedup por Workload e Classe de Payload (SMALL, MEDIUM, LARGE)
    # --------------------------------------------------------------------------
    df_mem = df_spd[df_spd["workloadType"] != "DISK_HASHING"]
    for payload in ["SMALL", "MEDIUM", "LARGE"]:
        df_sub = df_mem[df_mem["payloadClass"] == payload]
        if df_sub.empty:
            continue
        workloads = sorted(df_sub["workloadType"].dropna().unique())
        fig, axes = plt.subplots(1, len(workloads), figsize=(17, 5.2))
        axes = axes.flatten() if len(workloads) > 1 else [axes]

        for idx, wl in enumerate(workloads):
            ax = axes[idx]
            sub_wl = df_sub[df_sub["workloadType"] == wl]
            piv_spd = sub_wl.pivot_table(index="numberOfItems", columns="strategyType", values="speedup")
            piv_err = sub_wl.pivot_table(index="numberOfItems", columns="strategyType", values="speedup_jmh_err_approx").fillna(0)

            piv_spd.plot(
                kind="bar", yerr=piv_err, capsize=3, ax=ax, rot=0, width=0.75,
                color=colors_spd, edgecolor="black", linewidth=0.5, legend=False
            )
            ax.axhline(1.0, color="#d62728", linestyle="-.", linewidth=1.1, label="Break-even (1.0x)")
            ax.axhline(4.0, color="#555555", linestyle=":", linewidth=1.1, label="Physical Cores (4.0x)")

            topo = (piv_spd + piv_err).max().max()
            ax.set_ylim(0, max(topo * 1.25, 5.4))
            ax.set_title(f"{wl} ({payload})", fontsize=11.5, fontweight="bold", pad=10)
            ax.set_ylabel("Speedup (T_seq / T_strategy)", fontsize=10)
            ax.set_xlabel("Number of Items (N)", fontsize=10)
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            formatar_rotulos_barras(ax, sufixo="x", decimais=2, fontsize=8.0, padding=3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=True, fontsize=10)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(plots_dir / f"grafico_cpu_speedup_{payload.lower()}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --------------------------------------------------------------------------
    # Gráficos 3A-3C: Utilização de CPU (%) por Workload e Payload (se disponível)
    # --------------------------------------------------------------------------
    df_cpu_mem = df_cfg[(df_cfg["workloadType"] != "DISK_HASHING") & (df_cfg["cpu_pct"].notna())]
    for payload in ["SMALL", "MEDIUM", "LARGE"]:
        df_sub = df_cpu_mem[df_cpu_mem["payloadClass"] == payload]
        if df_sub.empty:
            continue
        workloads = sorted(df_sub["workloadType"].dropna().unique())
        fig, axes = plt.subplots(1, len(workloads), figsize=(17.5, 5.2))
        axes = axes.flatten() if len(workloads) > 1 else [axes]

        for idx, wl in enumerate(workloads):
            ax = axes[idx]
            sub_wl = df_sub[df_sub["workloadType"] == wl]
            piv_cpu = sub_wl.pivot_table(index="numberOfItems", columns="strategyType", values="cpu_pct")
            piv_cerr = sub_wl.pivot_table(index="numberOfItems", columns="strategyType", values="cpu_err").fillna(0)
            cols_ord = [c for c in ["SEQUENTIAL", "PARALLEL", "VIRTUAL"] if c in piv_cpu.columns]
            piv_cpu = piv_cpu[cols_ord]
            piv_cerr = piv_cerr[cols_ord]

            piv_cpu.plot(
                kind="bar", yerr=piv_cerr, capsize=2.5, ax=ax, rot=0, width=0.78,
                color=colors_cpu, edgecolor="black", linewidth=0.5, legend=False
            )
            ax.axhline(12.5, color="#555555", linestyle=":", linewidth=1.1, label="1 Logical Thread (~12.5%)")
            ax.axhline(100.0, color="#d62728", linestyle="-.", linewidth=1.1, label="Max System CPU (100%)")
            ax.set_ylim(0, 118)
            ax.set_title(f"CPU Utilization: {wl} ({payload})", fontsize=11.5, fontweight="bold", pad=10)
            ax.set_ylabel("CPU Utilization (%)", fontsize=10)
            ax.set_xlabel("Number of Items (N)", fontsize=10)
            ax.grid(axis="y", linestyle="--", alpha=0.45)
            formatar_rotulos_barras(ax, sufixo="%", decimais=1, fontsize=7.5, padding=3)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=5, frameon=True, fontsize=9.5)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(plots_dir / f"grafico_cpu_utilizacao_{payload.lower()}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # --------------------------------------------------------------------------
    # Gráfico 4: Matriz de Comparação PARALLEL vs VIRTUAL (CORRIGIDA)
    # Distingue claramente:
    #   1) Teste Mann-Whitney U com correção de Holm (p_holm < 0.05) + A12
    #   2) Sobreposição de ICs de 99.9% do JMH (NÃO rotulada como equivalência)
    # --------------------------------------------------------------------------
    row_order = [
        ("HASHING", "SMALL"), ("HASHING", "MEDIUM"), ("HASHING", "LARGE"),
        ("JSON", "SMALL"), ("JSON", "MEDIUM"), ("JSON", "LARGE"),
        ("TEXT", "SMALL"), ("TEXT", "MEDIUM"), ("TEXT", "LARGE"),
        ("DISK_HASHING", "SMALL"),
    ]
    n_cols_order = [10, 50, 100, 250, 500, 1000, 5000]

    df_pv = df_stats[df_stats["Comparison"] == "PARALLEL_vs_VIRTUAL"].copy()
    spd_lookup = df_spd.set_index(["workloadType", "payloadClass", "numberOfItems", "strategyType"])["speedup"].to_dict()

    cells = {}
    cnt_par_sig, cnt_virt_sig, cnt_ns = 0, 0, 0
    cnt_ci_disjoint, cnt_ci_overlap = 0, 0

    for _, r in df_pv.iterrows():
        wl, pay, n = r["Workload"], r["Payload"], int(r["N"])
        p_spd = spd_lookup.get((wl, pay, n, "PARALLEL"), np.nan)
        v_spd = spd_lookup.get((wl, pay, n, "VIRTUAL"), np.nan)

        if r["sig_iter_holm_005"] and r["A12_iter"] > 0.5:
            status = "PAR_SIG"
            cnt_par_sig += 1
        elif r["sig_iter_holm_005"] and r["A12_iter"] < 0.5:
            status = "VIRT_SIG"
            cnt_virt_sig += 1
        else:
            status = "NS"
            cnt_ns += 1

        if r["JMH_999_CI_Overlap"]:
            cnt_ci_overlap += 1
        else:
            cnt_ci_disjoint += 1

        cells[(wl, pay, n)] = (p_spd, v_spd, status, r["A12_iter"], r["JMH_999_CI_Overlap"])

    fig, ax = plt.subplots(figsize=(14.0, 6.6))
    ax.set_xlim(0, len(n_cols_order))
    ax.set_ylim(0, len(row_order))
    ax.invert_yaxis()

    palette = {
        "PAR_SIG": ("#D6E4F0", "#1F4E78", "PARALLEL (Holm p<.05)"),
        "VIRT_SIG": ("#FCE4D6", "#833C0C", "VIRTUAL (Holm p<.05)"),
        "NS": ("#F2F2F2", "#404040", "No sig. diff. (p>=.05)"),
    }

    for r_idx, (wl, pay) in enumerate(row_order):
        for c_idx, n in enumerate(n_cols_order):
            if (wl, pay, n) not in cells:
                continue
            p_spd, v_spd, status, a12_val, ci_ov = cells[(wl, pay, n)]
            bg, fg, lbl_base = palette[status]

            # Borda tracejada se os ICs 99.9% do JMH se sobrepõem; sólida se disjuntos
            edge_style = "--" if ci_ov else "-"
            edge_w = 1.1 if ci_ov else 1.3

            rect = mpatches.FancyBboxPatch(
                (c_idx + 0.04, r_idx + 0.06), 0.92, 0.88,
                boxstyle="round,pad=0.01,rounding_size=0.06",
                facecolor=bg, edgecolor=fg, linestyle=edge_style, linewidth=edge_w
            )
            ax.add_patch(rect)

            ax.text(
                c_idx + 0.5, r_idx + 0.36,
                f"{p_spd:.2f}x vs {v_spd:.2f}x",
                ha="center", va="center", fontsize=8.8, fontweight="bold", color=fg
            )
            ci_tag = "CI overlap" if ci_ov else "CI disjoint"
            ax.text(
                c_idx + 0.5, r_idx + 0.72,
                f"A12={a12_val:.2f} | {ci_tag}",
                ha="center", va="center", fontsize=6.9, color=fg
            )

    ax.set_xticks(np.arange(len(n_cols_order)) + 0.5)
    ax.set_xticklabels([f"N = {n}" for n in n_cols_order], fontsize=10, fontweight="bold", color="#1F4E78")
    ax.xaxis.tick_top()

    ax.set_yticks(np.arange(len(row_order)) + 0.5)
    ax.set_yticklabels([f"{wl} ({pay})" for wl, pay in row_order], fontsize=9.5, fontweight="bold", color="#222222")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    total = len(cells)
    legend_handles = [
        mpatches.Patch(facecolor="#D6E4F0", edgecolor="#1F4E78",
                       label=f"PARALLEL faster (Holm p < 0.05: {cnt_par_sig}/{total})"),
        mpatches.Patch(facecolor="#FCE4D6", edgecolor="#833C0C",
                       label=f"VIRTUAL faster (Holm p < 0.05: {cnt_virt_sig}/{total})"),
        mpatches.Patch(facecolor="#F2F2F2", edgecolor="#404040",
                       label=f"No significant difference (Holm p >= 0.05: {cnt_ns}/{total})"),
        Line2D([0], [0], color="#404040", linestyle="-", linewidth=1.3,
               label=f"Solid border: Disjoint 99.9% JMH CIs ({cnt_ci_disjoint}/{total})"),
        Line2D([0], [0], color="#404040", linestyle="--", linewidth=1.1,
               label=f"Dashed border: Overlapping 99.9% JMH CIs ({cnt_ci_overlap}/{total} — inconclusive, not equivalence)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False, fontsize=8.8)

    plt.title(
        "PARALLEL vs. VIRTUAL: Speedup, Holm-Adjusted Mann-Whitney U (n=15), A12, and 99.9% JMH CI Separation",
        fontsize=11.5, fontweight="bold", color="#1F4E78", pad=26
    )
    plt.tight_layout()
    plt.savefig(plots_dir / "decision_matrix_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Gráfico 5: Distribuição do Tamanho de Efeito A12 (PARALLEL vs VIRTUAL)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    for (wl, pay), grp in df_pv.groupby(["Workload", "Payload"]):
        grp_s = grp.sort_values("N")
        lbl = f"{wl} ({pay})"
        ls = "--" if wl == "DISK_HASHING" else "-"
        ax.plot(grp_s["N"], grp_s["A12_iter"], marker="o", markersize=4.5, linewidth=1.4, linestyle=ls, label=lbl)

    ax.axhline(0.50, color="black", linestyle="-", linewidth=1.1, label="No directional advantage (A12 = 0.50)")
    ax.axhline(0.71, color="#1f77b4", linestyle=":", linewidth=1.0, label="Large effect favoring PARALLEL (A12 >= 0.71)")
    ax.axhline(0.29, color="#ff7f0e", linestyle=":", linewidth=1.0, label="Large effect favoring VIRTUAL (A12 <= 0.29)")
    ax.set_xscale("log")
    ax.set_xticks(n_cols_order)
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Vargha-Delaney A12 Effect Size (PARALLEL vs. VIRTUAL) across Batch Size N", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Number of Items (N, log scale)", fontsize=10)
    ax.set_ylabel("A12 = P(T_PAR < T_VIRT) + 0.5 P(T_PAR = T_VIRT)", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.0, frameon=True)

    plt.tight_layout()
    plt.savefig(plots_dir / "grafico_efeito_a12_par_vs_virt.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 5. EXPORTAÇÃO DE TABELAS LATEX E RESUMO TEXTUAL
# ==============================================================================

def fmt_p_latex(p: float) -> str:
    if pd.isna(p):
        return "--"
    if p < 0.001:
        return "$<0.001$"
    return f"${p:.3f}$"


def gerar_tabela_latex(df_cfg: pd.DataFrame, df_spd: pd.DataFrame, df_stats: pd.DataFrame, out_path: Path):
    """Gera a Tabela 1 em LaTeX com p-values ajustados por Holm e tamanhos de efeito A12."""
    selecao = [
        ("HASHING", "SMALL"),
        ("HASHING", "LARGE"),
        ("JSON", "SMALL"),
        ("JSON", "LARGE"),
        ("TEXT", "SMALL"),
        ("TEXT", "LARGE"),
        ("DISK_HASHING", "SMALL"),
    ]
    n_alvo = [10, 500, 5000]

    seq_lookup = df_cfg[df_cfg["strategyType"] == "SEQUENTIAL"].set_index(
        ["workloadType", "payloadClass", "numberOfItems"]
    )["score_ms"].to_dict()

    spd_lookup = df_spd.set_index(
        ["workloadType", "payloadClass", "numberOfItems", "strategyType"]
    )["speedup"].to_dict()

    stats_lookup = df_stats.set_index(
        ["Workload", "Payload", "N", "Comparison"]
    ).to_dict(orient="index")

    linhas = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Speedup over \texttt{SEQUENTIAL} and Holm-adjusted two-sided Mann--Whitney $U$ $p$-values / Vargha--Delaney $\hat{A}_{12}$ effect sizes ($n=15$ iteration-level observations across 3 forks) for $N \in \{10, 500, 5000\}$. For each pair $(A,B)$, $\hat{A}_{12} > 0.50$ indicates that strategy $A$ tends to achieve lower execution times (faster) than $B$.}",
        r"\label{tab:results_summary}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}l r r r c r c c@{}}",
        r"\toprule",
        r"\textbf{Workload (Payload)} & \textbf{$N$} & \textbf{Seq (ms)} & \textbf{Spd\textsubscript{P}} & \textbf{Par vs.\ Seq ($p_{\text{Holm}}$ / $\hat{A}_{12}$)} & \textbf{Spd\textsubscript{V}} & \textbf{Virt vs.\ Seq ($p_{\text{Holm}}$ / $\hat{A}_{12}$)} & \textbf{Par vs.\ Virt ($p_{\text{Holm}}$ / $\hat{A}_{12}$)} \\",
        r"\midrule",
    ]

    for idx_s, (wl, pay) in enumerate(selecao):
        wl_label = r"\texttt{DISK\_HASHING} (SMALL)" if wl == "DISK_HASHING" else f"\\texttt{{{wl}}} ({pay})"
        for n_val in n_alvo:
            seq_ms = seq_lookup.get((wl, pay, n_val), np.nan)
            spd_p = spd_lookup.get((wl, pay, n_val, "PARALLEL"), np.nan)
            spd_v = spd_lookup.get((wl, pay, n_val, "VIRTUAL"), np.nan)

            st_ps = stats_lookup.get((wl, pay, n_val, "PARALLEL_vs_SEQUENTIAL"), {})
            st_vs = stats_lookup.get((wl, pay, n_val, "VIRTUAL_vs_SEQUENTIAL"), {})
            st_pv = stats_lookup.get((wl, pay, n_val, "PARALLEL_vs_VIRTUAL"), {})

            seq_str = f"{seq_ms:.2f}" if (pd.notna(seq_ms) and seq_ms >= 1.0) else f"{seq_ms:.4f}"
            col_wl = wl_label if n_val == n_alvo[0] else ""

            row = (
                f"{col_wl} & {n_val} & {seq_str} & "
                f"${spd_p:.2f}\\times$ & {fmt_p_latex(st_ps.get('p_holm_iter'))} / ${st_ps.get('A12_iter', np.nan):.2f}$ & "
                f"${spd_v:.2f}\\times$ & {fmt_p_latex(st_vs.get('p_holm_iter'))} / ${st_vs.get('A12_iter', np.nan):.2f}$ & "
                f"{fmt_p_latex(st_pv.get('p_holm_iter'))} / ${st_pv.get('A12_iter', np.nan):.2f}$ \\\\"
            )
            linhas.append(row)
        if idx_s < len(selecao) - 1:
            linhas.append(r"\midrule")

    linhas.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table*}",
    ])

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas))


def gerar_resumo_textual(logs_validacao: list[str], df_cfg: pd.DataFrame, df_spd: pd.DataFrame, df_stats: pd.DataFrame, out_path: Path):
    """Gera um relatório textual detalhado com todas as contagens verificadas para o artigo."""
    total_cenarios = len(df_cfg.groupby(["workloadType", "payloadClass", "numberOfItems"]))
    total_testes = len(df_stats)

    ps = df_stats[df_stats["Comparison"] == "PARALLEL_vs_SEQUENTIAL"]
    vs = df_stats[df_stats["Comparison"] == "VIRTUAL_vs_SEQUENTIAL"]
    pv = df_stats[df_stats["Comparison"] == "PARALLEL_vs_VIRTUAL"]

    linhas = [
        "==============================================================================",
        "RELATÓRIO DE AUDITORIA E RESULTADOS ESTATÍSTICOS (BENCHMARKS JMH JAVA 21)",
        "==============================================================================",
        "",
        "1. AUDITORIA E INTEGRIDADE DOS DADOS",
        *logs_validacao,
        f"- Total de cenários válidos analisados: {total_cenarios}",
        f"- Total de configurações (cenário x estratégia): {len(df_cfg)}",
        f"- Família completa de testes pareados: {total_testes} ({total_cenarios} cenários x 3 pares)",
        "",
        "2. RESULTADOS AO NÍVEL DA ITERAÇÃO (n = 15: 3 forks x 5 iterações) — ANÁLISE EXPLORATÓRIA",
        "   [Nota: p_holm calculado via procedimento sequencial de Holm-Bonferroni sobre os 210 testes]",
        "",
        "   A) PARALLEL vs. SEQUENTIAL:",
        f"      - Significativamente mais rápido (p_holm < 0.05 e A12 > 0.50): {((ps['sig_iter_holm_005']) & (ps['A12_iter'] > 0.5)).sum()}/{len(ps)}",
        f"      - Significativamente mais lento  (p_holm < 0.05 e A12 < 0.50): {((ps['sig_iter_holm_005']) & (ps['A12_iter'] < 0.5)).sum()}/{len(ps)}",
        f"      - Sem diferença significativa    (p_holm >= 0.05):              {(~ps['sig_iter_holm_005']).sum()}/{len(ps)}",
        f"      - Sem correção de Holm (p_raw < 0.05):                         {(ps['p_raw_iter'] < 0.05).sum()}/{len(ps)}",
        "",
        "   B) VIRTUAL vs. SEQUENTIAL:",
        f"      - Significativamente mais rápido (p_holm < 0.05 e A12 > 0.50): {((vs['sig_iter_holm_005']) & (vs['A12_iter'] > 0.5)).sum()}/{len(vs)}",
        f"      - Significativamente mais lento  (p_holm < 0.05 e A12 < 0.50): {((vs['sig_iter_holm_005']) & (vs['A12_iter'] < 0.5)).sum()}/{len(vs)}",
        f"      - Sem diferença significativa    (p_holm >= 0.05):              {(~vs['sig_iter_holm_005']).sum()}/{len(vs)}",
        f"      - Sem correção de Holm (p_raw < 0.05):                         {(vs['p_raw_iter'] < 0.05).sum()}/{len(vs)}",
        "",
        "   C) PARALLEL vs. VIRTUAL:",
        f"      - PARALLEL significativamente mais rápido (p_holm < 0.05, A12 > 0.50): {((pv['sig_iter_holm_005']) & (pv['A12_iter'] > 0.5)).sum()}/{len(pv)}",
        f"      - VIRTUAL significativamente mais rápido  (p_holm < 0.05, A12 < 0.50): {((pv['sig_iter_holm_005']) & (pv['A12_iter'] < 0.5)).sum()}/{len(pv)}",
        f"      - Sem diferença significativa           (p_holm >= 0.05):            {(~pv['sig_iter_holm_005']).sum()}/{len(pv)}",
        f"      - Sem correção de Holm (p_raw < 0.05, PARALLEL mais rápido):         {((pv['p_raw_iter'] < 0.05) & (pv['A12_iter'] > 0.5)).sum()}/{len(pv)}",
        "",
        "3. RESULTADOS AO NÍVEL DO FORK (n = 3 medianas por fork) — UNIDADE EXPERIMENTAL INDEPENDENTE",
        f"   - Menor p-value bruto possível para n1=n2=3 no Mann-Whitney U bilateral: {pv['p_raw_fork'].min():.4f}",
        f"   - Testes significativos a alpha = 0.05 ao nível do fork: {(df_stats['p_raw_fork'] < 0.05).sum()}/{total_testes}",
        f"   - Cenários PARALLEL vs VIRTUAL com dominância total entre forks (A12_fork == 1.00): {(pv['A12_fork'] == 1.0).sum()}/{len(pv)}",
        f"   - Cenários PARALLEL vs VIRTUAL com dominância total de VIRTUAL (A12_fork == 0.00): {(pv['A12_fork'] == 0.0).sum()}/{len(pv)}",
        "",
        "4. CRITÉRIO DESCRITIVO DE INTERVALOS DE CONFIANÇA DO JMH (99.9%) — PARALLEL vs. VIRTUAL",
        f"   - Intervalos disjuntos (separação visual clara): {(~pv['JMH_999_CI_Overlap']).sum()}/{len(pv)}",
        f"   - Intervalos sobrepostos (inconclusivo; NÃO prova equivalência): {pv['JMH_999_CI_Overlap'].sum()}/{len(pv)}",
    ]

    texto = "\n".join(linhas)
    print(texto)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(texto)


# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Análise estatística rigorosa de benchmarks JMH.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "raw",
        help="Diretório contendo os ficheiros JSON originais do JMH (padrão: ../results/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "results" / "corrigido",
        help="Diretório onde serão guardados todos os outputs corrigidos (padrão: ../results/corrigido).",
    )
    parser.add_argument(
        "--fonte",
        choices=["todos", "cpu", "sem_cpu"],
        default="todos",
        help="Subconjunto de JSONs a carregar: 'todos' (prioriza registos com CPU), 'cpu' ou 'sem_cpu'.",
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    csv_dir = out_dir / "csv"
    plots_dir = out_dir / "plots"
    latex_dir = out_dir / "latex"
    for d in (out_dir, csv_dir, plots_dir, latex_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Carregar e validar dados
    df_cfg, df_obs, logs_validacao = descobrir_e_carregar_jsons(args.raw_dir, fonte=args.fonte)

    # Exportar medições individuais e configurações processadas
    df_obs.to_csv(csv_dir / "medicoes_individuais_forks_iteracoes.csv", index=False)
    df_cfg.drop(columns=["rawData", "cpu_rawData"]).to_csv(csv_dir / "configuracoes_jmh_processadas.csv", index=False)

    # 2. Calcular speedups e eficiência de CPU
    df_spd = calcular_speedups_e_eficiencia(df_cfg)
    df_spd.drop(columns=["rawData", "cpu_rawData"]).to_csv(csv_dir / "speedups_e_eficiencia_cpu.csv", index=False)

    # 3. Executar análise estatística completa (Mann-Whitney U + Holm + A12)
    df_stats = executar_analise_estatistica(df_cfg, df_obs, alpha=0.05)
    df_stats.to_csv(csv_dir / "testes_estatisticos_completos.csv", index=False)

    # Exportações dedicadas pedidas
    cols_p = ["Workload", "Payload", "N", "Comparison", "p_raw_iter", "p_holm_iter", "sig_iter_holm_005", "p_raw_fork", "p_holm_fork"]
    df_stats[cols_p].to_csv(csv_dir / "pvalues_originais_e_holm.csv", index=False)

    cols_a12 = ["Workload", "Payload", "N", "Comparison", "A12_iter", "A12_iter_magnitude", "A12_fork", "A12_fork_magnitude"]
    df_stats[cols_a12].to_csv(csv_dir / "tamanhos_efeito_a12.csv", index=False)

    # 4. Gerar gráficos em alta resolução
    gerar_todos_graficos(df_cfg, df_spd, df_stats, plots_dir)

    # 5. Gerar Tabela 1 em LaTeX e CSV equivalente
    gerar_tabela_latex(df_cfg, df_spd, df_stats, latex_dir / "tabela1_resultados_holm.tex")

    # 6. Gerar resumo textual completo
    gerar_resumo_textual(logs_validacao, df_cfg, df_spd, df_stats, out_dir / "resumo_estatistico.txt")
    print(f"\n[CONCLUÍDO] Todos os ficheiros foram exportados para: {out_dir}")


if __name__ == "__main__":
    main()