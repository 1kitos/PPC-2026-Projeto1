import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def carregar_json_parcial(caminho):
    with open(caminho, 'r', encoding='utf-8') as f:
        conteudo = f.read().strip()
    try:
        return json.loads(conteudo)
    except json.JSONDecodeError:
        pos = len(conteudo)
        while pos > 0:
            pos = conteudo.rfind('}', 0, pos)
            if pos == -1:
                break
            tentativa = conteudo[:pos+1] + '\n]'
            try:
                return json.loads(tentativa)
            except json.JSONDecodeError:
                continue
        return []

# Exact paths
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR.parent / 'results'

# 1. Load CPU results from 'results/raw'
dados1 = carregar_json_parcial(RESULTS_DIR / 'raw/jmh-result-cpu.json')
dados2 = carregar_json_parcial(RESULTS_DIR / 'raw/jmh-result-cpu-250.json')
dados3 = carregar_json_parcial(RESULTS_DIR / 'raw/jmh-result-cpu-resto50.json')
todos_dados = dados1 + dados2 + dados3

with open(RESULTS_DIR / 'resultados_cpu_limpos.json', 'w', encoding='utf-8') as f:
    json.dump(todos_dados, f, indent=2)

# 2. Extract metrics into DataFrame
linhas = []
for item in todos_dados:
    params = item.get('params', {})
    metric = item.get('primaryMetric', {})
    sec_metrics = item.get('secondaryMetrics', {})
    cpu_metric = sec_metrics.get('cpu.utilization.pct', {})
    
    linhas.append({
        'benchmark': item.get('benchmark', '').split('.')[-1],
        'numberOfItems': int(params.get('numberOfItems', 0)),
        'payloadClass': params.get('payloadClass'),
        'strategyType': params.get('strategyType'),
        'workloadType': params.get('workloadType'),
        'score_ms': metric.get('score', np.nan),
        'error_ms': metric.get('scoreError', np.nan),
        'cpu_pct': cpu_metric.get('score', np.nan),
        'cpu_err': cpu_metric.get('scoreError', np.nan)
    })

df = pd.DataFrame(linhas)
df = df.drop_duplicates(
    subset=['numberOfItems', 'payloadClass', 'strategyType', 'workloadType'],
    keep='last'
)

df = df[~((df['workloadType'] == 'DISK_HASHING') & (df['payloadClass'] != 'SMALL'))]
df = df.sort_values(by=['workloadType', 'payloadClass', 'numberOfItems', 'strategyType'])

df.to_csv(RESULTS_DIR / 'resultados_jmh_cpu.csv', index=False)
print(f"Total valid unique CPU records: {len(df)}")

# 3. Compute Speedup (T_seq / T_strat) and propagated error
seq_df = df[df['strategyType'] == 'SEQUENTIAL'][
    ['workloadType', 'payloadClass', 'numberOfItems', 'score_ms', 'error_ms']
].rename(columns={'score_ms': 'seq_ms', 'error_ms': 'seq_err'})

df_spd = df[df['strategyType'].isin(['PARALLEL', 'VIRTUAL'])].merge(
    seq_df, on=['workloadType', 'payloadClass', 'numberOfItems'], how='left'
)
df_spd['speedup'] = df_spd['seq_ms'] / df_spd['score_ms']
df_spd['speedup_err'] = df_spd['speedup'] * np.sqrt(
    (df_spd['seq_err'] / df_spd['seq_ms'])**2 + (df_spd['error_ms'] / df_spd['score_ms'])**2
)

def formatar_rotulos(ax, sufixo='x', decimais=2, fontsize=8.5, padding=4):
    """Adds formatted labels above bars, omitting missing values."""
    for container in ax.containers:
        if hasattr(container, 'datavalues'):
            labels = [
                f"{v:.{decimais}f}{sufixo}" if (pd.notna(v) and v > 0) else ''
                for v in container.datavalues
            ]
            ax.bar_label(container, labels=labels, padding=padding, fontsize=fontsize, rotation=90)

colors_spd = ['#1f77b4', '#ff7f0e']  # PARALLEL (blue), VIRTUAL (orange)
colors_cpu = ['#2ca02c', '#1f77b4', '#ff7f0e']  # SEQUENTIAL (green), PARALLEL (blue), VIRTUAL (orange)

# ==============================================================================
# 4A. SPEEDUP BAR CHART FOR DISK_HASHING (Disk I/O)
# ==============================================================================
df_disk = df_spd[df_spd['workloadType'] == 'DISK_HASHING']

if not df_disk.empty:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    
    pivot_spd = df_disk.pivot_table(index='numberOfItems', columns='strategyType', values='speedup')
    pivot_err = df_disk.pivot_table(index='numberOfItems', columns='strategyType', values='speedup_err').fillna(0)
    
    pivot_spd.plot(
        kind='bar',
        yerr=pivot_err,
        capsize=4,
        ax=ax,
        rot=0,
        width=0.72,
        color=colors_spd,
        edgecolor='black',
        linewidth=0.6
    )
    
    ax.axhline(1.0, color='red', linestyle='-.', linewidth=1.2, label='Break-even (1.0x)')
    ax.axhline(4.0, color='gray', linestyle=':', linewidth=1.2, label='Physical Cores (4.0x)')
    
    topo_y = (pivot_spd + pivot_err).max().max()
    ax.set_ylim(0, max(topo_y * 1.24, 5.6))
    
    # Legenda ancorada imediatamente acima da borda do gráfico, título bem acima dela
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=4, frameon=True, fontsize=9)
    ax.set_title('Speedup over Sequential (CPU Run): DISK_HASHING (Disk I/O)', fontsize=13, fontweight='bold', pad=38)
    ax.set_ylabel('Speedup (T_seq / T_strat) — Higher is better', fontsize=11)
    ax.set_xlabel('Number of Files / Items (N)', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    formatar_rotulos(ax, sufixo='x', decimais=2, fontsize=9, padding=4)

    plt.tight_layout()
    nome_disk = RESULTS_DIR / 'grafico_cpu_speedup_disk.png'
    plt.savefig(nome_disk, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_disk}")

# ==============================================================================
# 4B. SPEEDUP BAR CHARTS BY PAYLOAD CLASS (SMALL, MEDIUM, LARGE) — 1x3 LAYOUT
# ==============================================================================
df_mem = df_spd[df_spd['workloadType'] != 'DISK_HASHING']

for payload in ['SMALL', 'MEDIUM', 'LARGE']:
    df_sub = df_mem[df_mem['payloadClass'] == payload]
    if df_sub.empty:
        continue
    workloads = sorted(df_sub['workloadType'].dropna().unique())
    
    n_wl = len(workloads)
    cols = 3
    rows = math.ceil(n_wl / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(17, 5.5 * rows))
    axes = axes.flatten() if n_wl > 1 else [axes]

    for idx, wl in enumerate(workloads):
        ax = axes[idx]
        subset = df_sub[df_sub['workloadType'] == wl]
        
        pivot_spd = subset.pivot_table(index='numberOfItems', columns='strategyType', values='speedup')
        pivot_err = subset.pivot_table(index='numberOfItems', columns='strategyType', values='speedup_err').fillna(0)
        
        pivot_spd.plot(
            kind='bar', 
            yerr=pivot_err, 
            capsize=3, 
            ax=ax, 
            rot=0, 
            width=0.75,
            color=colors_spd,
            edgecolor='black',
            linewidth=0.5,
            legend=False  # Desativa legenda individual para não sobrepor o título
        )
        
        ax.axhline(1.0, color='red', linestyle='-.', linewidth=1.1, label='Break-even (1.0x)')
        ax.axhline(4.0, color='gray', linestyle=':', linewidth=1.1, label='Physical Cores (4.0x)')
        
        topo_y = (pivot_spd + pivot_err).max().max()
        ax.set_ylim(0, max(topo_y * 1.25, 5.4))
        
        ax.set_title(f'Speedup: {wl} | Payload: {payload}', fontsize=12, fontweight='bold', pad=12)
        ax.set_ylabel('Speedup (x) — Higher is better', fontsize=10)
        ax.set_xlabel('Number of Items (N)', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        formatar_rotulos(ax, sufixo='x', decimais=2, fontsize=8.5, padding=4)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    # Legenda única global no topo da figura, sem tocar nos títulos dos subgráficos
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.03),
        ncol=4,
        frameon=True,
        fontsize=10
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    nome_img = RESULTS_DIR / f'grafico_cpu_speedup_{payload.lower()}.png'
    plt.savefig(nome_img, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_img}")

# ==============================================================================
# 5. CPU UTILIZATION (%) BAR CHARTS BY PAYLOAD CLASS — 1x3 LAYOUT
# ==============================================================================
df_cpu_mem = df[df['workloadType'] != 'DISK_HASHING']
ordem_estrategias = ['SEQUENTIAL', 'PARALLEL', 'VIRTUAL']

for payload in ['SMALL', 'MEDIUM', 'LARGE']:
    df_sub = df_cpu_mem[df_cpu_mem['payloadClass'] == payload]
    if df_sub.empty:
        continue
    workloads = sorted(df_sub['workloadType'].dropna().unique())
    
    n_wl = len(workloads)
    cols = 3
    rows = math.ceil(n_wl / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(18, 5.5 * rows))
    axes = axes.flatten() if n_wl > 1 else [axes]

    for idx, wl in enumerate(workloads):
        ax = axes[idx]
        subset = df_sub[df_sub['workloadType'] == wl]
        
        pivot_cpu = subset.pivot_table(index='numberOfItems', columns='strategyType', values='cpu_pct')
        pivot_cpu_err = subset.pivot_table(index='numberOfItems', columns='strategyType', values='cpu_err').fillna(0)
        
        cols_presentes = [c for c in ordem_estrategias if c in pivot_cpu.columns]
        pivot_cpu = pivot_cpu[cols_presentes]
        pivot_cpu_err = pivot_cpu_err[cols_presentes]
        
        pivot_cpu.plot(
            kind='bar', 
            yerr=pivot_cpu_err, 
            capsize=2.5, 
            ax=ax, 
            rot=0, 
            width=0.78,
            color=colors_cpu,
            edgecolor='black',
            linewidth=0.5,
            legend=False  # Desativa legenda individual
        )
        
        ax.axhline(12.5, color='gray', linestyle=':', linewidth=1.1, label='1 Thread Cap (~12.5%)')
        ax.axhline(100.0, color='red', linestyle='-.', linewidth=1.1, label='Max CPU (100%)')
        ax.set_ylim(0, 118)
        
        ax.set_title(f'CPU Utilization: {wl} | Payload: {payload}', fontsize=12, fontweight='bold', pad=12)
        ax.set_ylabel('CPU Utilization (%)', fontsize=10)
        ax.set_xlabel('Number of Items (N)', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        formatar_rotulos(ax, sufixo='%', decimais=1, fontsize=7.5, padding=4)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    # Legenda única global no topo da figura
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.03),
        ncol=5,
        frameon=True,
        fontsize=10
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    nome_cpu = RESULTS_DIR / f'grafico_cpu_utilizacao_{payload.lower()}.png'
    plt.savefig(nome_cpu, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_cpu}")

# ==============================================================================
# 6. CLEAN EFFICIENCY COMPARISON AT STEADY STATE (N = 5000): PARALLEL vs VIRTUAL
# ==============================================================================
df_5000 = df_spd[
    (df_spd['numberOfItems'] == 5000) & 
    (df_spd['workloadType'] != 'DISK_HASHING')
].copy()

fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True)

markers_wl = {'HASHING': 'o', 'JSON': 's', 'TEXT': '^'}
colors_strat = {'PARALLEL': '#1f77b4', 'VIRTUAL': '#ff7f0e'}

for idx, payload in enumerate(['SMALL', 'MEDIUM', 'LARGE']):
    ax = axes[idx]
    sub_p = df_5000[df_5000['payloadClass'] == payload]
    
    ax.axhline(1.0, color='red', linestyle='-.', linewidth=1.0, alpha=0.6, label='Break-even (1.0x)')
    ax.axhline(4.0, color='gray', linestyle=':', linewidth=1.1, alpha=0.8, label='Physical Cores (4.0x)')

    for wl in ['HASHING', 'JSON', 'TEXT']:
        sub_wl = sub_p[sub_p['workloadType'] == wl].set_index('strategyType')
        if 'PARALLEL' not in sub_wl.index or 'VIRTUAL' not in sub_wl.index:
            continue
            
        p_cpu, p_spd = sub_wl.loc['PARALLEL', 'cpu_pct'], sub_wl.loc['PARALLEL', 'speedup']
        v_cpu, v_spd = sub_wl.loc['VIRTUAL', 'cpu_pct'], sub_wl.loc['VIRTUAL', 'speedup']
        
        # Linha tracejada a ligar PARALLEL -> VIRTUAL para mostrar o deslocamento exato
        ax.plot([p_cpu, v_cpu], [p_spd, v_spd], color='black', linestyle='--', linewidth=1.2, alpha=0.6, zorder=1)
        
        # Ponto PARALLEL
        ax.scatter(p_cpu, p_spd, color=colors_strat['PARALLEL'], marker=markers_wl[wl],
                   s=120, edgecolors='black', linewidth=0.8, zorder=2,
                   label='PARALLEL' if (idx == 0 and wl == 'HASHING') else "")
        
        # Ponto VIRTUAL
        ax.scatter(v_cpu, v_spd, color=colors_strat['VIRTUAL'], marker=markers_wl[wl],
                   s=120, edgecolors='black', linewidth=0.8, zorder=2,
                   label='VIRTUAL' if (idx == 0 and wl == 'HASHING') else "")
        
        # Etiqueta direta com o nome do Workload junto ao ponto PARALLEL
        ax.annotate(
            wl,
            (p_cpu, p_spd),
            xytext=(-6, 8),
            textcoords='offset points',
            fontsize=9,
            fontweight='bold',
            ha='center'
        )

    ax.set_title(f'Eficiência (N=5000) | Payload: {payload}', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Utilização de CPU (%)', fontsize=10)
    if idx == 0:
        ax.set_ylabel('Speedup (x) — Mais alto é melhor', fontsize=10)
    ax.set_xlim(65, 98)
    ax.set_ylim(0.5, 5.3)
    ax.grid(True, linestyle='--', alpha=0.5)

# Criar legenda limpa com formas (Workloads) e cores (Estratégias)
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='PARALLEL', markerfacecolor='#1f77b4', markeredgecolor='black', markersize=9),
    Line2D([0], [0], marker='o', color='w', label='VIRTUAL', markerfacecolor='#ff7f0e', markeredgecolor='black', markersize=9),
    Line2D([0], [0], marker='o', color='w', label='HASHING', markerfacecolor='gray', markeredgecolor='black', markersize=8),
    Line2D([0], [0], marker='s', color='w', label='JSON', markerfacecolor='gray', markeredgecolor='black', markersize=8),
    Line2D([0], [0], marker='^', color='w', label='TEXT', markerfacecolor='gray', markeredgecolor='black', markersize=8),
    Line2D([0], [0], color='gray', linestyle=':', linewidth=1.2, label='Physical Cores (4.0x)')
]

fig.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=6, frameon=True, fontsize=9)
plt.tight_layout(rect=[0, 0, 1, 0.94])
nome_eff = RESULTS_DIR / 'grafico_cpu_eficiencia_n5000.png'
plt.savefig(nome_eff, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Generated: {nome_eff}")

# ==============================================================================
# 7. SCALING EFFICIENCY (%) BAR CHARTS ACROSS ALL N (10 to 5000)
# Formula: Efficiency (%) = (Speedup / (CPU_strat / CPU_seq)) * 100
# ==============================================================================
seq_cpu = df[df['strategyType'] == 'SEQUENTIAL'][
    ['workloadType', 'payloadClass', 'numberOfItems', 'cpu_pct']
].rename(columns={'cpu_pct': 'seq_cpu_pct'})

df_eff_all = df_spd.merge(
    seq_cpu, on=['workloadType', 'payloadClass', 'numberOfItems'], how='left'
)

# Fator de aumento de CPU em relação ao sequencial (ex: 80% / 12.5% = 6.4x mais CPU)
df_eff_all['cpu_ratio'] = df_eff_all['cpu_pct'] / df_eff_all['seq_cpu_pct']
df_eff_all['efficiency_pct'] = (df_eff_all['speedup'] / df_eff_all['cpu_ratio']) * 100.0

# 7A. Gráfico individual para DISK_HASHING (SMALL)
df_eff_disk = df_eff_all[df_eff_all['workloadType'] == 'DISK_HASHING']

if not df_eff_disk.empty:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    pivot_eff = df_eff_disk.pivot_table(index='numberOfItems', columns='strategyType', values='efficiency_pct')
    
    pivot_eff.plot(
        kind='bar',
        ax=ax,
        rot=0,
        width=0.72,
        color=colors_spd,
        edgecolor='black',
        linewidth=0.6
    )
    
    ax.axhline(100.0, color='gray', linestyle=':', linewidth=1.2, label='Ideal Linear Efficiency (100%)')
    ax.set_ylim(0, max(pivot_eff.max().max() * 1.22, 115))
    
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, fontsize=9)
    ax.set_title('Scaling Efficiency per CPU (%): DISK_HASHING (SMALL)', fontsize=13, fontweight='bold', pad=38)
    ax.set_ylabel('Efficiency (%) — Higher is better', fontsize=11)
    ax.set_xlabel('Number of Files / Items (N)', fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    formatar_rotulos(ax, sufixo='%', decimais=1, fontsize=9, padding=4)

    plt.tight_layout()
    nome_eff_disk = RESULTS_DIR / 'grafico_cpu_eficiencia_disk.png'
    plt.savefig(nome_eff_disk, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_eff_disk}")

# 7B. Gráficos 1x3 por Payload Class (SMALL, MEDIUM, LARGE)
df_eff_mem = df_eff_all[df_eff_all['workloadType'] != 'DISK_HASHING']

for payload in ['SMALL', 'MEDIUM', 'LARGE']:
    df_sub = df_eff_mem[df_eff_mem['payloadClass'] == payload]
    if df_sub.empty:
        continue
    workloads = sorted(df_sub['workloadType'].dropna().unique())
    
    n_wl = len(workloads)
    cols = 3
    rows = math.ceil(n_wl / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(17, 5.5 * rows))
    axes = axes.flatten() if n_wl > 1 else [axes]

    for idx, wl in enumerate(workloads):
        ax = axes[idx]
        subset = df_sub[df_sub['workloadType'] == wl]
        
        pivot_eff = subset.pivot_table(index='numberOfItems', columns='strategyType', values='efficiency_pct')
        
        pivot_eff.plot(
            kind='bar',
            ax=ax,
            rot=0,
            width=0.75,
            color=colors_spd,
            edgecolor='black',
            linewidth=0.5,
            legend=False
        )
        
        ax.axhline(100.0, color='gray', linestyle=':', linewidth=1.1, label='Ideal Linear Efficiency (100%)')
        ax.set_ylim(0, max(pivot_eff.max().max() * 1.24, 115))
        
        ax.set_title(f'CPU Efficiency: {wl} | Payload: {payload}', fontsize=12, fontweight='bold', pad=12)
        ax.set_ylabel('Efficiency (%) — Higher is better', fontsize=10)
        ax.set_xlabel('Number of Items (N)', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        formatar_rotulos(ax, sufixo='%', decimais=1, fontsize=8.5, padding=4)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.03),
        ncol=3,
        frameon=True,
        fontsize=10
    )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    nome_eff_img = RESULTS_DIR / f'grafico_cpu_eficiencia_{payload.lower()}.png'
    plt.savefig(nome_eff_img, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_eff_img}")


    # Verificação de equivalência estatística (sobreposição de intervalos de confiança JMH 99.9%)
for (wl, pay, n), grp in df.groupby(['workloadType', 'payloadClass', 'numberOfItems']):
    s = grp.set_index('strategyType')
    p_low, p_high = s.loc['PARALLEL', 'score_ms'] - s.loc['PARALLEL', 'error_ms'], s.loc['PARALLEL', 'score_ms'] + s.loc['PARALLEL', 'error_ms']
    v_low, v_high = s.loc['VIRTUAL', 'score_ms'] - s.loc['VIRTUAL', 'error_ms'], s.loc['VIRTUAL', 'score_ms'] + s.loc['VIRTUAL', 'error_ms']
    
    empate_estatistico = max(p_low, v_low) <= min(p_high, v_high)
    print(f"{wl:12s} | {pay:6s} | N={n:4d} | Empate Estatístico: {empate_estatistico}")


# ==============================================================================
# 8. GERAR IMAGEM DA TABELA DE EQUIVALÊNCIA ESTATÍSTICA COM MATPLOTLIB
# ==============================================================================
linhas_estat = []
for (wl, pay, n), grp in df.groupby(['workloadType', 'payloadClass', 'numberOfItems']):
    s = grp.set_index('strategyType')
    p_sc, p_err = s.loc['PARALLEL', 'score_ms'], s.loc['PARALLEL', 'error_ms']
    v_sc, v_err = s.loc['VIRTUAL', 'score_ms'], s.loc['VIRTUAL', 'error_ms']
    seq_sc = s.loc['SEQUENTIAL', 'score_ms']
    
    p_low, p_high = p_sc - p_err, p_sc + p_err
    v_low, v_high = v_sc - v_err, v_sc + v_err
    empate = max(p_low, v_low) <= min(p_high, v_high)
    
    linhas_estat.append({
        'Workload': wl,
        'Payload': pay,
        'N': str(n),
        'PARALLEL (ms)': f"{p_sc:.4f} ± {p_err:.4f}",
        'VIRTUAL (ms)': f"{v_sc:.4f} ± {v_err:.4f}",
        'Speedup PAR': f"{seq_sc / p_sc:.2f}x",
        'Speedup VIR': f"{seq_sc / v_sc:.2f}x",
        'Resultado': 'Empate Técnico' if empate else 'PARALLEL Superior'
    })

df_tab = pd.DataFrame(linhas_estat).sort_values(by=['Workload', 'Payload', 'N'])

# Ajustar altura da figura automaticamente consoante o número de linhas
n_rows, n_cols = df_tab.shape
fig_height = max(4.5, 0.34 * n_rows + 1.4)
fig, ax = plt.subplots(figsize=(14, fig_height))
ax.axis('off')

tabela = ax.table(
    cellText=df_tab.values,
    colLabels=df_tab.columns,
    cellLoc='center',
    loc='center'
)

tabela.auto_set_font_size(False)
tabela.set_fontsize(8.5)
tabela.scale(1.0, 1.35)

# Formatação visual das células (cabeçalho azul escuro + destaque nas linhas)
for (row, col), cell in tabela.get_celld().items():
    cell.set_edgecolor('#CCCCCC')
    cell.set_linewidth(0.6)
    if row == 0:
        cell.set_facecolor('#1f4e78')
        cell.get_text().set_color('white')
        cell.get_text().set_weight('bold')
    else:
        resultado = df_tab.iloc[row - 1]['Resultado']
        if col == n_cols - 1:
            # Destacar coluna de resultado: verde suave para empate, azul suave para PARALLEL
            cell.set_facecolor('#e2efda' if resultado == 'Empate Técnico' else '#d9e1f2')
            cell.get_text().set_weight('bold')
        else:
            cell.set_facecolor('#f9f9f9' if row % 2 == 0 else 'white')

ax.set_title(
    'Análise de Equivalência Estatística: PARALLEL vs. VIRTUAL (IC JMH 99,9%)',
    fontsize=12,
    fontweight='bold',
    pad=12
)

plt.tight_layout()
nome_tabela = RESULTS_DIR / 'tabela_equivalencia_estatistica.png'
plt.savefig(nome_tabela, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Generated: {nome_tabela}")

# ==============================================================================
# 9. MATRIZ DE DECISÃO (10x7 HEATMAP) — EQUIVALÊNCIA ESTATÍSTICA (IC 99,9%)
# ==============================================================================
import matplotlib.patches as mpatches

row_order = [
    ('HASHING', 'SMALL'), ('HASHING', 'MEDIUM'), ('HASHING', 'LARGE'),
    ('JSON', 'SMALL'), ('JSON', 'MEDIUM'), ('JSON', 'LARGE'),
    ('TEXT', 'SMALL'), ('TEXT', 'MEDIUM'), ('TEXT', 'LARGE'),
    ('DISK_HASHING', 'SMALL')
]
n_cols_order = [10, 50, 100, 250, 500, 1000, 5000]

cells = {}
count_par, count_tie = 0, 0

for (wl, pay, n), grp in df.groupby(['workloadType', 'payloadClass', 'numberOfItems']):
    s = grp.set_index('strategyType')
    p_sc, p_err = s.loc['PARALLEL', 'score_ms'], s.loc['PARALLEL', 'error_ms']
    v_sc, v_err = s.loc['VIRTUAL', 'score_ms'], s.loc['VIRTUAL', 'error_ms']
    seq_sc = s.loc['SEQUENTIAL', 'score_ms']

    is_tie = max(p_sc - p_err, v_sc - v_err) <= min(p_sc + p_err, v_sc + v_err)
    status = 'TIE' if is_tie else 'PAR'

    if status == 'PAR':
        count_par += 1
    else:
        count_tie += 1

    cells[(wl, pay, int(n))] = (seq_sc / p_sc, seq_sc / v_sc, status)

fig, ax = plt.subplots(figsize=(13.5, 6.2))
ax.set_xlim(0, len(n_cols_order))
ax.set_ylim(0, len(row_order))
ax.invert_yaxis()

color_par, border_par = '#D6E4F0', '#1F4E78'
color_tie, border_tie = '#E2EFDA', '#385723'

for r_idx, (wl, pay) in enumerate(row_order):
    for c_idx, n in enumerate(n_cols_order):
        if (wl, pay, n) not in cells:
            continue
        p_spd, v_spd, status = cells[(wl, pay, n)]
        bg = color_par if status == 'PAR' else color_tie
        txt_col = border_par if status == 'PAR' else border_tie

        rect = mpatches.FancyBboxPatch(
            (c_idx + 0.04, r_idx + 0.06), 0.92, 0.88,
            boxstyle="round,pad=0.01,rounding_size=0.06",
            facecolor=bg, edgecolor='#B8C4D0', linewidth=0.8
        )
        ax.add_patch(rect)

        ax.text(
            c_idx + 0.5, r_idx + 0.42,
            f"{p_spd:.2f}x  vs  {v_spd:.2f}x",
            ha='center', va='center', fontsize=9, fontweight='bold', color=txt_col
        )
        sub_lbl = "PARALLEL" if status == 'PAR' else "Statistical Tie"
        ax.text(
            c_idx + 0.5, r_idx + 0.74,
            sub_lbl,
            ha='center', va='center', fontsize=7.2, color=txt_col, alpha=0.85
        )

ax.set_xticks(np.arange(len(n_cols_order)) + 0.5)
ax.set_xticklabels([f"N = {n}" for n in n_cols_order], fontsize=10, fontweight='bold', color='#1F4E78')
ax.xaxis.tick_top()

ax.set_yticks(np.arange(len(row_order)) + 0.5)
ax.set_yticklabels([f"{wl} ({pay})" for wl, pay in row_order], fontsize=9.5, fontweight='bold', color='#222222')

ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)

total = count_par + count_tie
patch_par = mpatches.Patch(
    facecolor=color_par, edgecolor=border_par,
    label=f'PARALLEL Superior (Disjoint 99.9% CIs — {count_par}/{total} scenarios)'
)
patch_tie = mpatches.Patch(
    facecolor=color_tie, edgecolor=border_tie,
    label=f'Statistical Tie (Overlapping 99.9% CIs — {count_tie}/{total} scenarios)'
)
ax.legend(
    handles=[patch_par, patch_tie],
    loc='upper center', bbox_to_anchor=(0.5, -0.04),
    ncol=2, frameon=False, fontsize=9.5
)

plt.title(
    "Decision Matrix: Speedup (PARALLEL vs. VIRTUAL) and Statistical Equivalence",
    fontsize=12.5, fontweight='bold', color='#1F4E78', pad=26
)

plt.tight_layout()
nome_matriz = RESULTS_DIR / 'decision_matrix_equivalence.png'
plt.savefig(nome_matriz, dpi=300, bbox_inches='tight')
plt.close(fig)
print(f"Generated: {nome_matriz}")