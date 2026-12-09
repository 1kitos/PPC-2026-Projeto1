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

# 1. Load from 'results/raw'
dados1 = carregar_json_parcial(RESULTS_DIR / 'raw/results-final.json')
dados2 = carregar_json_parcial(RESULTS_DIR / 'raw/results-parte2.json')
todos_dados = dados1 + dados2

# Save clean JSON inside 'results'
with open(RESULTS_DIR / 'resultados_limpos.json', 'w', encoding='utf-8') as f:
    json.dump(todos_dados, f, indent=2)

# 2. Extract metrics into DataFrame
linhas = []
for item in todos_dados:
    params = item.get('params', {})
    metric = item.get('primaryMetric', {})
    linhas.append({
        'benchmark': item.get('benchmark', '').split('.')[-1],
        'numberOfItems': int(params.get('numberOfItems', 0)),
        'payloadClass': params.get('payloadClass'),
        'strategyType': params.get('strategyType'),
        'workloadType': params.get('workloadType'),
        'score_ms': metric.get('score', np.nan),
        'error_ms': metric.get('scoreError', np.nan)
    })

df = pd.DataFrame(linhas)
df = df.drop_duplicates(subset=['numberOfItems', 'payloadClass', 'strategyType', 'workloadType'])

# Remove empty (List.of()) DISK_HASHING executions for MEDIUM and LARGE
df = df[~((df['workloadType'] == 'DISK_HASHING') & (df['payloadClass'] != 'SMALL'))]
df = df.sort_values(by=['workloadType', 'payloadClass', 'numberOfItems', 'strategyType'])

# Save clean CSV inside 'results'
df.to_csv(RESULTS_DIR / 'resultados_jmh.csv', index=False)
print(f"Total valid unique records: {len(df)}")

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

def formatar_rotulos_speedup(ax, fontsize=8.5, padding=3):
    """Adds 'Xx' speedup labels above bars, omitting missing values."""
    for container in ax.containers:
        if hasattr(container, 'datavalues'):
            labels = [
                f"{v:.2f}x" if (pd.notna(v) and v > 0) else ''
                for v in container.datavalues
            ]
            ax.bar_label(container, labels=labels, padding=padding, fontsize=fontsize, rotation=90)

colors = ['#1f77b4', '#ff7f0e']  # PARALLEL (blue), VIRTUAL (orange)

# ==============================================================================
# 4A. SPEEDUP BAR CHART FOR DISK_HASHING (Disk I/O)
# ==============================================================================
df_disk = df_spd[df_spd['workloadType'] == 'DISK_HASHING']

if not df_disk.empty:
    fig, ax = plt.subplots(figsize=(10, 5.6))
    
    pivot_spd = df_disk.pivot_table(index='numberOfItems', columns='strategyType', values='speedup')
    pivot_err = df_disk.pivot_table(index='numberOfItems', columns='strategyType', values='speedup_err').fillna(0)
    
    pivot_spd.plot(
        kind='bar',
        yerr=pivot_err,
        capsize=4,
        ax=ax,
        rot=0,
        width=0.72,
        color=colors,
        edgecolor='black',
        linewidth=0.6
    )
    
    ax.axhline(1.0, color='red', linestyle='-.', linewidth=1.2, label='Break-even (1.0x)')
    ax.axhline(4.0, color='gray', linestyle=':', linewidth=1.2, label='Physical Cores (4.0x)')
    
    # Calculate Y limit including error bars + headroom for vertical text labels
    topo_y = (pivot_spd + pivot_err).max().max()
    ax.set_ylim(0, max(topo_y * 1.22, 5.5))
    
    ax.set_title('Speedup over Sequential: DISK_HASHING (Disk I/O)', fontsize=13, fontweight='bold', pad=32)
    ax.set_ylabel('Speedup (T_seq / T_strat) — Higher is better', fontsize=11)
    ax.set_xlabel('Number of Files / Items (N)', fontsize=11)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.11), ncol=4, frameon=True, fontsize=9)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    formatar_rotulos_speedup(ax, fontsize=9, padding=4)

    plt.tight_layout()
    nome_disk = RESULTS_DIR / 'grafico_speedup_disk.png'
    plt.savefig(nome_disk, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_disk}")

# ==============================================================================
# 4B. SPEEDUP BAR CHARTS BY PAYLOAD CLASS (SMALL, MEDIUM, LARGE) — 1x3 LAYOUT
# ==============================================================================
df_mem = df_spd[df_spd['workloadType'] != 'DISK_HASHING']

for payload in df_mem['payloadClass'].dropna().unique():
    df_sub = df_mem[df_mem['payloadClass'] == payload]
    workloads = sorted(df_sub['workloadType'].dropna().unique())
    
    n_wl = len(workloads)
    cols = 3
    rows = math.ceil(n_wl / cols)
    
    fig, axes = plt.subplots(rows, cols, figsize=(17, 5.2 * rows))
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
            color=colors,
            edgecolor='black',
            linewidth=0.5
        )
        
        ax.axhline(1.0, color='red', linestyle='-.', linewidth=1.1, label='Break-even (1.0x)')
        ax.axhline(4.0, color='gray', linestyle=':', linewidth=1.1, label='Physical Cores (4.0x)')
        
        # Calculate Y limit including error bars + headroom for vertical text labels
        topo_y = (pivot_spd + pivot_err).max().max()
        ax.set_ylim(0, max(topo_y * 1.24, 5.2))
        
        ax.set_title(f'Speedup: {wl} | Payload: {payload}', fontsize=12, fontweight='bold', pad=28)
        ax.set_ylabel('Speedup (x) — Higher is better', fontsize=10)
        ax.set_xlabel('Number of Items (N)', fontsize=10)
        ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=True, fontsize=8)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

        formatar_rotulos_speedup(ax, fontsize=8.5, padding=3)

    for j in range(idx + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    nome_img = RESULTS_DIR / f'grafico_speedup_{payload.lower()}.png'
    plt.savefig(nome_img, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated: {nome_img}")