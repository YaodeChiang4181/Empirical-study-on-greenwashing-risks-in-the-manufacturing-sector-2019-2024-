import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
import statsmodels.formula.api as smf

# 1. 讀取現有實證分析總表
excel_path = '實證分析總表與結果.xlsx'
df_paired = pd.read_excel(excel_path, sheet_name='10家配對樣本明細')

# 2. 區分前標組 (Top 10) 與後標組 (Bot 10)
top10_ids = [1101, 1102, 2002, 2006, 2303, 2308, 2330, 2409, 3481, 3711]
df_paired['group'] = np.where(df_paired['stock_id'].isin(top10_ids), '前標組(Top10)', '後標組(Bot10)')
df_paired['scope2_share'] = (
    df_paired['E_範疇2碳排放量(噸CO2當量)(高耗能)'] / df_paired['E_碳排放_總量(噸CO2當量)'].replace(0, np.nan)
)

def sig_stars(p):
    if p < 0.01:
        return '***'
    elif p < 0.05:
        return '**'
    elif p < 0.10:
        return '*'
    return ''

rows = []

# ==============================================================================
# Panel A：指標效度校準檢定 (N = 117)
# ==============================================================================
rows.append({
    '檢定項目與核心變數': '【Panel A：指標效度校準檢定 (N = 117)】',
    '前標組中位數 (平均數)': '',
    '後標組中位數 (平均數)': '',
    '檢定統計量': '',
    'p 值': ''
})

for score_col, label_base in [('環境構面分數', '環境構面分數'), ('TESG分數', 'TESG 綜合總分')]:
    sub = df_paired.dropna(subset=[score_col, 'cg_rank_num', 'is_green_tier']).copy()
    rho, p_rho = spearmanr(sub[score_col], sub['cg_rank_num'])
    logit_m = smf.logit(f'is_green_tier ~ {score_col}', data=sub).fit(disp=False)
    beta = logit_m.params[score_col]
    z_val = logit_m.tvalues[score_col]
    p_logit = logit_m.pvalues[score_col]

    rows.append({
        '檢定項目與核心變數': f'{label_base} vs. 治理評鑑級距 (Spearman ρ)',
        '前標組中位數 (平均數)': '—',
        '後標組中位數 (平均數)': '—',
        '檢定統計量': f'ρ = {rho:.4f}{sig_stars(p_rho)}',
        'p 值': f'{p_rho:.4f}'
    })
    rows.append({
        '檢定項目與核心變數': f'{label_base}對跨入前 20% 之 Logit 邊際斜率 (Pseudo R²={logit_m.prsquared:.4f})',
        '前標組中位數 (平均數)': '—',
        '後標組中位數 (平均數)': '—',
        '檢定統計量': f'β = {beta:.4f}{sig_stars(p_logit)} (z={z_val:.3f})',
        'p 值': f'{p_logit:.4f}'
    })

# ==============================================================================
# Panel B：前標組 vs. 後標組 無母數差異檢定 (Mann-Whitney U Test)
# ==============================================================================
rows.append({
    '檢定項目與核心變數': '【Panel B：前標組 vs. 後標組 無母數差異檢定】',
    '前標組中位數 (平均數)': '',
    '後標組中位數 (平均數)': '',
    '檢定統計量': '',
    'p 值': ''
})

top_g = df_paired[df_paired['group'] == '前標組(Top10)']
bot_g = df_paired[df_paired['group'] == '後標組(Bot10)']

metrics = [
    ('TESG分數', 'TESG 綜合總分'),
    ('環境構面分數', '環境構面分數 (E-Score)'),
    ('rel_exp_intensity', '關係人支出強度 (每萬元營收)'),
    ('carbon_intensity', '碳排強度 (公噸 CO2e / 百萬元營收)'),
    ('scope2_share', '範疇二用電碳排佔比 (Scope 2 Share)'),
    ('greenwash_index', '言行落差漂綠指數 (Greenwash Index)')
]

for col, label in metrics:
    s1 = top_g[col].dropna()
    s2 = bot_g[col].dropna()
    u_stat, p_u = mannwhitneyu(s1, s2, alternative='two-sided')
    rows.append({
        '檢定項目與核心變數': label,
        '前標組中位數 (平均數)': f'{s1.median():.3f} ({s1.mean():.3f})',
        '後標組中位數 (平均數)': f'{s2.median():.3f} ({s2.mean():.3f})',
        '檢定統計量': f'U = {u_stat:.1f}{sig_stars(p_u)}',
        'p 值': f'{p_u:.4f}'
    })

table1_df = pd.DataFrame(rows)

# 3. 輸出至終端機預覽，並儲存為乾淨的 Excel 表格供直接貼入 Word
print(table1_df.to_string(index=False))
table1_df.to_excel('表3_指標校準與組間差異檢定表.xlsx', index=False)
print("\n已成功匯出「表3_指標校準與組間差異檢定表.xlsx」！")