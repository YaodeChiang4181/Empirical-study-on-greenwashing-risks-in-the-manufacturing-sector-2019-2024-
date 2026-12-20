import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ==============================================================================
# 0. 中文字型與視覺色票設定 (森林綠 × 溫暖米色)
# ==============================================================================
font_path = '/app/msjh.ttc'
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = [prop.get_name()]
else:
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BG_BEIGE   = '#F7F3EA'  # 溫暖米色畫布底色
HEADER_BG  = '#1E4D3B'  # 深森林綠表頭
SUBHDR_BG  = '#E6DEC8'  # 淺沙米色分組列
ROW_ALT    = '#FCFBF7'  # 象牙白交替列
TEXT_DARK  = '#22332B'  # 深墨綠文字
ALERT_TEXT = '#B85D3B'  # 赭紅棕顯著係數強調

# 讀取實證分析總表
excel_path = '實證分析總表與結果.xlsx'
df_paired = pd.read_excel(excel_path, sheet_name='10家配對樣本明細')
df_panel  = pd.read_excel(excel_path, sheet_name='全市場Panel清洗總表')

def sig_stars(p):
    if p < 0.01: return '***'
    elif p < 0.05: return '**'
    elif p < 0.10: return '*'
    return ''

# ==============================================================================
# 1. 建構並繪製「表三：指標校準與組間無母數檢定三線表」
# ==============================================================================
top10_ids = [1101, 1102, 2002, 2006, 2303, 2308, 2330, 2409, 3481, 3711]
df_paired['group'] = np.where(df_paired['stock_id'].isin(top10_ids), '前標組(Top10)', '後標組(Bot10)')
df_paired['scope2_share'] = df_paired['E_範疇2碳排放量(噸CO2當量)(高耗能)'] / df_paired['E_碳排放_總量(噸CO2當量)'].replace(0, np.nan)

t1_rows = [['Panel A：指標效度校準檢定 (N = 117)', '', '', '', '']]
for score_col, label_base in [('環境構面分數', '環境構面分數'), ('TESG分數', 'TESG 綜合總分')]:
    sub = df_paired.dropna(subset=[score_col, 'cg_rank_num', 'is_green_tier']).copy()
    rho, p_rho = spearmanr(sub[score_col], sub['cg_rank_num'])
    logit_m = smf.logit(f'is_green_tier ~ {score_col}', data=sub).fit(disp=False)
    beta = logit_m.params[score_col]
    z_val = logit_m.tvalues[score_col]
    p_logit = logit_m.pvalues[score_col]
    t1_rows.append([f'{label_base} vs. 治理評鑑級距 (Spearman ρ)', '—', '—', f'ρ = {rho:.4f}{sig_stars(p_rho)}', f'{p_rho:.4f}'])
    t1_rows.append([f'{label_base} Logit 邊際斜率 (Pseudo R²={logit_m.prsquared:.4f})', '—', '—', f'β = {beta:.4f}{sig_stars(p_logit)} (z={z_val:.2f})', f'{p_logit:.4f}'])

t1_rows.append(['Panel B：前標組 vs. 後標組 無母數檢定 (Mann-Whitney U)', '', '', '', ''])
top_g = df_paired[df_paired['group'] == '前標組(Top10)']
bot_g = df_paired[df_paired['group'] == '後標組(Bot10)']
for col, label in [
    ('TESG分數', 'TESG 綜合總分'),
    ('環境構面分數', '環境構面分數 (E-Score)'),
    ('rel_exp_intensity', '關係人支出強度 (元/每萬元營收)'),
    ('carbon_intensity', '碳排強度 (公噸 CO2e/百萬元營收)'),
    ('scope2_share', '範疇二用電碳排佔比 (Scope 2 Share)'),
    ('greenwash_index', '言行落差漂綠指數 (Greenwash Index)')
]:
    s1 = top_g[col].dropna()
    s2 = bot_g[col].dropna()
    u_stat, p_u = mannwhitneyu(s1, s2, alternative='two-sided')
    t1_rows.append([label, f'{s1.median():.3f} ({s1.mean():.3f})', f'{s2.median():.3f} ({s2.mean():.3f})', f'U = {u_stat:.1f}{sig_stars(p_u)}', f'{p_u:.4f}'])

fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax.axis('off')

col_labels = ['檢定項目與核心變數', '前標組 (Top 10)\n中位數 (平均數)', '後標組 (Bot 10)\n中位數 (平均數)', '檢定統計量', 'p 值']
table = ax.table(cellText=t1_rows, colLabels=col_labels, colWidths=[0.40, 0.18, 0.18, 0.16, 0.08], loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9.5)
table.scale(1, 1.65)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor('none')
    if row == 0:
        cell.set_facecolor(HEADER_BG)
        cell.get_text().set_color('#FFFFFF')
        cell.get_text().set_weight('bold')
    elif row in [1, 6]:
        cell.set_facecolor(SUBHDR_BG)
        cell.get_text().set_color(HEADER_BG)
        cell.get_text().set_weight('bold')
        if col == 0: cell.get_text().set_ha('left')
    else:
        cell.set_facecolor(ROW_ALT if row % 2 == 0 else BG_BEIGE)
        cell.get_text().set_color(TEXT_DARK)
        if col == 0: cell.get_text().set_ha('left')
        if col == 3 and '***' in cell.get_text().get_text():
            cell.get_text().set_weight('bold')
            cell.get_text().set_color(HEADER_BG)

plt.title('表三：指標收斂效度校準與前標、後標極端組無母數差異檢定表', fontsize=13, fontweight='bold', color=TEXT_DARK, pad=12)
plt.figtext(0.02, 0.02, '註：*** 代表在 1% 水準下具統計顯著性；Panel A 之 Logit 模型為以環境構面分數與 TESG 總分預測跨入官方公司治理評鑑前 20% 之二元迴歸。', fontsize=8.5, color=TEXT_DARK)
plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.savefig('表三_三線表圖片.png', dpi=300, facecolor=BG_BEIGE)
plt.close()

# ==============================================================================
# 2. 建構並繪製「表四：雙向固定效果與碳費 DID 迴歸三線表」
# ==============================================================================
mfg_codes  = ['M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20', 'M21', 'M22',
              'M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']
df_panel['tse_str'] = df_panel['TSE產業別(統計時)'].fillna('').astype(str).str.strip()
mfg_df = df_panel[df_panel['tse_str'].str.startswith(tuple(mfg_codes))].copy()

for col in ['rel_exp_intensity', 'carbon_intensity', 'rd_intensity', '營業資產報酬率', '負債比率']:
    q01, q99 = mfg_df[col].quantile([0.01, 0.99])
    mfg_df[col + '_w'] = mfg_df[col].clip(q01, q99)

mfg_df = mfg_df.sort_values(['stock_id', 'year'])
mfg_df['lag_is_green_tier'] = mfg_df.groupby('stock_id')['is_green_tier'].shift(1)
mfg_df['treat_carbon_fee'] = (mfg_df['E_碳排放_總量(噸CO2當量)'] >= 25000).astype(float)
mfg_df.loc[mfg_df['E_碳排放_總量(噸CO2當量)'].isna(), 'treat_carbon_fee'] = np.nan
mfg_df['post_2022'] = (mfg_df['year'] >= 2022).astype(int)
mfg_df['did_carbon'] = mfg_df['treat_carbon_fee'] * mfg_df['post_2022']
mfg_df['green_x_did'] = mfg_df['lag_is_green_tier'] * mfg_df['did_carbon']

non_fin = df_panel[~df_panel['tse_str'].str.contains('金融|證券', na=False)].copy()
for c in ['rel_exp_intensity', '營業資產報酬率', '負債比率', 'rd_intensity']:
    a, b = non_fin[c].quantile([0.01, 0.99])
    non_fin[c+'_w'] = non_fin[c].clip(a, b)

def run_twfe(df_in, y_col, x_cols):
    sub = df_in[['stock_id', 'year', y_col] + x_cols].dropna().copy()
    vc = sub['stock_id'].value_counts()
    sub = sub[sub['stock_id'].isin(vc[vc > 1].index)].copy()
    dm = sub[[y_col] + x_cols].astype(float).copy()
    for _ in range(25):
        dm = dm - dm.groupby(sub['stock_id']).transform('mean')
        dm = dm - dm.groupby(sub['year']).transform('mean')
    res = smf.ols(f"{y_col} ~ {' + '.join(x_cols)} - 1", data=dm).fit(cov_type='cluster', cov_kwds={'groups': sub['stock_id']})
    r2_w = 1 - (res.resid**2).sum() / (dm[y_col]**2).sum()
    return res, len(sub), sub['stock_id'].nunique(), r2_w

m1, n1, e1, r2_1 = run_twfe(non_fin, 'rel_exp_intensity_w', ['lag_is_green_tier', 'ln_size', '營業資產報酬率_w', '負債比率_w', 'rd_intensity_w', 'env_neg_news'])
m2, n2, e2, r2_2 = run_twfe(mfg_df, 'rel_exp_intensity_w', ['lag_is_green_tier', 'ln_size', '營業資產報酬率_w', '負債比率_w', 'rd_intensity_w', 'env_neg_news'])
m3, n3, e3, r2_3 = run_twfe(mfg_df, 'rel_exp_intensity_w', ['lag_is_green_tier', 'treat_carbon_fee', 'did_carbon', 'green_x_did', 'ln_size', '營業資產報酬率_w', '負債比率_w', 'rd_intensity_w', 'env_neg_news'])
m4, n4, e4, r2_4 = run_twfe(mfg_df, 'carbon_intensity_w', ['lag_is_green_tier', 'treat_carbon_fee', 'did_carbon', 'green_x_did', 'ln_size', '營業資產報酬率_w', '負債比率_w', 'rd_intensity_w', 'env_neg_news'])

def fmt_coef(m, param):
    if param not in m.params.index: return '—'
    c, se, p = m.params[param], m.bse[param], m.pvalues[param]
    return f"{c:.4f}{sig_stars(p)}\n({se:.4f})"

t2_rows = [
    ['前一期綠色等級 (GreenTier t-1)', fmt_coef(m1, 'lag_is_green_tier'), fmt_coef(m2, 'lag_is_green_tier'), fmt_coef(m3, 'lag_is_green_tier'), fmt_coef(m4, 'lag_is_green_tier')],
    ['碳費管制門檻 (達 2.5萬噸)', '—', '—', fmt_coef(m3, 'treat_carbon_fee'), fmt_coef(m4, 'treat_carbon_fee')],
    ['碳費政策衝擊 (DID_Carbon)', '—', '—', fmt_coef(m3, 'did_carbon'), fmt_coef(m4, 'did_carbon')],
    ['綠色等級 × 碳費衝擊 (Green × DID)', '—', '—', fmt_coef(m3, 'green_x_did'), fmt_coef(m4, 'green_x_did')],
    ['獲利能力 (ROA)', fmt_coef(m1, '營業資產報酬率_w'), fmt_coef(m2, '營業資產報酬率_w'), fmt_coef(m3, '營業資產報酬率_w'), fmt_coef(m4, '營業資產報酬率_w')],
    ['研發費用率 (RD Intensity)', fmt_coef(m1, 'rd_intensity_w'), fmt_coef(m2, 'rd_intensity_w'), fmt_coef(m3, 'rd_intensity_w'), fmt_coef(m4, 'rd_intensity_w')],
    ['其他財務與負面新聞控制變數', '已控制', '已控制', '已控制', '已控制'],
    ['公司與年度雙向固定效果', '是', '是', '是', '是'],
    ['觀察值 (N) / 企業家數', f'{n1:,} / {e1:,}', f'{n2:,} / {e2:,}', f'{n3:,} / {e3:,}', f'{n4:,} / {e4:,}'],
    ['組內決定係數 (Within R²)', f'{r2_1:.4f}', f'{r2_2:.4f}', f'{r2_3:.4f}', f'{r2_4:.4f}']
]

fig, ax = plt.subplots(figsize=(11.5, 7.2), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax.axis('off')

col_labels2 = ['解釋變數', '模型 (1) 全市場基準\n關係人支出強度', '模型 (2) 製造業基準\n關係人支出強度', '模型 (3) 製造業碳費 DID\n關係人支出強度', '模型 (4) 製造業碳費 DID\n實質碳排強度']
table2 = ax.table(cellText=t2_rows, colLabels=col_labels2, colWidths=[0.32, 0.17, 0.17, 0.17, 0.17], loc='center', cellLoc='center')
table2.auto_set_font_size(False)
table2.set_fontsize(9.2)
table2.scale(1, 2.05)

for (row, col), cell in table2.get_celld().items():
    cell.set_edgecolor('none')
    if row == 0:
        cell.set_facecolor(HEADER_BG)
        cell.get_text().set_color('#FFFFFF')
        cell.get_text().set_weight('bold')
    elif row >= 7:
        cell.set_facecolor(SUBHDR_BG if row == 7 else BG_BEIGE)
        cell.get_text().set_color(TEXT_DARK)
        if col == 0:
            cell.get_text().set_ha('left')
            cell.get_text().set_weight('bold')
    else:
        cell.set_facecolor(ROW_ALT if row % 2 == 1 else BG_BEIGE)
        cell.get_text().set_color(TEXT_DARK)
        if col == 0: cell.get_text().set_ha('left')
        if '*' in cell.get_text().get_text() and col > 0:
            cell.get_text().set_weight('bold')
            cell.get_text().set_color(ALERT_TEXT)

plt.title('表四：雙向固定效果（TWFE）與碳費政策衝擊（DID）實證迴歸結果表', fontsize=13, fontweight='bold', color=TEXT_DARK, pad=12)
plt.figtext(0.02, 0.02, '註：括號內為企業層級群聚穩健標準誤（Clustered SE）；連續變數皆經 1%/99% 縮尾處理。***、**、* 分別代表 1%、5%、10% 顯著水準。', fontsize=8.5, color=TEXT_DARK)
plt.tight_layout(rect=[0, 0.04, 1, 0.96])
plt.savefig('表四_迴歸三線表圖片.png', dpi=300, facecolor=BG_BEIGE)
plt.close()
print("表三與表四圖片已全部匯出完成！")