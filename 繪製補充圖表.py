import os
import pandas as pd
import numpy as np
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

BG_BEIGE     = '#F7F3EA'  # 溫暖米色畫布底色
CARD_BEIGE   = '#EFE8D8'  # 淺米色區塊強調底色
DARK_GREEN   = '#1E4D3B'  # 深森林綠 (主要數據 / 顯著指標)
SAGE_GREEN   = '#6B9080'  # 鼠尾草綠 (輔助類別 / 參考線)
WARM_SAND    = '#C8A97E'  # 暖沙米棕 (次要類別 / 對照組)
ALERT_TERRA  = '#B85D3B'  # 赭紅棕 (警示 / 關鍵轉折 / 顯著負向)
TEXT_DARK    = '#22332B'  # 深墨綠文字
GRID_LINE    = '#D9D0BE'  # 柔和米灰網格線

# 讀取實證分析總表
excel_path = '實證分析總表與結果.xlsx'
df_panel = pd.read_excel(excel_path, sheet_name='全市場Panel清洗總表')

# 前處理：鎖定製造業子樣本與雙向固定效果變數
mfg_codes = ['M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20', 'M21', 'M22',
             'M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']
tech_codes = ['M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']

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

# ==============================================================================
# 圖二：迴歸係數與 95% 信賴區間森林圖 (Coefficient Plot，對應表四 模型 4)
# ==============================================================================
x_cols = ['lag_is_green_tier', 'did_carbon', 'green_x_did', '營業資產報酬率_w', 'rd_intensity_w']
all_x  = ['lag_is_green_tier', 'treat_carbon_fee', 'did_carbon', 'green_x_did',
          'ln_size', '營業資產報酬率_w', '負債比率_w', 'rd_intensity_w', 'env_neg_news']

sub = mfg_df[['stock_id', 'year', 'carbon_intensity_w'] + all_x].dropna().copy()
vc = sub['stock_id'].value_counts()
sub = sub[sub['stock_id'].isin(vc[vc > 1].index)].copy()

dm = sub[['carbon_intensity_w'] + all_x].astype(float).copy()
for _ in range(25):
    dm = dm - dm.groupby(sub['stock_id']).transform('mean')
    dm = dm - dm.groupby(sub['year']).transform('mean')

m4 = smf.ols(f"carbon_intensity_w ~ {' + '.join(all_x)} - 1", data=dm).fit(
    cov_type='cluster', cov_kwds={'groups': sub['stock_id']}
)

# 整理森林圖繪製資料
label_map = {
    'lag_is_green_tier': '前一期綠色等級\n(GreenTier t-1)',
    'did_carbon': '碳費政策衝擊\n(DID_Carbon)',
    'green_x_did': '綠色等級 × 碳費衝擊\n(Green × DID)',
    '營業資產報酬率_w': '獲利能力\n(ROA)',
    'rd_intensity_w': '研發費用率\n(RD Intensity)'
}

plot_vars = ['rd_intensity_w', '營業資產報酬率_w', 'green_x_did', 'did_carbon', 'lag_is_green_tier']
coefs = [m4.params[v] for v in plot_vars]
ci_low = [m4.conf_int().loc[v, 0] for v in plot_vars]
ci_high = [m4.conf_int().loc[v, 1] for v in plot_vars]
pvals = [m4.pvalues[v] for v in plot_vars]
labels = [label_map[v] for v in plot_vars]

fig, ax = plt.subplots(figsize=(10, 5.8), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax.set_facecolor('#FCFBF7')

# 垂直零軸參考線（判斷顯著性）
ax.axvline(0, color=TEXT_DARK, linestyle='--', linewidth=1.4, alpha=0.85, zorder=1)

y_pos = np.arange(len(plot_vars))
for i, (c, lo, hi, p) in enumerate(zip(coefs, ci_low, ci_high, pvals)):
    # 判斷顏色：顯著減排(赭紅棕)、跨越零軸不顯著(深森林綠)、顯著正相關(暖沙米棕)
    if p < 0.05 and c < 0:
        col = ALERT_TERRA
    elif p < 0.05 and c > 0:
        col = WARM_SAND
    else:
        col = DARK_GREEN
    ax.plot([lo, hi], [i, i], color=col, linewidth=3.0, zorder=2)
    ax.scatter(c, i, color=col, s=110, edgecolors=TEXT_DARK, linewidth=1.0, zorder=3)
    sig = '***' if p < 0.01 else ('**' if p < 0.05 else ('*' if p < 0.10 else ' (n.s.)'))
    ax.annotate(f"{c:+.4f}{sig}", xy=(hi if c >= 0 else lo, i),
                xytext=(8 if c >= 0 else -8, 0), textcoords='offset points',
                va='center', ha='left' if c >= 0 else 'right',
                fontsize=9.2, fontweight='bold', color=col)

ax.set_yticks(y_pos)
ax.set_yticklabels(labels, fontsize=10, fontweight='bold', color=TEXT_DARK)
ax.set_xlim(-2.45, 2.25)
ax.set_title('圖二：製造業碳排強度迴歸係數與 95% 信賴區間森林圖（表四 模型 4）\n（橫跨 0 軸代表統計不顯著，證實「綠色等級」與實質減碳脫鉤）',
             fontsize=12.5, fontweight='bold', color=TEXT_DARK, pad=14)
ax.set_xlabel('估計係數 β 與 95% 信賴區間（對數外單位營收碳排強度變動）', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
ax.grid(True, axis='x', linestyle=':', color=GRID_LINE, alpha=0.8)

plt.tight_layout()
plt.savefig('圖二_迴歸係數與信賴區間森林圖.png', dpi=300, facecolor=BG_BEIGE)
plt.close()

# ==============================================================================
# 圖 4：標竿個案「中鼎 (9933)」關係人費用 vs. 總碳排量雙軸時間序列圖
# ==============================================================================
ctci = df_panel[df_panel['名稱'].astype(str).str.contains('中鼎', na=False)].sort_values('year').copy()
years = ctci['year'].astype(int).values
rel_exp_m = (ctci['業外支出－關係人'].fillna(0) + ctci['營業費用－關係人'].fillna(0)) / 1000.0  # 轉為百萬元
total_co2 = ctci['E_碳排放_總量(噸CO2當量)'].values
grades = ctci['G_公司治理評鑑等級'].values

fig, ax1 = plt.subplots(figsize=(9.8, 5.6), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax1.set_facecolor('#FCFBF7')

# 左軸：長條圖（關係人費用，百萬元）
bars = ax1.bar(years, rel_exp_m, width=0.48, color=WARM_SAND, alpha=0.88,
               edgecolor=TEXT_DARK, linewidth=0.9, label='關係人營業費用（百萬元）', zorder=2)
ax1.set_ylabel('關係人營業費用（百萬元）', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
ax1.set_ylim(0, 22)

for b, val, g in zip(bars, rel_exp_m, grades):
    if val > 0:
        ax1.text(b.get_x() + b.get_width()/2, val + 0.5, f"{val:.0f}百萬\n({g})",
                 ha='center', va='bottom', fontsize=8.8, fontweight='bold', color=TEXT_DARK)
    else:
        ax1.text(b.get_x() + b.get_width()/2, 0.5, f"0\n({g})",
                 ha='center', va='bottom', fontsize=8.5, color=SAGE_GREEN)

# 右軸：折線圖（總碳排量，公噸 CO2e）
ax2 = ax1.twinx()
line = ax2.plot(years, total_co2, color=DARK_GREEN, marker='o', markersize=8.5,
                linewidth=2.8, label=r'總碳排量（公噸 CO$_2$e）', zorder=3)
ax2.set_ylabel(r'總碳排量（公噸 CO$_2$e）', fontsize=10.5, fontweight='bold', color=DARK_GREEN)
ax2.set_ylim(0, 23500)

for x, y in zip(years, total_co2):
    offset_y = 10 if x != 2024 else 12
    is_peak = (x == 2024)
    ax2.annotate(f"{y:,.0f}", xy=(x, y), xytext=(0, offset_y), textcoords='offset points',
                 ha='center', fontsize=9.2, fontweight='bold',
                 color=ALERT_TERRA if is_peak else DARK_GREEN)

ax1.set_xticks(years)
ax1.set_xlabel('年度（括號內為當年官方公司治理評鑑等級）', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
ax1.set_title('圖 4：標竿個案「中鼎 (9933)」關係人支出與實質總碳排雙軸趨勢（2019–2024）',
              fontsize=12.5, fontweight='bold', color=TEXT_DARK, pad=14)
ax1.grid(True, axis='y', linestyle=':', color=GRID_LINE, alpha=0.8)

# 合併雙軸圖例
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, loc='upper left', frameon=True, facecolor=BG_BEIGE, edgecolor=SAGE_GREEN, fontsize=9.5)

plt.tight_layout()
plt.savefig('圖4_中鼎9933關係人支出與碳排雙軸圖.png', dpi=300, facecolor=BG_BEIGE)
plt.close()

# ==============================================================================
# 圖 5：「科技製造業 vs. 傳統製造業」範疇一/二排放結構與碳排強度對比圖
# ==============================================================================
mfg_df['sector'] = np.where(mfg_df['tse_str'].str.startswith(tuple(tech_codes)), '科技製造業', '傳統製造業')
mfg_df['scope2_share'] = mfg_df['E_範疇2碳排放量(噸CO2當量)(高耗能)'] / mfg_df['E_碳排放_總量(噸CO2當量)'].replace(0, np.nan)
mfg_valid = mfg_df.dropna(subset=['scope2_share', 'carbon_intensity']).copy()

sector_stats = mfg_valid.groupby('sector', as_index=False).agg(
    s2_mean=('scope2_share', 'mean'),
    ci_med=('carbon_intensity', 'median')
)
sector_stats['s1_mean'] = 1 - sector_stats['s2_mean']
# 確保順序：科技製造業在左、傳統製造業在右
sector_stats = sector_stats.sort_values('sector', ascending=False)

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10.5, 5.2), dpi=300, gridspec_kw={'width_ratios': [1.2, 1]})
fig.patch.set_facecolor(BG_BEIGE)

# 左子圖：範疇一 vs. 範疇二 堆疊長條圖 (%)
ax_l.set_facecolor('#FCFBF7')
x_s = np.arange(len(sector_stats))
s1_pct = sector_stats['s1_mean'].values * 100
s2_pct = sector_stats['s2_mean'].values * 100

ax_l.bar(x_s, s2_pct, width=0.52, color=DARK_GREEN, label='範疇二（外購電力排放）', edgecolor=TEXT_DARK, linewidth=0.9)
ax_l.bar(x_s, s1_pct, width=0.52, bottom=s2_pct, color=WARM_SAND, label='範疇一（直接製程排放）', edgecolor=TEXT_DARK, linewidth=0.9)

for i, (p2, p1) in enumerate(zip(s2_pct, s1_pct)):
    ax_l.text(i, p2/2, f"{p2:.1f}%", ha='center', va='center', fontsize=11, fontweight='bold', color='#FFFFFF')
    if p1 >= 8:
        ax_l.text(i, p2 + p1/2, f"{p1:.1f}%", ha='center', va='center', fontsize=10, fontweight='bold', color=TEXT_DARK)

ax_l.set_xticks(x_s)
ax_l.set_xticklabels(sector_stats['sector'].values, fontsize=10.5, fontweight='bold', color=TEXT_DARK)
ax_l.set_ylim(0, 112)
ax_l.set_ylabel('碳排放結構佔比（%）', fontsize=10.5, fontweight='bold', color=TEXT_DARK)
ax_l.set_title('（A）範疇一與範疇二排放來源佔比', fontsize=11, fontweight='bold', color=TEXT_DARK, pad=8)
ax_l.legend(loc='upper center', ncol=2, frameon=True, facecolor=BG_BEIGE, edgecolor=SAGE_GREEN, fontsize=8.8)
ax_l.grid(True, axis='y', linestyle=':', color=GRID_LINE, alpha=0.8)