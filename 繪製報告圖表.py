import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os 

font_path = '/app/msjh.ttc'
if os.path.exists(font_path):
    fm.fontManager.addfont(font_path)
    prop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.sans-serif'] = [prop.get_name()]
else:
    plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ==============================================================================
# 0. 讀取實證分析總表與設定「森林綠 × 溫暖米色」視覺色票
# ==============================================================================
excel_path = '實證分析總表與結果.xlsx'
df_paired = pd.read_excel(excel_path, sheet_name='10家配對樣本明細')
df_panel  = pd.read_excel(excel_path, sheet_name='全市場Panel清洗總表')

BG_BEIGE     = '#F7F3EA'  # 溫暖米色畫布底色
CARD_BEIGE   = '#EFE8D8'  # 淺米色區塊強調底色
DARK_GREEN   = '#1E4D3B'  # 深森林綠 (前標組 / 受碳費管制組)
SAGE_GREEN   = '#6B9080'  # 鼠尾草綠 (象限基準線 / 框線)
WARM_SAND    = '#C8A97E'  # 暖沙米棕 (後標組 / 對照組)
ALERT_TERRA  = '#B85D3B'  # 赭紅棕 (漂綠警示與政策衝擊標註)
TEXT_DARK    = '#22332B'  # 深墨綠文字
GRID_LINE    = '#D9D0BE'  # 柔和米灰網格線

# ==============================================================================
# 圖 1：20家前標 vs. 後標企業「環境評分 vs. 實質碳排強度」四象限漂綠散佈圖
# ==============================================================================
top10_ids = [1101, 1102, 2002, 2006, 2303, 2308, 2330, 2409, 3481, 3711]
df_paired['group'] = np.where(df_paired['stock_id'].isin(top10_ids), '前標組 (Top 10)', '後標組 (Bot 10)')

firm_avg = df_paired.groupby(['stock_id', '名稱_x', 'group'], as_index=False).agg({
    '環境構面分數': 'mean',
    'carbon_intensity': 'mean',
    'rel_exp_intensity': 'mean',
    'greenwash_index': 'mean'
})

fig, ax = plt.subplots(figsize=(11, 7.2), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax.set_facecolor('#FCFBF7')

x_mid = firm_avg['環境構面分數'].median()
y_mid = firm_avg['carbon_intensity'].median()

# 右上象限（高評分、高碳排）鋪設暖米色底強調
ax.axvspan(x_mid, 96, ymin=0.46, ymax=1.0, color=CARD_BEIGE, alpha=0.85, zorder=0)
ax.axvline(x_mid, color=SAGE_GREEN, linestyle='--', linewidth=1.3, alpha=0.8, zorder=1)
ax.axhline(y_mid, color=SAGE_GREEN, linestyle='--', linewidth=1.3, alpha=0.8, zorder=1)

for grp, color, marker in [('前標組 (Top 10)', DARK_GREEN, 'o'), ('後標組 (Bot 10)', WARM_SAND, 's')]:
    sub = firm_avg[firm_avg['group'] == grp]
    sizes = 90 + sub['rel_exp_intensity'] * 6.0
    ax.scatter(
        sub['環境構面分數'], sub['carbon_intensity'],
        s=sizes, c=color, marker=marker, alpha=0.88,
        edgecolors=TEXT_DARK, linewidth=1.2, label=grp, zorder=3
    )

# 微調各家企業標籤座標避免重疊
offsets = {
    '台泥': (10, -8), '亞泥': (10, -6), '中鋼': (8, -4), '東和鋼鐵': (10, 6),
    '聯電': (-58, 12), '金像電': (10, -10), '台達電': (-54, 14), '台積電': (8, -6),
    '友達': (-48, 8), '群創': (-42, 6), '日月光投控': (-68, 10), '華通': (-42, 6),
    '大立光': (-48, 6), '台表科': (-46, 6), '矽力*-KY': (8, -12), '燁輝': (-50, 8),
    '春源': (8, -6), '環泥': (8, -10), '台苯': (8, -4), '京鼎': (10, 8),
}

for _, row in firm_avg.iterrows():
    name = row['名稱_x']
    dx, dy = offsets.get(name, (6, 4))
    is_alert = name in ['台泥', '亞泥', '聯電']
    ax.annotate(
        f"{name} ({row['rel_exp_intensity']:.1f})",
        xy=(row['環境構面分數'], row['carbon_intensity']),
        xytext=(dx, dy), textcoords='offset points',
        fontsize=8.5, fontweight='bold' if is_alert else 'normal',
        color=ALERT_TERRA if is_alert else TEXT_DARK,
        arrowprops=dict(arrowstyle='-', color=GRID_LINE, lw=0.7) if abs(dx) > 25 or abs(dy) > 10 else None,
        zorder=4
    )

ax.text(94.5, 290, '【高評分・高碳排】\n言行落差警示區\n(如台泥指數 +4.28)',
        fontsize=9.5, fontweight='bold', color=ALERT_TERRA, ha='right', va='top',
        bbox=dict(boxstyle='round,pad=0.4', facecolor=BG_BEIGE, edgecolor=ALERT_TERRA, alpha=0.92))

ax.text(94.5, 1.35, '【高評分・低碳排】\n實質綠色減碳標竿區\n(如台達電、台積電)',
        fontsize=9.5, fontweight='bold', color=DARK_GREEN, ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.4', facecolor=BG_BEIGE, edgecolor=DARK_GREEN, alpha=0.92))

ax.set_yscale('symlog', linthresh=10)
ax.set_ylim(-0.6, 450)
ax.set_xlim(42, 96)
ax.set_yticks([0, 2, 5, 10, 20, 50, 100, 300])
ax.set_yticklabels(['0', '2', '5', '10', '20', '50', '100', '300'])

ax.set_title('圖 1：前標與後標製造業「環境評分 vs. 實質碳排強度」四象限分佈圖\n（括號內為關係人支出強度，氣泡大小等比例縮放，2019–2024 年均值）',
             fontsize=12.5, fontweight='bold', color=TEXT_DARK, pad=14)
ax.set_xlabel('TESG 環境構面分數（分）', fontsize=11, fontweight='bold', color=TEXT_DARK)
ax.set_ylabel('實質碳排強度（公噸 CO2e / 百萬元營收，對數刻度）', fontsize=11, fontweight='bold', color=TEXT_DARK)
ax.grid(True, linestyle=':', color=GRID_LINE, alpha=0.8)
ax.legend(loc='upper left', frameon=True, facecolor=BG_BEIGE, edgecolor=SAGE_GREEN, fontsize=9.5,
          title='樣本分組（氣泡愈大＝關係人支出愈高）', title_fontsize=9)

plt.tight_layout()
plt.savefig('圖1_前標後標四象限環境評分與實質碳排散佈圖.png', dpi=300, facecolor=BG_BEIGE)
plt.close()

# ==============================================================================
# 圖三：製造業 2.5 萬噸碳費門檻 DID 趨勢對比圖 (2019-2024)
# ==============================================================================
mfg_codes = ['M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20', 'M21', 'M22',
             'M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']
df_panel['tse_str'] = df_panel['TSE產業別(統計時)'].fillna('').astype(str).str.strip()
mfg_df = df_panel[df_panel['tse_str'].str.startswith(tuple(mfg_codes))].copy()

q01, q99 = mfg_df['carbon_intensity'].quantile([0.01, 0.99])
mfg_df['carbon_intensity_w'] = mfg_df['carbon_intensity'].clip(q01, q99)

valid_c = mfg_df.dropna(subset=['E_碳排放_總量(噸CO2當量)', 'carbon_intensity_w']).copy()
valid_c['policy_group'] = np.where(
    valid_c['E_碳排放_總量(噸CO2當量)'] >= 25000,
    r'受碳費管制製造業 (年排碳 $\geq$ 2.5萬噸)',
    '未達管制門檻製造業 (年排碳 < 2.5萬噸)'
)

trend = valid_c.groupby(['year', 'policy_group'], as_index=False)['carbon_intensity_w'].mean()

fig, ax = plt.subplots(figsize=(10, 5.8), dpi=300)
fig.patch.set_facecolor(BG_BEIGE)
ax.set_facecolor('#FCFBF7')

ax.axvspan(2021.5, 2024.3, color=CARD_BEIGE, alpha=0.85, zorder=0, label='碳費制度法制化衝擊期 (2022–2024)')
ax.axvline(2021.5, color=ALERT_TERRA, linestyle='--', linewidth=1.6, zorder=2)

for grp, color, marker in [
    (r'受碳費管制製造業 (年排碳 $\geq$ 2.5萬噸)', DARK_GREEN, 'o'),
    ('未達管制門檻製造業 (年排碳 < 2.5萬噸)', WARM_SAND, 's')
]:
    sub = trend[trend['policy_group'] == grp].sort_values('year')
    ax.plot(sub['year'], sub['carbon_intensity_w'], marker=marker, markersize=8,
            linewidth=2.8, color=color, label=grp, zorder=3)
    for _, r in sub.iterrows():
        offset_y = 8 if '受碳費' in grp else -15
        ax.annotate(f"{r['carbon_intensity_w']:.2f}",
                    xy=(r['year'], r['carbon_intensity_w']),
                    xytext=(0, offset_y), textcoords='offset points',
                    ha='center', fontsize=9, fontweight='bold', color=color)

ax.text(2021.6, 15.6, '2022 年《氣候變遷因應法》\n與 2.5 萬噸碳費門檻確立\n(DID 係數 = -1.021*, p = 0.045)',
        fontsize=9.5, fontweight='bold', color=ALERT_TERRA, va='top',
        bbox=dict(boxstyle='round,pad=0.4', facecolor=BG_BEIGE, edgecolor=ALERT_TERRA, alpha=0.92))

ax.set_xlim(2018.7, 2024.3)
ax.set_ylim(1.5, 16.5)
ax.set_xticks([2019, 2020, 2021, 2022, 2023, 2024])
ax.set_title('圖三：台灣製造業「環境部 2.5 萬噸碳費門檻」政策衝擊 DID 趨勢圖（2019–2024）',
             fontsize=12.5, fontweight='bold', color=TEXT_DARK, pad=14)
ax.set_xlabel('年度（Year）', fontsize=11, fontweight='bold', color=TEXT_DARK)
ax.set_ylabel('平均實質碳排強度（公噸 CO2e / 百萬元營收）', fontsize=11, fontweight='bold', color=TEXT_DARK)
ax.grid(True, linestyle=':', color=GRID_LINE, alpha=0.8)
ax.legend(loc='center left', frameon=True, facecolor=BG_BEIGE, edgecolor=SAGE_GREEN, fontsize=9.5)

plt.tight_layout()
plt.savefig('圖三_製造業碳費門檻DID趨勢圖.png', dpi=300, facecolor=BG_BEIGE)
plt.close()
print("圖表已成功匯出！")