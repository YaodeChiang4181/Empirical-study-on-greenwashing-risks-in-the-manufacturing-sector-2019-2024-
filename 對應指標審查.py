import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy.stats import spearmanr, mannwhitneyu
from linearmodels.panel import PanelOLS

# ==============================================================================
# 第一階段函數：驗證代理分數與「已知外部綠色評級」的關聯性 (保留原始校準邏輯)
# ==============================================================================
def validate_proxy_validity(calibration_df, score_col='Total_Score', label=''):
    """
    calibration_df 需包含：
    - stock_id: 公司代碼
    - score_col: 代理分數 (如環境構面分數 或 TESG總分)
    - actual_rank_tier: 官方公司治理評鑑級距 (6=A+, 5=A, 4=B, 3=C, 2=C-, 1=D/D-)
    - actual_is_green: 是否進入官方前20%綠色領先群 (1=是, 0=否)
    """
    sub = calibration_df.dropna(subset=[score_col, 'actual_rank_tier', 'actual_is_green']).copy()
    rho, p_val_rho = spearmanr(sub[score_col], sub['actual_rank_tier'])
    logit_model = smf.logit(f'actual_is_green ~ {score_col}', data=sub).fit(disp=False)

    print(f"\n--- 第一階段效度校準：{label} (N = {len(sub)}) ---")
    print(f"Spearman 等級相關係數: {rho:.4f} (p-value = {p_val_rho:.4f})")
    print(f"Logit Pseudo R-squared (模型預測解釋力): {logit_model.prsquared:.4f}")
    print(logit_model.summary().tables[1])
    return rho, logit_model

# ==============================================================================
# 1. 讀取現有 TEJ Excel 檔案 (無需多抓任何新表)
# ==============================================================================
df_tesg_top = pd.read_excel('1_TESG評等主表.xlsx.xlsx')
df_tesg_bot = pd.read_excel('1_TESG評等主表_後標10家.xlsx.xlsx')
df_tesg20   = pd.concat([df_tesg_top, df_tesg_bot], ignore_index=True)

df_csr = pd.read_excel('CSR全彙總表.xlsx.xlsx')
df_fin = pd.read_excel('IFRS以合併為主簡表(累計)-全產業.xlsx')
df_rel = pd.read_excel('關係人支出表.xlsx.xlsx')

# ==============================================================================
# 2. 資料清洗、年度對齊與變數建構
# ==============================================================================
def clean_id(s):
    return s.astype(str).str.strip()

# (A) 清洗 20 家前標+後標 TESG 主表 (以「採用永續報告書年度」對齊行為發生年)
df_tesg20['stock_id'] = clean_id(df_tesg20['代號'])
df_tesg20['year'] = pd.to_numeric(df_tesg20['採用永續報告書年度'], errors='coerce')
df_tesg20 = df_tesg20.sort_values('TESG評等公告日').drop_duplicates(subset=['stock_id', 'year'], keep='last')

# (B) 清洗全市場 CSR 彙總表 (2019~2024)
df_csr['stock_id'] = clean_id(df_csr['代號'])
df_csr['year'] = pd.to_numeric(df_csr['年度'], errors='coerce')

rank_map = {'A+': 6, 'A': 5, 'B': 4, 'C': 3, 'C-': 2, 'D': 1, 'D-': 1}
df_csr['cg_rank_num'] = df_csr['G_公司治理評鑑等級'].map(rank_map)
df_csr['is_green_tier'] = df_csr['G_公司治理評鑑等級'].isin(['A+', 'A']).astype(float)
df_csr.loc[df_csr['G_公司治理評鑑等級'].isna(), 'is_green_tier'] = np.nan

# (C) 清洗全市場 IFRS 財報簡表 (只取 /12 全年累計)
df_fin.columns = df_fin.columns.str.strip()
df_fin['stock_id'] = clean_id(df_fin['代號'])
df_fin = df_fin[df_fin['年/月'].astype(str).str.endswith('/12')].copy()
df_fin['year'] = df_fin['年/月'].astype(str).str[:4].astype(int)

# (D) 清洗關係人支出表 (只取 /12 全年累計，排除 /06 半年報重複計算)
df_rel['stock_id'] = clean_id(df_rel['代號'])
df_rel = df_rel[df_rel['年/月'].astype(str).str.endswith('/12')].copy()
df_rel['year'] = df_rel['年/月'].astype(str).str[:4].astype(int)
df_rel['rel_total_exp'] = df_rel['業外支出－關係人'].fillna(0) + df_rel['營業費用－關係人'].fillna(0)

# 合併全市場基礎資料
panel = df_csr.merge(
    df_fin[['stock_id', 'year', '營業收入淨額', '資產總額', '營業資產報酬率', '負債比率', '研究發展費']],
    on=['stock_id', 'year'], how='inner'
).merge(
    df_rel[['stock_id', 'year', '業外支出－關係人', '營業費用－關係人', 'rel_total_exp']],
    on=['stock_id', 'year'], how='left'
)

# ==============================================================================
# 3. 聚焦「台灣製造業」並區分「科技製造業 vs. 傳統製造業」
# ==============================================================================
# 台灣證交所製造業代碼 (排除金融、證券、貿易、航運、營建、觀光、通路、軟體服務)
mfg_codes  = ['M11', 'M12', 'M13', 'M14', 'M15', 'M16', 'M17', 'M18', 'M19', 'M20', 'M21', 'M22',
              'M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']
tech_codes = ['M2324', 'M2325', 'M2326', 'M2327', 'M2328', 'M2331']  # 半導體、電腦週邊、光電、網通、電子零組件、其他電子

panel['tse_str'] = panel['TSE產業別(統計時)'].fillna('').astype(str).str.strip()
panel['is_mfg']  = panel['tse_str'].str.startswith(tuple(mfg_codes))
panel['is_tech'] = panel['tse_str'].str.startswith(tuple(tech_codes))

mfg_df = panel[panel['is_mfg']].copy()

# 建構核心財務與環境指標
mfg_df['rev_k']               = mfg_df['營業收入淨額'].replace(0, np.nan)
mfg_df['rel_exp_intensity']   = (mfg_df['rel_total_exp'] / mfg_df['rev_k']) * 10000          # 每萬元營收之關係人總支出
mfg_df['nonop_rel_intensity'] = (mfg_df['業外支出－關係人'].fillna(0) / mfg_df['rev_k']) * 10000 # 每萬元營收之關係人業外支出 (基金會捐贈主要科目)
mfg_df['rd_intensity']        = (mfg_df['研究發展費'] / mfg_df['rev_k']) * 100                  # 研發費用率 (%)
mfg_df['carbon_intensity']    = mfg_df['E_碳排放_總量(噸CO2當量)'] / (mfg_df['rev_k'] / 1000)      # 碳排強度 (公噸/百萬元營收)
mfg_df['scope2_share']        = mfg_df['E_範疇2碳排放量(噸CO2當量)(高耗能)'] / mfg_df['E_碳排放_總量(噸CO2當量)'].replace(0, np.nan) # 外購電力碳排佔比
mfg_df['ln_size']             = np.log(mfg_df['資產總額'].replace(0, np.nan))
mfg_df['has_iso']             = (mfg_df['G_曾取得ISO管理系統認證(Y)'] == 'Y').astype(int)
mfg_df['env_neg_news']        = mfg_df['E_環境-負面新聞(2015年迄今)'].fillna(0)

# 對連續型財務與碳排比率進行 1% / 99% 雙尾縮尾 (Winsorization)，排除極端營運雜訊
winsor_cols = ['rel_exp_intensity', 'nonop_rel_intensity', 'carbon_intensity', 'rd_intensity', '營業資產報酬率', '負債比率']
for col in winsor_cols:
    q01, q99 = mfg_df[col].quantile([0.01, 0.99])
    mfg_df[col + '_w'] = mfg_df[col].clip(q01, q99)

# ==============================================================================
# 4. 執行第一階段：20 家前標 vs. 後標樣本校準與無母數組間檢定
# ==============================================================================
top_ids = set(clean_id(df_tesg_top['代號']).unique())
paired_df = df_tesg20.merge(mfg_df, on=['stock_id', 'year'], how='inner')
paired_df['group'] = np.where(paired_df['stock_id'].isin(top_ids), '前標組(Top10)', '後標組(Bot10)')

cal_input = paired_df.rename(columns={
    '環境構面分數': 'Total_Score',
    'cg_rank_num': 'actual_rank_tier',
    'is_green_tier': 'actual_is_green'
})
validate_proxy_validity(cal_input, score_col='Total_Score', label='環境構面分數')
validate_proxy_validity(cal_input, score_col='TESG分數', label='TESG綜合總分')

# 計算 20 家樣本言行落差漂綠指數 (環境評分Z值 + 碳排強度Z值)
z_e = (paired_df['環境構面分數'] - paired_df['環境構面分數'].mean()) / paired_df['環境構面分數'].std()
z_c = (paired_df['carbon_intensity_w'] - paired_df['carbon_intensity_w'].mean()) / paired_df['carbon_intensity_w'].std()
paired_df['greenwash_index'] = z_e + z_c

print("\n==================================================")
print("【第一階段補充：前標組 vs. 後標組 無母數 Mann-Whitney U 檢定】")
print("==================================================")
top_g = paired_df[paired_df['group'] == '前標組(Top10)']
bot_g = paired_df[paired_df['group'] == '後標組(Bot10)']
for metric, name in [('環境構面分數', '環境構面分數'), ('rel_exp_intensity_w', '關係人支出強度'),
                     ('carbon_intensity_w', '碳排強度'), ('scope2_share', '範疇二用電碳排佔比'),
                     ('greenwash_index', '言行之間差距')]:
    s1 = top_g[metric].dropna()
    s2 = bot_g[metric].dropna()
    u_stat, p_u = mannwhitneyu(s1, s2, alternative='two-sided')
    print(f"{name:<12} | 前標中位數={s1.median():7.3f} | 後標中位數={s2.median():7.3f} | U檢定 p={p_u:.4f}")

# ==============================================================================
# 5. 執行第二階段：製造業「外生法規衝擊 (DID) + 科技業異質性機制」Panel 迴歸
# ==============================================================================
mfg_df = mfg_df.sort_values(['stock_id', 'year'])

# 前一期綠色等級 (t-1)，避免同期反向因果內生性
mfg_df['lag_is_green_tier'] = mfg_df.groupby('stock_id')['is_green_tier'].shift(1)

# 外生政策衝擊變數：環境部碳費徵收門檻 (年排碳 >= 25,000 公噸) × 2022年後法規立法期
mfg_df['treat_carbon_fee'] = (mfg_df['E_碳排放_總量(噸CO2當量)'] >= 25000).astype(float)
mfg_df.loc[mfg_df['E_碳排放_總量(噸CO2當量)'].isna(), 'treat_carbon_fee'] = np.nan
mfg_df['post_2022']        = (mfg_df['year'] >= 2022).astype(int)
mfg_df['did_carbon']       = mfg_df['treat_carbon_fee'] * mfg_df['post_2022']
mfg_df['green_x_did']      = mfg_df['lag_is_green_tier'] * mfg_df['did_carbon']

# 科技業異質性交乘項
mfg_df['green_x_tech']     = mfg_df['lag_is_green_tier'] * mfg_df['is_tech'].astype(int)

reg_df = mfg_df.rename(columns={'營業資產報酬率_w': 'roa_w', '負債比率_w': 'debt_ratio_w'}).copy()
reg_df = reg_df.set_index(['stock_id', 'year'])

print("\n==================================================")
print("【第二階段模型 A：製造業碳費 2.5萬噸法規衝擊 (DID) 對關係人支出強度之影響】")
print("==================================================")
mod_did_rel = PanelOLS.from_formula(
    'rel_exp_intensity_w ~ lag_is_green_tier + treat_carbon_fee + did_carbon + green_x_did + ln_size + roa_w + debt_ratio_w + rd_intensity_w + env_neg_news + EntityEffects + TimeEffects',
    data=reg_df
).fit(cov_type='clustered', cluster_entity=True)
print(mod_did_rel.summary)

print("\n==================================================")
print("【第二階段模型 B：製造業碳費 2.5萬噸法規衝擊 (DID) 對實質碳排強度之影響】")
print("==================================================")
mod_did_carb = PanelOLS.from_formula(
    'carbon_intensity_w ~ lag_is_green_tier + treat_carbon_fee + did_carbon + green_x_did + ln_size + roa_w + debt_ratio_w + rd_intensity_w + env_neg_news + EntityEffects + TimeEffects',
    data=reg_df
).fit(cov_type='clustered', cluster_entity=True)
print(mod_did_carb.summary)

print("\n==================================================")
print("【第二階段模型 C：科技製造業 vs. 傳統製造業 機制差異 (研發與ISO認證路徑)】")
print("==================================================")
mod_tech_iso = PanelOLS.from_formula(
    'has_iso ~ lag_is_green_tier + green_x_tech + ln_size + roa_w + debt_ratio_w + rd_intensity_w + env_neg_news + EntityEffects + TimeEffects',
    data=reg_df
).fit(cov_type='clustered', cluster_entity=True)
print(mod_tech_iso.summary)

# 匯出完整數據集與摘要報表供製作論文圖表
with pd.ExcelWriter('製造業實證分析總表與結果.xlsx') as writer:
    paired_df.to_excel(writer, sheet_name='20家前標後標對照明細', index=False)
    mfg_df.to_excel(writer, sheet_name='台灣製造業Panel總表', index=False)
print("\n全部執行完畢！已成功匯出「製造業實證分析總表與結果.xlsx」。")