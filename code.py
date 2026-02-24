import pandas as pd
import numpy as np
import yfinance as yf
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.api import OLS, add_constant
import matplotlib.pyplot as plt

# --- 1. 参数设置 ---
# 选择一对知名的竞争对手股票作为演示
STOCK_A = 'PEP'  # 百事可乐 (作为因变量 Y)
STOCK_B = 'KO'   # 可口可乐 (作为自变量 X)
START_DATE = '2015-01-01'
END_DATE = '2019-12-31'
WINDOW_SIZE = 120  # 均值和标准差的计算窗口（约一年交易日）
ENTRY_ZSCORE = 2.0  # 开仓阈值：2个标准差
EXIT_ZSCORE = 0.5   # 平仓阈值：0.5个标准差

print(f"--- 正在分析配对交易策略 ({STOCK_A} vs. {STOCK_B}) ---")

# --- 2. 数据获取与准备 ---
def get_data(tickers, start, end):
    data = yf.download(tickers, start=start, end=end)
    # 处理多级列索引：下载多只股票时会返回多级列索引
    if isinstance(data.columns, pd.MultiIndex):
        # 当 auto_adjust=True 时，返回的是 'Close' 而不是 'Adj Close'
        # 优先尝试 'Adj Close'，如果没有则使用 'Close'
        if 'Adj Close' in data.columns.get_level_values(0):
            data = data['Adj Close']
        elif 'Close' in data.columns.get_level_values(0):
            data = data['Close']
        else:
            raise ValueError("找不到 'Adj Close' 或 'Close' 列")
    else:
        # 如果只下载一只股票，直接访问列
        if 'Adj Close' in data.columns:
            data = data[['Adj Close']]
        elif 'Close' in data.columns:
            data = data[['Close']]
    data = data.dropna()
    print(f"数据加载完成，共 {len(data)} 个交易日。")
    return data

df = get_data([STOCK_A, STOCK_B], START_DATE, END_DATE)
Y = df[STOCK_A]
X = df[STOCK_B]

# --- 3. 核心建模：协整检验与对冲比例 ---

def perform_coint_test(y, x):
    # OLS 回归计算对冲比例 (Hedge Ratio)
    X_const = add_constant(x)
    model = OLS(y, X_const).fit()
    beta = model.params[1]
    
    # 计算价差 (Spread)
    spread = y - beta * x
    
    # 执行协整检验 (Engle-Granger Two-step)
    # coint 函数返回 ADF 统计量，P-value，和临界值
    score, p_value, _ = coint(y, x)
    
    print("\n--- 建模结果 ---")
    print(f"对冲比例 (Beta): {beta:.4f}")
    print(f"协整检验 P-value: {p_value:.4f}")
    
    if p_value < 0.05:
        print("✅ 协整检验通过 (P < 0.05)。价差具有平稳性，适合配对交易。")
    else:
        print("❌ 协整检验未通过 (P > 0.05)。价差可能不平稳，不建议使用该配对。")

    return spread, beta

spread, initial_beta = perform_coint_test(Y, X)

# --- 4. 信号生成与回测框架 ---

def generate_signals(spread):
    # 计算滚动均值和标准差
    df_signals = pd.DataFrame(index=spread.index)
    df_signals['Spread'] = spread
    
    # 均值和标准差使用滚动窗口进行计算，模拟实时环境
    df_signals['Mean'] = df_signals['Spread'].rolling(window=WINDOW_SIZE).mean()
    df_signals['Std'] = df_signals['Spread'].rolling(window=WINDOW_SIZE).std()
    
    # 计算 Z-Score (标准化价差)
    df_signals['ZScore'] = (df_signals['Spread'] - df_signals['Mean']) / df_signals['Std']
    
    # 初始化仓位 (-1:空头, 1:多头, 0:空仓)
    df_signals['Position'] = 0 
    
    # --- 交易逻辑 ---
    
    # 1. 做多信号 (价差太低，预计会上涨)
    df_signals.loc[df_signals['ZScore'] <= -ENTRY_ZSCORE, 'Position'] = 1
    
    # 2. 做空信号 (价差太高，预计会下跌)
    df_signals.loc[df_signals['ZScore'] >= ENTRY_ZSCORE, 'Position'] = -1
    
    # 3. 平仓信号 (价差回归至均值附近)
    # 当 ZScore 在平仓阈值内时，平掉所有仓位
    df_signals.loc[(df_signals['ZScore'] > -EXIT_ZSCORE) & (df_signals['ZScore'] < EXIT_ZSCORE), 'Position'] = 0
    
    # 前向填充，保持仓位直到新的信号或平仓
    df_signals['Position'] = df_signals['Position'].ffill().fillna(0)
    
    return df_signals.dropna()

df_signals = generate_signals(spread)

# --- 6. 收益计算（PnL） ---

# 1) 先算两只股票自己的日收益率
returns = df.pct_change().dropna()  # df 里有 PEP 和 KO 的价格
ret_Y = returns[STOCK_A]
ret_X = returns[STOCK_B]

# 把收益对齐到 signals 上（因为前面 rolling 会丢掉一部分）
df_signals = df_signals.join(ret_Y.rename('Ret_Y'), how='inner')
df_signals = df_signals.join(ret_X.rename('Ret_X'), how='inner')

# 2) 计算“价差组合”的日收益率：r_spread = r_Y - beta * r_X
df_signals['SpreadRet'] = df_signals['Ret_Y'] - initial_beta * df_signals['Ret_X']

# 3) 仓位要用前一天的（避免未来信息）
df_signals['Position_shifted'] = df_signals['Position'].shift(1).fillna(0)

# 4) 策略日收益：仓位 * 价差收益
df_signals['StrategyRet'] = df_signals['Position_shifted'] * df_signals['SpreadRet']

# 5) 根据日收益，算净值曲线（资金从 1 开始）
df_signals['Equity'] = (1 + df_signals['StrategyRet']).cumprod()

print("\n--- 策略收益概览 ---")
print(f"样本期内日均收益: {df_signals['StrategyRet'].mean():.6f}")
print(f"样本期内日收益标准差: {df_signals['StrategyRet'].std():.6f}")
print(f"期末净值: {df_signals['Equity'].iloc[-1]:.4f}")

# --- 7. 年化收益 & Sharpe 计算 ---

daily_ret = df_signals['StrategyRet']

trading_days = 252  # 一年按 252 个交易日算

# 年化收益（简单用几何年化）
annual_return = (1 + daily_ret.mean())**trading_days - 1

# 年化波动率
annual_vol = daily_ret.std() * np.sqrt(trading_days)

# Sharpe（不减无风险利率，简单版）
sharpe = annual_return / annual_vol if annual_vol != 0 else np.nan

print("\n--- 年化指标 ---")
print(f"年化收益: {annual_return:.2%}")
print(f"年化波动率: {annual_vol:.2%}")
print(f"Sharpe: {sharpe:.2f}")

plt.figure(figsize=(12, 5))
plt.plot(df_signals['Equity'])
plt.title('配对交易策略净值曲线')
plt.xlabel('Date')
plt.ylabel('Equity')
plt.grid(True)
plt.show()




