import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

# ============================================================================
# Load data
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)

adj_close_cols = [col for col in df.columns if "Adj Close" in col]
df_adj = df[adj_close_cols].copy()
rename_map = {col: col.replace("_Adj Close", "") for col in adj_close_cols}
df_adj = df_adj.rename(columns=rename_map)

pair_A = "ZW=F"  # Wheat
pair_B = "ZC=F"  # Corn

P_A = df_adj[pair_A].values
P_B = df_adj[pair_B].values
dates = df_adj.index
T = len(P_A)

# Cointegrating regression on prices: P^A = α + β·P^B + z_t
X_coint = add_constant(P_B)
model_coint = OLS(P_A, X_coint).fit()
alpha_hat = model_coint.params[0]
beta_hat  = model_coint.params[1]

z_t = P_A - alpha_hat - beta_hat * P_B
sigma_z = np.std(z_t)
z_tilde = z_t / sigma_z

print(f"Pair: A = {pair_A}, B = {pair_B}")
print(f"α̂ = {alpha_hat:.4f}, β̂ = {beta_hat:.4f}, σ(z) = {sigma_z:.4f}\n")


# ============================================================================
# Pair-trading backtest engine
# ============================================================================
def backtest_pair_trading(P_A, P_B, z_tilde, W0, L, z_in, dates):
    """
    Pair-trading strategy backtest.

    Signal 1: z̃_t > z_in  → Short A, Long B.  Close when z̃_t ≤ 0.
    Signal 2: z̃_t < -z_in → Short B, Long A.  Close when z̃_t ≥ 0.

    Position sizing:
      Short notional = Long notional = W_t × L / (1 + L)

    Parameters:
    -----------
    W0 : initial wealth
    L  : leverage parameter (gross leverage = 2L/(1+L))
    z_in : entry threshold on |z̃_t|
    """
    T = len(P_A)
    wealth = np.full(T, np.nan)
    wealth[0] = W0
    positions = np.zeros(T)      # 0=flat, +1=signal1 (short A long B), -1=signal2
    leverage_ts = np.zeros(T)    # realized gross leverage
    n_trades = 0

    # State variables
    state = 0       # current position: 0, +1, -1
    N_short = 0.0   # shares shorted
    N_long  = 0.0   # shares bought
    W_entry = W0    # wealth at entry

    for t in range(1, T):
        if state == 0:
            # --- FLAT: check for entry signals ---
            wealth[t] = wealth[t - 1]  # cash, no change

            if z_tilde[t] > z_in:
                # Signal 1: Short A, Long B
                state = 1
                n_trades += 1
                W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_A[t]   # short A
                N_long  = notional / P_B[t]   # long B
                P_short_entry = P_A[t]
                P_long_entry  = P_B[t]

            elif z_tilde[t] < -z_in:
                # Signal 2: Short B, Long A
                state = -1
                n_trades += 1
                W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_B[t]   # short B
                N_long  = notional / P_A[t]   # long A
                P_short_entry = P_B[t]
                P_long_entry  = P_A[t]

        elif state == 1:
            # --- Signal 1 active: Short A, Long B ---
            # P&L
            short_pnl = N_short * (P_short_entry - P_A[t])  # short A profit
            long_pnl  = N_long  * (P_B[t] - P_long_entry)   # long B profit
            wealth[t] = W_entry + short_pnl + long_pnl

            # Check exit: close when z̃_t ≤ 0
            if z_tilde[t] <= 0:
                state = 0
                N_short = 0.0
                N_long  = 0.0

        elif state == -1:
            # --- Signal 2 active: Short B, Long A ---
            short_pnl = N_short * (P_short_entry - P_B[t])  # short B profit
            long_pnl  = N_long  * (P_A[t] - P_long_entry)   # long A profit
            wealth[t] = W_entry + short_pnl + long_pnl

            # Check exit: close when z̃_t ≥ 0
            if z_tilde[t] >= 0:
                state = 0
                N_short = 0.0
                N_long  = 0.0

        # Track position and leverage
        positions[t] = state
        if state != 0 and wealth[t] > 0:
            gross_exposure = N_short * (P_A[t] if state == 1 else P_B[t]) + \
                             N_long  * (P_B[t] if state == 1 else P_A[t])
            leverage_ts[t] = gross_exposure / wealth[t]
        else:
            leverage_ts[t] = 0.0

    # Fill first value
    wealth[0] = W0
    positions[0] = 0
    leverage_ts[0] = 0.0

    # Results
    final_wealth = wealth[-1]
    profit = final_wealth - W0
    profit_pct = (final_wealth / W0 - 1) * 100
    max_wealth = np.nanmax(wealth)
    min_wealth = np.nanmin(wealth)

    return {
        "wealth": wealth,
        "positions": positions,
        "leverage": leverage_ts,
        "n_trades": n_trades,
        "final_wealth": final_wealth,
        "profit": profit,
        "profit_pct": profit_pct,
        "max_wealth": max_wealth,
        "min_wealth": min_wealth,
    }


def plot_results(results, z_tilde, dates, L, z_in, title_suffix=""):
    """Plot the 4-panel chart: signal, wealth, positions, leverage."""
    wealth = results["wealth"]
    positions = results["positions"]
    leverage = results["leverage"]

    fig, axes = plt.subplots(4, 1, figsize=(14, 14), sharex=True,
                             gridspec_kw={"height_ratios": [2, 2, 1, 1]})

    # Panel 1: Signal z̃_t
    ax = axes[0]
    ax.plot(dates, z_tilde, lw=0.8, color="steelblue", label="$\\tilde{z}_t$")
    ax.axhline(z_in, color="red", ls="--", lw=1, label=f"Entry ±{z_in}")
    ax.axhline(-z_in, color="red", ls="--", lw=1)
    ax.axhline(0, color="black", ls="-", lw=0.5)
    # Shade trade periods
    for i in range(len(dates)):
        if positions[i] == 1:
            ax.axvspan(dates[max(0, i-1)], dates[i], alpha=0.08, color="orange")
        elif positions[i] == -1:
            ax.axvspan(dates[max(0, i-1)], dates[i], alpha=0.08, color="purple")
    ax.set_ylabel("$\\tilde{z}_t$", fontsize=12)
    ax.set_title(f"Pair Trading Strategy: {pair_A}/{pair_B}  |  "
                 f"L = {L}, $\\tilde{{z}}^{{in}}$ = {z_in}{title_suffix}",
                 fontsize=14, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # Panel 2: Wealth
    ax = axes[1]
    ax.plot(dates, wealth, lw=1.2, color="green")
    ax.axhline(1000, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("Wealth ($)", fontsize=12)
    ax.set_title(f"Wealth evolution  |  Final = ${results['final_wealth']:.2f}  "
                 f"({results['profit_pct']:+.1f}%)", fontsize=12)
    ax.grid(True, alpha=0.3)

    # Panel 3: Positions
    ax = axes[2]
    ax.fill_between(dates, positions, 0, where=(positions > 0),
                     color="orange", alpha=0.6, label="Short A / Long B")
    ax.fill_between(dates, positions, 0, where=(positions < 0),
                     color="purple", alpha=0.6, label="Short B / Long A")
    ax.set_ylabel("Position", fontsize=12)
    ax.set_yticks([-1, 0, 1])
    ax.set_yticklabels(["Signal 2\n(Short B/Long A)", "Flat",
                         "Signal 1\n(Short A/Long B)"], fontsize=8)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Panel 4: Leverage
    ax = axes[3]
    ax.plot(dates, leverage, lw=0.8, color="darkred")
    ax.set_ylabel("Gross Leverage", fontsize=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


# ============================================================================
# Q3.4 — Strategy with L = 2, z̃^in = 1.5
# ============================================================================
W0 = 1000
L = 2
z_in = 1.5

print("=" * 70)
print(f"Q3.4 — Pair Trading Strategy  (L = {L}, z̃^in = {z_in})")
print("=" * 70)

res_L2 = backtest_pair_trading(P_A, P_B, z_tilde, W0, L, z_in, dates)

print(f"""
  Initial wealth:   ${W0:,.2f}
  Final wealth:     ${res_L2['final_wealth']:,.2f}
  Profit:           ${res_L2['profit']:,.2f}  ({res_L2['profit_pct']:+.1f}%)
  Max wealth:       ${res_L2['max_wealth']:,.2f}
  Min wealth:       ${res_L2['min_wealth']:,.2f}
  Number of trades: {res_L2['n_trades']}
  Gross leverage:   2L/(1+L) = {2*L/(1+L):.4f}
""")

fig1 = plot_results(res_L2, z_tilde, dates, L, z_in)
fig1.savefig("pair_trading_L2.png", dpi=150)
fig1.savefig("pair_trading_L2.pdf")
plt.show()

# ============================================================================
# Q3.5 — Strategy with L = 20, z̃^in = 1.5
# ============================================================================
L_high = 20

print("=" * 70)
print(f"Q3.5 — Pair Trading Strategy  (L = {L_high}, z̃^in = {z_in})")
print("=" * 70)

res_L20 = backtest_pair_trading(P_A, P_B, z_tilde, W0, L_high, z_in, dates)

print(f"""
  Initial wealth:   ${W0:,.2f}
  Final wealth:     ${res_L20['final_wealth']:,.2f}
  Profit:           ${res_L20['profit']:,.2f}  ({res_L20['profit_pct']:+.1f}%)
  Max wealth:       ${res_L20['max_wealth']:,.2f}
  Min wealth:       ${res_L20['min_wealth']:,.2f}
  Number of trades: {res_L20['n_trades']}
  Gross leverage:   2L/(1+L) = {2*L_high/(1+L_high):.4f}
""")

fig2 = plot_results(res_L20, z_tilde, dates, L_high, z_in)
fig2.savefig("pair_trading_L20.png", dpi=150)
fig2.savefig("pair_trading_L20.pdf")
plt.show()

# ============================================================================
# Comparison
# ============================================================================
print("=" * 70)
print("Comparison: L = 2 vs L = 20")
print("=" * 70)
print(f"{'Metric':<25} {'L = 2':<20} {'L = 20':<20}")
print("-" * 65)
print(f"{'Gross leverage':<25} {2*2/(1+2):<20.4f} {2*20/(1+20):<20.4f}")
print(f"{'Final wealth':<25} ${res_L2['final_wealth']:<19,.2f} ${res_L20['final_wealth']:<19,.2f}")
print(f"{'Profit (%)':<25} {res_L2['profit_pct']:<20.1f} {res_L20['profit_pct']:<20.1f}")
print(f"{'Max wealth':<25} ${res_L2['max_wealth']:<19,.2f} ${res_L20['max_wealth']:<19,.2f}")
print(f"{'Min wealth':<25} ${res_L2['min_wealth']:<19,.2f} ${res_L20['min_wealth']:<19,.2f}")
print(f"{'Max drawdown ($)':<25} ${W0 - res_L2['min_wealth']:<19,.2f} ${W0 - res_L20['min_wealth']:<19,.2f}")
print(f"{'Number of trades':<25} {res_L2['n_trades']:<20} {res_L20['n_trades']:<20}")

print(f"""
Observations (Q3.5):
════════════════════
• With L = 20, the gross leverage increases from {2*2/(1+2):.2f} to {2*20/(1+20):.2f},
  meaning nearly twice as much capital is deployed per trade.

• Both profits AND losses are amplified proportionally. The strategy
  generates HIGHER RETURNS but also faces DEEPER DRAWDOWNS.

• The number of trades is the SAME (entry/exit signals depend on z̃_t,
  not on leverage), but the P&L per trade is magnified.

• The minimum wealth is significantly LOWER with L=20, illustrating
  the increased RISK. In extreme cases, high leverage can lead to
  margin calls or even negative wealth.

• This highlights the LEVERAGE TRADE-OFF in pair trading:
  higher leverage amplifies the mean-reversion profit BUT also
  amplifies adverse moves before convergence occurs.
""")
