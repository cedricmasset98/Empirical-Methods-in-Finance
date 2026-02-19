import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

# ============================================================================
# Load data & compute spread
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)

adj_close_cols = [col for col in df.columns if "Adj Close" in col]
df_adj = df[adj_close_cols].copy()
rename_map = {col: col.replace("_Adj Close", "") for col in adj_close_cols}
df_adj = df_adj.rename(columns=rename_map)

pair_A = "ZW=F"
pair_B = "ZC=F"
P_A = df_adj[pair_A].values
P_B = df_adj[pair_B].values
dates = df_adj.index
T = len(P_A)

# Cointegrating regression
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
# Q3.6 — Stop-loss logic + AR(1) model + probability computation
# ============================================================================
print("=" * 70)
print("Q3.6 — Stop-Loss Logic & AR(1) Conditional Probability")
print("=" * 70)

print("""
Stop-loss logic (in one sentence):
══════════════════════════════════
The stop-loss rule closes the position when the spread moves FURTHER AWAY
from zero (beyond z̃^stop) instead of reverting, limiting losses from an
adverse move where the mispricing WIDENS rather than corrects.

For Signal 1 (short A / long B, entered when z̃_t > z̃^in):
  → We LOSE money if z̃_t increases further (A rises more vs B)
  → Stop-loss: close if z̃_t > z̃^stop

For Signal 2 (short B / long A, entered when z̃_t < -z̃^in):
  → We LOSE money if z̃_t decreases further
  → Stop-loss: close if z̃_t < -z̃^stop
""")

# --- Estimate AR(1) on z̃_t ---
print("-" * 70)
print("AR(1) estimation:  z̃_{t+1} = c + φ·z̃_t + ε_t")
print("-" * 70)

z_tilde_lag = z_tilde[:-1]  # z̃_t
z_tilde_lead = z_tilde[1:]  # z̃_{t+1}

X_ar = add_constant(z_tilde_lag)
model_ar = OLS(z_tilde_lead, X_ar).fit()

c_hat   = model_ar.params[0]
phi_hat = model_ar.params[1]
sigma_eps = np.sqrt(model_ar.mse_resid)

print(f"  ĉ   = {c_hat:.6f}")
print(f"  φ̂   = {phi_hat:.6f}")
print(f"  σ_ε = {sigma_eps:.6f}")
print(f"  R²  = {model_ar.rsquared:.6f}")

# --- Compute P(z̃_{t+1} > z̃^stop | z̃_t = z̃^in) ---
z_in   = 1.5
z_stop = 1.75

# Conditional distribution: z̃_{t+1} | z̃_t = z_in ~ N(c + φ·z_in, σ²_ε)
cond_mean = c_hat + phi_hat * z_in
cond_std  = sigma_eps

prob_hit_stop = 1 - norm.cdf(z_stop, loc=cond_mean, scale=cond_std)

print(f"\n--- Conditional probability of hitting stop-loss ---")
print(f"  z̃^in   = {z_in}")
print(f"  z̃^stop = {z_stop}")
print(f"  E[z̃_{{t+1}} | z̃_t = {z_in}] = ĉ + φ̂·{z_in} = {cond_mean:.6f}")
print(f"  Std[z̃_{{t+1}} | z̃_t = {z_in}] = σ_ε = {cond_std:.6f}")
print(f"  P(z̃_{{t+1}} > {z_stop} | z̃_t = {z_in}) = {prob_hit_stop:.4f}  ({prob_hit_stop*100:.2f}%)")

print(f"""
Interpretation:
  There is a {prob_hit_stop*100:.1f}% probability that the normalized spread exceeds
  the stop-loss threshold z̃^stop = {z_stop} the day after entering at z̃^in = {z_in}.
  This is {'relatively high' if prob_hit_stop > 0.3 else 'moderate' if prob_hit_stop > 0.15 else 'relatively low'}, 
  meaning {'the stop-loss will be triggered frequently, potentially cutting' if prob_hit_stop > 0.3 else 'the stop-loss provides protection without being triggered too often, balancing'}
  {'profits short' if prob_hit_stop > 0.3 else 'risk management and profitability'}.
""")

# ============================================================================
# Q3.7 — Pair-trading with stop-loss (z̃^stop = 2.75)
# ============================================================================
z_stop_strategy = 2.75
W0 = 1000
L  = 2

print("=" * 70)
print(f"Q3.7 — Pair Trading with Stop-Loss  (z̃^stop = {z_stop_strategy})")
print("=" * 70)


def backtest_pair_trading_stoploss(P_A, P_B, z_tilde, W0, L, z_in, z_stop, dates):
    """
    Pair-trading with stop-loss.

    Signal 1: z̃_t > z_in  → Short A, Long B.
              Close when z̃_t ≤ 0  OR  z̃_t > z_stop (stop-loss).
    Signal 2: z̃_t < -z_in → Short B, Long A.
              Close when z̃_t ≥ 0  OR  z̃_t < -z_stop (stop-loss).
    """
    T = len(P_A)
    wealth = np.full(T, np.nan)
    wealth[0] = W0
    positions = np.zeros(T)
    leverage_ts = np.zeros(T)
    n_trades = 0
    n_stoploss = 0

    state = 0
    N_short = 0.0
    N_long  = 0.0
    W_entry = W0

    for t in range(1, T):
        if state == 0:
            wealth[t] = wealth[t - 1]

            if z_tilde[t] > z_in:
                state = 1
                n_trades += 1
                W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_A[t]
                N_long  = notional / P_B[t]
                P_short_entry = P_A[t]
                P_long_entry  = P_B[t]

            elif z_tilde[t] < -z_in:
                state = -1
                n_trades += 1
                W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_B[t]
                N_long  = notional / P_A[t]
                P_short_entry = P_B[t]
                P_long_entry  = P_A[t]

        elif state == 1:
            short_pnl = N_short * (P_short_entry - P_A[t])
            long_pnl  = N_long  * (P_B[t] - P_long_entry)
            wealth[t] = W_entry + short_pnl + long_pnl

            # Exit: mean-reversion OR stop-loss
            if z_tilde[t] <= 0:
                state = 0
                N_short = 0.0
                N_long  = 0.0
            elif z_tilde[t] > z_stop:
                state = 0
                N_short = 0.0
                N_long  = 0.0
                n_stoploss += 1

        elif state == -1:
            short_pnl = N_short * (P_short_entry - P_B[t])
            long_pnl  = N_long  * (P_A[t] - P_long_entry)
            wealth[t] = W_entry + short_pnl + long_pnl

            if z_tilde[t] >= 0:
                state = 0
                N_short = 0.0
                N_long  = 0.0
            elif z_tilde[t] < -z_stop:
                state = 0
                N_short = 0.0
                N_long  = 0.0
                n_stoploss += 1

        positions[t] = state
        if state != 0 and wealth[t] > 0:
            gross_exposure = N_short * (P_A[t] if state == 1 else P_B[t]) + \
                             N_long  * (P_B[t] if state == 1 else P_A[t])
            leverage_ts[t] = gross_exposure / wealth[t]

    wealth[0] = W0

    return {
        "wealth": wealth,
        "positions": positions,
        "leverage": leverage_ts,
        "n_trades": n_trades,
        "n_stoploss": n_stoploss,
        "final_wealth": wealth[-1],
        "profit": wealth[-1] - W0,
        "profit_pct": (wealth[-1] / W0 - 1) * 100,
        "max_wealth": np.nanmax(wealth),
        "min_wealth": np.nanmin(wealth),
    }


# --- Run without stop-loss (reference from Q3.4) ---
def backtest_no_stoploss(P_A, P_B, z_tilde, W0, L, z_in, dates):
    return backtest_pair_trading_stoploss(P_A, P_B, z_tilde, W0, L, z_in,
                                          z_stop=999, dates=dates)

res_no_sl = backtest_no_stoploss(P_A, P_B, z_tilde, W0, L, z_in, dates)

# --- Run with stop-loss ---
res_sl = backtest_pair_trading_stoploss(P_A, P_B, z_tilde, W0, L, z_in,
                                         z_stop_strategy, dates)

# --- Print results ---
print(f"\nWith stop-loss (z̃^stop = {z_stop_strategy}):")
print(f"  Final wealth:     ${res_sl['final_wealth']:,.2f}")
print(f"  Profit:           ${res_sl['profit']:,.2f}  ({res_sl['profit_pct']:+.1f}%)")
print(f"  Max wealth:       ${res_sl['max_wealth']:,.2f}")
print(f"  Min wealth:       ${res_sl['min_wealth']:,.2f}")
print(f"  Number of trades: {res_sl['n_trades']}")
print(f"  Stop-loss exits:  {res_sl['n_stoploss']}")

# --- Comparison ---
print("\n" + "=" * 70)
print("Comparison: Without vs With Stop-Loss")
print("=" * 70)
print(f"{'Metric':<25} {'No stop-loss':<20} {'z̃^stop = {:.2f}'.format(z_stop_strategy):<20}")
print("-" * 65)
print(f"{'Final wealth':<25} ${res_no_sl['final_wealth']:<19,.2f} ${res_sl['final_wealth']:<19,.2f}")
print(f"{'Profit (%)':<25} {res_no_sl['profit_pct']:<20.1f} {res_sl['profit_pct']:<20.1f}")
print(f"{'Max wealth':<25} ${res_no_sl['max_wealth']:<19,.2f} ${res_sl['max_wealth']:<19,.2f}")
print(f"{'Min wealth':<25} ${res_no_sl['min_wealth']:<19,.2f} ${res_sl['min_wealth']:<19,.2f}")
print(f"{'Max drawdown ($)':<25} ${W0 - res_no_sl['min_wealth']:<19,.2f} ${W0 - res_sl['min_wealth']:<19,.2f}")
print(f"{'Number of trades':<25} {res_no_sl['n_trades']:<20} {res_sl['n_trades']:<20}")
print(f"{'Stop-loss exits':<25} {'N/A':<20} {res_sl['n_stoploss']:<20}")

# --- Plot comparison ---
fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True,
                         gridspec_kw={"height_ratios": [2, 2, 1]})

# Panel 1: Signal
ax = axes[0]
ax.plot(dates, z_tilde, lw=0.8, color="steelblue", label="$\\tilde{z}_t$")
ax.axhline(z_in, color="red", ls="--", lw=1, label=f"Entry ±{z_in}")
ax.axhline(-z_in, color="red", ls="--", lw=1)
ax.axhline(z_stop_strategy, color="darkred", ls="-.", lw=1.2,
           label=f"Stop-loss ±{z_stop_strategy}")
ax.axhline(-z_stop_strategy, color="darkred", ls="-.", lw=1.2)
ax.axhline(0, color="black", ls="-", lw=0.5)
ax.set_ylabel("$\\tilde{z}_t$", fontsize=12)
ax.set_title(f"Pair Trading with Stop-Loss  |  {pair_A}/{pair_B}  |  "
             f"L={L}, z̃^in={z_in}, z̃^stop={z_stop_strategy}",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)

# Panel 2: Wealth comparison
ax = axes[1]
ax.plot(dates, res_no_sl["wealth"], lw=1.2, color="green",
        label=f"No stop-loss  (final: ${res_no_sl['final_wealth']:,.0f})")
ax.plot(dates, res_sl["wealth"], lw=1.2, color="darkorange",
        label=f"Stop-loss z̃^stop={z_stop_strategy}  "
              f"(final: ${res_sl['final_wealth']:,.0f})")
ax.axhline(W0, color="gray", ls=":", lw=0.8)
ax.set_ylabel("Wealth ($)", fontsize=12)
ax.set_title("Wealth Evolution — Comparison", fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Panel 3: Positions (stop-loss strategy)
ax = axes[2]
pos = res_sl["positions"]
ax.fill_between(dates, pos, 0, where=(pos > 0),
                 color="orange", alpha=0.6, label="Short A / Long B")
ax.fill_between(dates, pos, 0, where=(pos < 0),
                 color="purple", alpha=0.6, label="Short B / Long A")
ax.set_ylabel("Position", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_yticks([-1, 0, 1])
ax.legend(fontsize=8, loc="upper right")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("pair_trading_stoploss.png", dpi=150)
plt.savefig("pair_trading_stoploss.pdf")
plt.show()

# --- Also compute probability for z_stop = 2.75 ---
print(f"\n--- Probability of hitting z̃^stop = {z_stop_strategy} the next day ---")
cond_mean_2 = c_hat + phi_hat * z_in
prob_hit_275 = 1 - norm.cdf(z_stop_strategy, loc=cond_mean_2, scale=sigma_eps)
print(f"  P(z̃_{{t+1}} > {z_stop_strategy} | z̃_t = {z_in}) = {prob_hit_275:.6f}  "
      f"({prob_hit_275*100:.4f}%)")

print(f"""
Conclusion (Q3.7):
══════════════════
• The stop-loss at z̃^stop = {z_stop_strategy} {'reduces' if res_sl['final_wealth'] < res_no_sl['final_wealth'] else 'increases'} the final wealth 
  from ${res_no_sl['final_wealth']:,.2f} to ${res_sl['final_wealth']:,.2f}.

• The stop-loss was triggered {res_sl['n_stoploss']} time(s), causing the strategy
  to exit {'some' if res_sl['n_stoploss'] > 0 else 'no'} positions at a loss before the spread could revert.

• {'Since the spread eventually reverts to zero in all cases (cointegration holds in-sample), the stop-loss CUTS PROFITS by exiting prematurely. The subsequent mean-reversion profit is lost.' if res_sl['final_wealth'] < res_no_sl['final_wealth'] else 'The stop-loss helps avoid extreme drawdowns.'}

• Trade-off: the stop-loss protects against TAIL RISK (extreme spread
  widening) but costs expected return in a cointegrated pair where
  mean-reversion ultimately prevails. In-sample, cointegration holds
  perfectly, so the stop-loss mainly hurts performance. Out-of-sample,
  where cointegration may BREAK DOWN, the stop-loss becomes essential
  risk management.
""")
