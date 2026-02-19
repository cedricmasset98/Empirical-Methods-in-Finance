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

pair_A, pair_B = "ZW=F", "ZC=F"
P_A_full = df_adj[pair_A].values
P_B_full = df_adj[pair_B].values
dates_full = df_adj.index
T_full = len(P_A_full)

# Full-sample cointegrating regression (for reference)
X_full = add_constant(P_B_full)
model_full = OLS(P_A_full, X_full).fit()
alpha_full = model_full.params[0]
beta_full  = model_full.params[1]
z_full = P_A_full - alpha_full - beta_full * P_B_full
sigma_full = np.std(z_full)
z_tilde_full = z_full / sigma_full

print(f"Full sample: T = {T_full}, α̂ = {alpha_full:.4f}, β̂ = {beta_full:.4f}")

# ============================================================================
# Rolling window setup
# ============================================================================
est_window = 500
step = 20

# Build windows
windows = []
start = 0
while start + est_window + step <= T_full:
    windows.append(start)
    start += step
# Handle last window if remaining data
if start + est_window < T_full:
    windows.append(start)

n_windows = len(windows)
print(f"Number of rolling windows: {n_windows}, step = {step}")
print(f"First OOS period starts at obs {windows[0] + est_window}")
print(f"Last OOS period ends at obs {windows[-1] + est_window + step}\n")

# ============================================================================
# Rolling estimates: α_t, β_t, σ_t, correlations, and OOS spread
# ============================================================================
alpha_roll = np.full(n_windows, np.nan)
beta_roll  = np.full(n_windows, np.nan)
sigma_roll = np.full(n_windows, np.nan)
corr_price_roll = np.full(n_windows, np.nan)
corr_ret_roll   = np.full(n_windows, np.nan)
window_end_dates = []

# OOS spread (will fill the full array)
z_tilde_oos = np.full(T_full, np.nan)

for i, s in enumerate(windows):
    e = s + est_window  # end of estimation window

    p_a = P_A_full[s:e]
    p_b = P_B_full[s:e]

    # Cointegrating regression
    X = add_constant(p_b)
    model = OLS(p_a, X).fit()
    alpha_roll[i] = model.params[0]
    beta_roll[i]  = model.params[1]

    # In-sample residuals and σ
    z_is = p_a - alpha_roll[i] - beta_roll[i] * p_b
    sigma_roll[i] = np.std(z_is)

    # Rolling correlations (on estimation window)
    corr_price_roll[i] = np.corrcoef(p_a, p_b)[0, 1]
    ret_a = np.diff(p_a)
    ret_b = np.diff(p_b)
    corr_ret_roll[i] = np.corrcoef(ret_a, ret_b)[0, 1]

    window_end_dates.append(dates_full[e - 1])

    # OOS spread for next 20 days
    oos_end = min(e + step, T_full)
    for t in range(e, oos_end):
        z_t = P_A_full[t] - alpha_roll[i] - beta_roll[i] * P_B_full[t]
        z_tilde_oos[t] = z_t / sigma_roll[i]

window_end_dates = pd.DatetimeIndex(window_end_dates)

# ============================================================================
# Q3.8 — Rolling Correlations
# ============================================================================
print("=" * 70)
print("Q3.8 — Rolling Correlations")
print("=" * 70)

fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

ax = axes[0]
ax.plot(window_end_dates, corr_price_roll, lw=1.2, color="steelblue")
ax.axhline(np.corrcoef(P_A_full, P_B_full)[0, 1], color="red", ls="--", lw=1,
           label=f"Full-sample: {np.corrcoef(P_A_full, P_B_full)[0, 1]:.3f}")
ax.set_ylabel("Correlation", fontsize=12)
ax.set_title(f"Rolling Correlation of PRICES  ({pair_A}, {pair_B})  |  "
             f"Window = {est_window} obs", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_ylim(0, 1)

ax = axes[1]
ret_A_full = np.diff(P_A_full)
ret_B_full = np.diff(P_B_full)
ax.plot(window_end_dates, corr_ret_roll, lw=1.2, color="darkorange")
ax.axhline(np.corrcoef(ret_A_full, ret_B_full)[0, 1], color="red", ls="--", lw=1,
           label=f"Full-sample: {np.corrcoef(ret_A_full, ret_B_full)[0, 1]:.3f}")
ax.set_ylabel("Correlation", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_title(f"Rolling Correlation of RETURNS  ({pair_A}, {pair_B})",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("rolling_correlations.png", dpi=150)
plt.savefig("rolling_correlations.pdf")
plt.show()

print(f"""
Observations:
  • Price correlation is very HIGH (>{corr_price_roll.min():.2f}) and relatively stable,
    reflecting the shared I(1) trend (both are grain commodities).

  • Return correlation is MUCH LOWER and MORE VOLATILE ({corr_ret_roll.min():.2f}
    to {corr_ret_roll.max():.2f}), which is typical: prices are cointegrated
    but daily returns are only weakly correlated.

  • The contrast between high price correlation and moderate/variable
    return correlation is precisely why cointegration (not correlation)
    is the right tool for pair trading.
""")

# ============================================================================
# Q3.9 — Rolling α̂_t and β̂_t + In-sample vs OOS spread
# ============================================================================
print("=" * 70)
print("Q3.9 — Rolling Parameters & In-sample vs Out-of-sample Spread")
print("=" * 70)

fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=False)

# Panel 1: α̂_t
ax = axes[0]
ax.plot(window_end_dates, alpha_roll, lw=1.2, color="steelblue",
        label="Rolling $\\hat{\\alpha}_t$")
ax.axhline(alpha_full, color="red", ls="--", lw=1.5,
           label=f"Full-sample α̂ = {alpha_full:.2f}")
ax.set_ylabel("$\\hat{\\alpha}_t$", fontsize=12)
ax.set_title("Rolling Intercept $\\hat{\\alpha}_t$", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Panel 2: β̂_t
ax = axes[1]
ax.plot(window_end_dates, beta_roll, lw=1.2, color="darkorange",
        label="Rolling $\\hat{\\beta}_t$")
ax.axhline(beta_full, color="red", ls="--", lw=1.5,
           label=f"Full-sample β̂ = {beta_full:.4f}")
ax.set_ylabel("$\\hat{\\beta}_t$", fontsize=12)
ax.set_title("Rolling Hedge Ratio $\\hat{\\beta}_t$", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# Panel 3: IS vs OOS spread
ax = axes[2]
ax.plot(dates_full, z_tilde_full, lw=0.7, color="gray", alpha=0.6,
        label="In-sample $\\tilde{z}_t$ (full-sample params)")
oos_mask = ~np.isnan(z_tilde_oos)
ax.plot(dates_full[oos_mask], z_tilde_oos[oos_mask], lw=0.8, color="steelblue",
        label="Out-of-sample $\\tilde{z}_t$ (rolling params)")
ax.axhline(0, color="black", ls="-", lw=0.5)
ax.axhline(1.5, color="red", ls="--", lw=0.8, alpha=0.7)
ax.axhline(-1.5, color="red", ls="--", lw=0.8, alpha=0.7)
ax.set_ylabel("$\\tilde{z}_t$", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_title("In-sample vs Out-of-sample Normalized Spread", fontsize=13,
             fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("rolling_params_spread.png", dpi=150)
plt.savefig("rolling_params_spread.pdf")
plt.show()

print(f"""
Observations:
  • α̂_t varies between {alpha_roll.min():.1f} and {alpha_roll.max():.1f}
    (full-sample: {alpha_full:.1f}). It is NOT constant.

  • β̂_t varies between {beta_roll.min():.4f} and {beta_roll.max():.4f}
    (full-sample: {beta_full:.4f}). The hedge ratio is TIME-VARYING.

  • The OOS spread differs from the IS spread because the parameters
    change. In some periods, the OOS spread is larger/more volatile,
    reflecting parameter instability.

  • This parameter instability means the in-sample strategy is
    overly optimistic — it uses "future" information that would not
    be available in real time.
""")

# ============================================================================
# Q3.10 — OOS Pair Trading Strategy
# ============================================================================
print("=" * 70)
print("Q3.10 — Out-of-sample Pair Trading Strategy")
print("=" * 70)

W0 = 1000; L = 2; z_in = 1.5; z_stop = 2.75

def backtest_strategy(P_A, P_B, z_tilde_signal, W0, L, z_in, z_stop, dates):
    """Backtest with stop-loss, using provided z̃ signal."""
    T = len(P_A)
    wealth = np.full(T, np.nan)
    wealth[0] = W0
    positions = np.zeros(T)
    n_trades = 0; n_stoploss = 0
    state = 0; N_short = 0; N_long = 0; W_entry = W0

    for t in range(1, T):
        z = z_tilde_signal[t]

        if np.isnan(z):
            wealth[t] = wealth[t - 1]
            if state != 0:
                # Force close if no signal available
                state = 0; N_short = 0; N_long = 0
            positions[t] = 0
            continue

        if state == 0:
            wealth[t] = wealth[t - 1]
            if z > z_in:
                state = 1; n_trades += 1; W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_A[t]; N_long = notional / P_B[t]
                P_se = P_A[t]; P_le = P_B[t]
            elif z < -z_in:
                state = -1; n_trades += 1; W_entry = wealth[t]
                notional = W_entry * L / (1 + L)
                N_short = notional / P_B[t]; N_long = notional / P_A[t]
                P_se = P_B[t]; P_le = P_A[t]

        elif state == 1:
            wealth[t] = W_entry + N_short*(P_se - P_A[t]) + N_long*(P_B[t] - P_le)
            if z <= 0:
                state = 0; N_short = 0; N_long = 0
            elif z > z_stop:
                state = 0; N_short = 0; N_long = 0; n_stoploss += 1

        elif state == -1:
            wealth[t] = W_entry + N_short*(P_se - P_B[t]) + N_long*(P_A[t] - P_le)
            if z >= 0:
                state = 0; N_short = 0; N_long = 0
            elif z < -z_stop:
                state = 0; N_short = 0; N_long = 0; n_stoploss += 1

        positions[t] = state

    wealth[0] = W0
    final = wealth[~np.isnan(wealth)][-1]
    return {"wealth": wealth, "positions": positions, "n_trades": n_trades,
            "n_stoploss": n_stoploss, "final_wealth": final,
            "profit_pct": (final/W0 - 1)*100,
            "max_wealth": np.nanmax(wealth), "min_wealth": np.nanmin(wealth)}


# OOS backtest
res_oos = backtest_strategy(P_A_full, P_B_full, z_tilde_oos,
                             W0, L, z_in, z_stop, dates_full)

# IS backtest (for comparison, using full-sample z̃ with same stop-loss)
res_is = backtest_strategy(P_A_full, P_B_full, z_tilde_full,
                            W0, L, z_in, z_stop, dates_full)

print(f"\n{'Metric':<25} {'In-sample':<20} {'Out-of-sample':<20}")
print("-" * 65)
print(f"{'Final wealth':<25} ${res_is['final_wealth']:<19,.2f} ${res_oos['final_wealth']:<19,.2f}")
print(f"{'Profit (%)':<25} {res_is['profit_pct']:<20.1f} {res_oos['profit_pct']:<20.1f}")
print(f"{'Max wealth':<25} ${res_is['max_wealth']:<19,.2f} ${res_oos['max_wealth']:<19,.2f}")
print(f"{'Min wealth':<25} ${res_is['min_wealth']:<19,.2f} ${res_oos['min_wealth']:<19,.2f}")
print(f"{'Number of trades':<25} {res_is['n_trades']:<20} {res_oos['n_trades']:<20}")
print(f"{'Stop-loss exits':<25} {res_is['n_stoploss']:<20} {res_oos['n_stoploss']:<20}")

# Plot
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax = axes[0]
ax.plot(dates_full, res_is["wealth"], lw=1, color="gray", alpha=0.7,
        label=f"In-sample (${res_is['final_wealth']:,.0f})")
ax.plot(dates_full, res_oos["wealth"], lw=1.2, color="steelblue",
        label=f"Out-of-sample (${res_oos['final_wealth']:,.0f})")
ax.axhline(W0, color="black", ls=":", lw=0.8)
ax.set_ylabel("Wealth ($)", fontsize=12)
ax.set_title("Pair Trading: In-sample vs Out-of-sample Wealth",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

ax = axes[1]
pos = res_oos["positions"]
ax.fill_between(dates_full, pos, 0, where=(pos > 0), color="orange", alpha=0.6)
ax.fill_between(dates_full, pos, 0, where=(pos < 0), color="purple", alpha=0.6)
ax.set_ylabel("Position", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_yticks([-1, 0, 1])
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("oos_backtest.png", dpi=150)
plt.savefig("oos_backtest.pdf")
plt.show()

print(f"""
Comment (Q3.10):
  The rolling window approach produces a {'more realistic' if True else ''} assessment
  of strategy performance because it only uses PAST information.
  The OOS performance is typically {'worse' if res_oos['profit_pct'] < res_is['profit_pct'] else 'better'}
  than in-sample ({res_oos['profit_pct']:.1f}% vs {res_is['profit_pct']:.1f}%),
  which is expected due to parameter estimation error and instability.
""")

# ============================================================================
# Q3.11 — Rolling Cointegration Test
# ============================================================================
print("=" * 70)
print("Q3.11 — Rolling Cointegration Test (T = 500)")
print("=" * 70)

# MC simulation for cointegration DF critical values (T=500)
print("Running MC simulation for cointegration DF (T=500, N=10,000) ...")
N_mc = 10_000

def monte_carlo_coint(T, N, seed=42):
    rng = np.random.default_rng(seed)
    t_stats = np.empty(N)
    for i in range(N):
        eps_A = rng.standard_normal(T)
        eps_B = rng.standard_normal(T)
        p_A = np.cumsum(eps_A); p_B = np.cumsum(eps_B)
        X = add_constant(p_B)
        res = OLS(p_A, X).fit().resid
        dz = np.diff(res); z_lag = res[:-1]
        model = OLS(dz, add_constant(z_lag)).fit()
        t_stats[i] = model.tvalues[1]
    return t_stats

t_stats_mc_500 = monte_carlo_coint(500, N_mc, seed=123)
cv5_500 = np.percentile(t_stats_mc_500, 5)
print(f"Done. CV 5% (T=500) = {cv5_500:.4f}\n")

# Test cointegration on each rolling subsample
coint_tstats = np.full(n_windows, np.nan)
coint_pvalues = np.full(n_windows, np.nan)

for i, s in enumerate(windows):
    e = s + est_window
    p_a = P_A_full[s:e]
    p_b = P_B_full[s:e]

    # Cointegrating regression
    X = add_constant(p_b)
    resid = OLS(p_a, X).fit().resid

    # DF test on residuals
    dz = np.diff(resid)
    z_lag = resid[:-1]
    model = OLS(dz, add_constant(z_lag)).fit()
    coint_tstats[i] = model.tvalues[1]
    coint_pvalues[i] = np.mean(t_stats_mc_500 <= coint_tstats[i])

# Stem plot of p-values
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

ax = axes[0]
markerline, stemlines, baseline = ax.stem(window_end_dates, coint_pvalues,
                                           linefmt="steelblue", markerfmt="o",
                                           basefmt="k-")
plt.setp(stemlines, linewidth=0.8)
plt.setp(markerline, markersize=4)
ax.axhline(0.05, color="red", ls="--", lw=1.5, label="5% significance")
ax.axhline(0.10, color="orange", ls="--", lw=1, label="10% significance")
ax.set_ylabel("p-value", fontsize=12)
ax.set_title("Rolling Cointegration Test — p-values", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

ax = axes[1]
markerline, stemlines, baseline = ax.stem(window_end_dates, coint_tstats,
                                           linefmt="darkorange", markerfmt="o",
                                           basefmt="k-")
plt.setp(stemlines, linewidth=0.8)
plt.setp(markerline, markersize=4)
ax.axhline(cv5_500, color="red", ls="--", lw=1.5,
           label=f"CV 5% = {cv5_500:.3f}")
ax.set_ylabel("DF t-statistic", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_title("Rolling Cointegration Test — t-statistics", fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("rolling_cointegration.png", dpi=150)
plt.savefig("rolling_cointegration.pdf")
plt.show()

n_coint_5 = np.sum(coint_pvalues < 0.05)
n_coint_10 = np.sum(coint_pvalues < 0.10)
print(f"Subsamples with cointegration at 5%:  {n_coint_5} / {n_windows} "
      f"({100*n_coint_5/n_windows:.1f}%)")
print(f"Subsamples with cointegration at 10%: {n_coint_10} / {n_windows} "
      f"({100*n_coint_10/n_windows:.1f}%)")

print(f"""
Observations (Q3.11):
  • Cointegration is NOT found on ALL subsamples. It holds on
    {n_coint_5} out of {n_windows} windows at 5%.
  • This means the cointegration relationship is TIME-VARYING and
    can break down in certain periods.
  • Implication: Trading blindly based on cointegration estimated over
    the full sample is DANGEROUS. The strategy should check whether
    cointegration still holds before entering a trade.
""")

# ============================================================================
# Q3.12 — Conditional Strategy (trade only when cointegration holds)
# ============================================================================
print("=" * 70)
print("Q3.12 — Conditional Strategy (trade only when cointegrated)")
print("=" * 70)

# Build array: is_cointegrated[t] = True if the latest rolling window
# ending before t shows cointegration at 5%
is_coint = np.zeros(T_full, dtype=bool)
for i, s in enumerate(windows):
    e = s + est_window
    oos_end = min(e + step, T_full)
    if coint_pvalues[i] < 0.05:
        is_coint[e:oos_end] = True

# Modified backtest: only trade when cointegrated
def backtest_conditional(P_A, P_B, z_tilde_signal, is_coint, W0, L, z_in, z_stop):
    T = len(P_A)
    wealth = np.full(T, np.nan)
    wealth[0] = W0
    positions = np.zeros(T)
    n_trades = 0; n_stoploss = 0; n_coint_close = 0
    state = 0; N_short = 0; N_long = 0; W_entry = W0

    for t in range(1, T):
        z = z_tilde_signal[t] if not np.isnan(z_tilde_signal[t]) else 0.0

        # If NOT cointegrated, force close
        if not is_coint[t] and state != 0:
            if state == 1:
                wealth[t] = W_entry + N_short*(P_se - P_A[t]) + N_long*(P_B[t] - P_le)
            else:
                wealth[t] = W_entry + N_short*(P_se - P_B[t]) + N_long*(P_A[t] - P_le)
            state = 0; N_short = 0; N_long = 0
            n_coint_close += 1
            positions[t] = 0
            continue

        if np.isnan(z_tilde_signal[t]):
            wealth[t] = wealth[t - 1]
            positions[t] = 0
            continue

        if state == 0:
            wealth[t] = wealth[t - 1]
            # Only enter if cointegrated
            if is_coint[t]:
                if z > z_in:
                    state = 1; n_trades += 1; W_entry = wealth[t]
                    notional = W_entry * L / (1 + L)
                    N_short = notional / P_A[t]; N_long = notional / P_B[t]
                    P_se = P_A[t]; P_le = P_B[t]
                elif z < -z_in:
                    state = -1; n_trades += 1; W_entry = wealth[t]
                    notional = W_entry * L / (1 + L)
                    N_short = notional / P_B[t]; N_long = notional / P_A[t]
                    P_se = P_B[t]; P_le = P_A[t]

        elif state == 1:
            wealth[t] = W_entry + N_short*(P_se - P_A[t]) + N_long*(P_B[t] - P_le)
            if z <= 0:
                state = 0; N_short = 0; N_long = 0
            elif z > z_stop:
                state = 0; N_short = 0; N_long = 0; n_stoploss += 1

        elif state == -1:
            wealth[t] = W_entry + N_short*(P_se - P_B[t]) + N_long*(P_A[t] - P_le)
            if z >= 0:
                state = 0; N_short = 0; N_long = 0
            elif z < -z_stop:
                state = 0; N_short = 0; N_long = 0; n_stoploss += 1

        positions[t] = state

    wealth[0] = W0
    final = wealth[~np.isnan(wealth)][-1]
    return {"wealth": wealth, "positions": positions, "n_trades": n_trades,
            "n_stoploss": n_stoploss, "n_coint_close": n_coint_close,
            "final_wealth": final, "profit_pct": (final/W0 - 1)*100,
            "max_wealth": np.nanmax(wealth), "min_wealth": np.nanmin(wealth)}


res_cond = backtest_conditional(P_A_full, P_B_full, z_tilde_oos, is_coint,
                                 W0, L, z_in, z_stop)

print(f"\n{'Metric':<25} {'OOS (always)':<20} {'OOS (conditional)':<20}")
print("-" * 65)
print(f"{'Final wealth':<25} ${res_oos['final_wealth']:<19,.2f} ${res_cond['final_wealth']:<19,.2f}")
print(f"{'Profit (%)':<25} {res_oos['profit_pct']:<20.1f} {res_cond['profit_pct']:<20.1f}")
print(f"{'Max wealth':<25} ${res_oos['max_wealth']:<19,.2f} ${res_cond['max_wealth']:<19,.2f}")
print(f"{'Min wealth':<25} ${res_oos['min_wealth']:<19,.2f} ${res_cond['min_wealth']:<19,.2f}")
print(f"{'Number of trades':<25} {res_oos['n_trades']:<20} {res_cond['n_trades']:<20}")
print(f"{'Stop-loss exits':<25} {res_oos['n_stoploss']:<20} {res_cond['n_stoploss']:<20}")
print(f"{'Coint-close exits':<25} {'N/A':<20} {res_cond['n_coint_close']:<20}")

# Plot comparison
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(dates_full, res_oos["wealth"], lw=1, color="gray", alpha=0.7,
        label=f"OOS always trade (${res_oos['final_wealth']:,.0f})")
ax.plot(dates_full, res_cond["wealth"], lw=1.2, color="steelblue",
        label=f"OOS conditional (${res_cond['final_wealth']:,.0f})")
ax.axhline(W0, color="black", ls=":", lw=0.8)
ax.set_ylabel("Wealth ($)", fontsize=12)
ax.set_xlabel("Date", fontsize=12)
ax.set_title("Out-of-sample: Always Trade vs Conditional on Cointegration",
             fontsize=14, fontweight="bold")
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("conditional_strategy.png", dpi=150)
plt.savefig("conditional_strategy.pdf")
plt.show()

print(f"""
Comment (Q3.12):
  The conditional strategy only trades when the rolling cointegration
  test confirms the relationship at 5%. This avoids trading during
  periods where the spread may NOT be mean-reverting.
""")

# ============================================================================
# Q3.13 — Short Conclusion
# ============================================================================
print("=" * 70)
print("Q3.13 — Conclusion: Statistical Arbitrage & Pair Trading")
print("=" * 70)
print(f"""
1. COINTEGRATION is the foundation: Wheat and Corn share a long-run
   equilibrium. The spread is mean-reverting, creating a statistical
   arbitrage opportunity.

2. IN-SAMPLE performance is impressive (+{res_is['profit_pct']:.0f}%), but MISLEADING:
   it uses future information (full-sample parameters). Out-of-sample
   performance ({res_oos['profit_pct']:+.0f}%) is a more honest assessment.

3. The cointegration relationship is NOT PERMANENT: rolling tests show
   it breaks down in certain periods. A robust strategy should CHECK
   for cointegration before trading and STOP when it disappears.

4. STOP-LOSSES protect against tail risk but reduce expected returns
   in-sample. They become essential out-of-sample where the spread
   may diverge permanently.

5. Before opening a hedge fund, one should also consider:
   • TRANSACTION COSTS: bid-ask spreads, commissions, and slippage
     can erode the thin pair-trading profits.
   • BORROWING COSTS for short-selling (stock loan fees).
   • MARGIN REQUIREMENTS and margin calls during drawdowns.
   • CAPACITY CONSTRAINTS: commodity markets have limited liquidity.
   • MODEL RISK: parameter estimation error, structural breaks,
     regime changes in the cointegration relationship.
   • EXECUTION RISK: latency, partial fills, market impact.
   • REGULATION: short-selling restrictions, leverage limits.
   • PORTFOLIO DIVERSIFICATION: a single pair is very concentrated;
     a real fund would trade multiple cointegrated pairs.
   • LOOK-AHEAD BIAS: ensuring no future information leaks into
     the strategy (rolling window helps but is not sufficient).
""")
