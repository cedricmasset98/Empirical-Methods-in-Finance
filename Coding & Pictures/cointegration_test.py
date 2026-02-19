import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import permutations
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

np.random.seed(42)

# ============================================================================
# Load data & compute log-prices
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)

adj_close_cols = [col for col in df.columns if "Adj Close" in col]
df_adj = df[adj_close_cols].copy()
rename_map = {col: col.replace("_Adj Close", "") for col in adj_close_cols}
df_adj = df_adj.rename(columns=rename_map)

df_log = np.log(df_adj)
T = len(df_log)
tickers = list(df_log.columns)

print(f"Sample size T = {T}")
print(f"Commodities: {tickers}\n")

# ============================================================================
# Reproduce Monte Carlo cointegration DF distribution (T = 2030)
# ============================================================================
N = 10_000

def monte_carlo_cointegration(T, N, seed=42):
    rng = np.random.default_rng(seed)
    t_stats = np.empty(N)
    for i in range(N):
        eps_A = rng.standard_normal(T)
        eps_B = rng.standard_normal(T)
        p_A = np.cumsum(eps_A)
        p_B = np.cumsum(eps_B)
        X_coint = add_constant(p_B)
        model_coint = OLS(p_A, X_coint).fit()
        z_hat = model_coint.resid
        dz = np.diff(z_hat)
        z_lag = z_hat[:-1]
        X_df = add_constant(z_lag)
        model_df = OLS(dz, X_df).fit()
        t_stats[i] = model_df.tvalues[1]
    return t_stats

print("Running Monte Carlo simulation (N={:,}, T={}) ...".format(N, T))
t_stats_mc = monte_carlo_cointegration(T, N)
print("Done.\n")

cv_10 = np.percentile(t_stats_mc, 10)
cv_5  = np.percentile(t_stats_mc, 5)
cv_1  = np.percentile(t_stats_mc, 1)

print(f"Cointegration DF critical values (T = {T}):")
print(f"  10% : {cv_10:.4f}    5% : {cv_5:.4f}    1% : {cv_1:.4f}\n")

# ============================================================================
# Q2.2 & Q2.3 — Test cointegration for ALL pairs (both directions)
# ============================================================================
print("=" * 95)
print("Q2.2 & Q2.3 — Engle-Granger Cointegration Tests (all pairs, both directions)")
print("=" * 95)
print(f"\n{'Pair (A→B)':<16} {'α̂':<10} {'β̂':<10} {'R²':<8} "
      f"{'t(φ̂-1)':<10} {'p-value':<10} {'Decision (5%)'}")
print("-" * 95)

results = []

for A, B in permutations(tickers, 2):
    p_A = df_log[A].values
    p_B = df_log[B].values

    # Step 1: cointegrating regression  p_A = α + β·p_B + z
    X_coint = add_constant(p_B)
    model_coint = OLS(p_A, X_coint).fit()
    alpha_hat = model_coint.params[0]
    beta_hat  = model_coint.params[1]
    r_squared = model_coint.rsquared
    z_hat = model_coint.resid

    # Step 2: DF test on residuals
    dz = np.diff(z_hat)
    z_lag = z_hat[:-1]
    X_df = add_constant(z_lag)
    model_df = OLS(dz, X_df).fit()
    t_stat = model_df.tvalues[1]

    # Empirical p-value from MC distribution
    p_value = np.mean(t_stats_mc <= t_stat)

    # Decision
    if t_stat < cv_1:
        decision = "Reject H₀ (1%) ✓✓✓"
        cointegrated = True
    elif t_stat < cv_5:
        decision = "Reject H₀ (5%) ✓✓"
        cointegrated = True
    elif t_stat < cv_10:
        decision = "Reject H₀ (10%) ✓"
        cointegrated = True
    else:
        decision = "Fail to reject H₀ ✗"
        cointegrated = False

    results.append({
        "A": A, "B": B,
        "alpha": alpha_hat, "beta": beta_hat,
        "R2": r_squared,
        "t_stat": t_stat, "p_value": p_value,
        "cointegrated": cointegrated,
        "decision": decision
    })

    print(f"{A+'→'+B:<16} {alpha_hat:<10.4f} {beta_hat:<10.4f} {r_squared:<8.4f} "
          f"{t_stat:<10.4f} {p_value:<10.4f} {decision}")

print("-" * 95)

# ============================================================================
# Summary: which pairs are cointegrated?
# ============================================================================
df_results = pd.DataFrame(results)
coint_pairs = df_results[df_results["cointegrated"]]

print("\n" + "=" * 70)
print("Summary — Cointegrated pairs at 5% level:")
print("=" * 70)

if len(coint_pairs) == 0:
    print("  No cointegrated pairs found at 5%.")
    # Check 10%
    coint_10 = df_results[df_results["t_stat"] < cv_10]
    if len(coint_10) > 0:
        print("\n  Pairs cointegrated at 10% level:")
        for _, row in coint_10.iterrows():
            print(f"    {row['A']}→{row['B']}:  t = {row['t_stat']:.4f},  "
                  f"p = {row['p_value']:.4f}")
else:
    for _, row in coint_pairs.iterrows():
        print(f"  {row['A']}→{row['B']}:  t = {row['t_stat']:.4f},  "
              f"p = {row['p_value']:.4f},  {row['decision']}")

# ============================================================================
# Q2.3 — Comment on α̂ and β̂
# ============================================================================
print("\n" + "=" * 70)
print("Q2.3 — Comments on α̂ and β̂")
print("=" * 70)
print("""
The cointegrating regression is:  p_A = α + β · p_B + z

• β̂ (hedge ratio): represents the number of units of asset B's log-price
  needed to replicate one unit of asset A's log-price. It defines the
  cointegrating vector [1, -β]. A β̂ close to 1 means the two assets
  move nearly one-for-one in log-price terms.

• α̂ (intercept): captures the constant spread between the two log-price
  series. It represents the long-run equilibrium difference.

• For pair trading: β̂ determines how much of asset B to trade against
  asset A. The spread z_t = p_A - α̂ - β̂·p_B should be mean-reverting
  if the pair is truly cointegrated.
""")

# ============================================================================
# Q2.4 — Most strongly cointegrated pair
# ============================================================================
print("=" * 70)
print("Q2.4 — Most Strongly Cointegrated Pair")
print("=" * 70)

# The most strongly cointegrated pair has the most negative t-statistic
best = df_results.loc[df_results["t_stat"].idxmin()]
print(f"\n  Most strongly cointegrated pair:  {best['A']} → {best['B']}")
print(f"  t-statistic:  {best['t_stat']:.4f}")
print(f"  p-value:      {best['p_value']:.4f}")
print(f"  β̂ = {best['beta']:.4f},  α̂ = {best['alpha']:.4f}")
print(f"  Decision:     {best['decision']}")

pair_A = best["A"]
pair_B = best["B"]

print(f"""
Economic intuition:
  {pair_A} and {pair_B} are the most strongly cointegrated because they share
  fundamental economic drivers — both are agricultural commodities whose prices
  are influenced by similar supply-side factors (weather, crop cycles, arable
  land allocation) and demand-side factors (feed/food demand, biofuel policies),
  creating a long-run equilibrium relationship between their prices.
""")

# ============================================================================
# Q2.5 — Plot p_A and α̂ + β̂·p_B for the best pair
# ============================================================================
print("=" * 70)
print(f"Q2.5 — Time Series Plot:  {pair_A}  vs  α̂ + β̂·{pair_B}")
print("=" * 70)

alpha_best = best["alpha"]
beta_best  = best["beta"]

p_A_series = df_log[pair_A]
fitted_B   = alpha_best + beta_best * df_log[pair_B]

fig, ax = plt.subplots(figsize=(14, 7))

ax.plot(p_A_series.index, p_A_series.values, linewidth=1.3,
        color="steelblue", label=f"$p^A$ = log({pair_A})")
ax.plot(fitted_B.index, fitted_B.values, linewidth=1.3,
        color="darkorange", label=f"$\\hat{{\\alpha}} + \\hat{{\\beta}} \\cdot p^B$"
        f"  (α̂={alpha_best:.3f}, β̂={beta_best:.3f})")

ax.set_title(f"Cointegrated Pair: {pair_A} vs {pair_B}\n"
             f"Log-price of {pair_A} and fitted value from {pair_B}",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Log-Price", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("cointegrated_pair_plot.png", dpi=150)
plt.savefig("cointegrated_pair_plot.pdf")
plt.show()

# Also plot the spread
fig2, ax2 = plt.subplots(figsize=(14, 4))
spread = p_A_series - fitted_B
ax2.plot(spread.index, spread.values, linewidth=1, color="green")
ax2.axhline(0, color="red", ls="--", lw=1)
ax2.axhline(spread.mean(), color="blue", ls=":", lw=1, label=f"Mean = {spread.mean():.4f}")
ax2.axhline(spread.mean() + 2 * spread.std(), color="gray", ls=":", lw=0.8)
ax2.axhline(spread.mean() - 2 * spread.std(), color="gray", ls=":", lw=0.8)
ax2.fill_between(spread.index,
                  spread.mean() - 2 * spread.std(),
                  spread.mean() + 2 * spread.std(),
                  alpha=0.1, color="gray", label="±2σ band")
ax2.set_title(f"Spread (residuals): $z_t = p^{{{pair_A}}} - \\hat{{\\alpha}} "
              f"- \\hat{{\\beta}} \\cdot p^{{{pair_B}}}$",
              fontsize=14, fontweight="bold")
ax2.set_xlabel("Date", fontsize=12)
ax2.set_ylabel("Spread $z_t$", fontsize=12)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("spread_plot.png", dpi=150)
plt.savefig("spread_plot.pdf")
plt.show()

print("\nPlots saved: cointegrated_pair_plot.png, spread_plot.png")
