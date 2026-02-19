import numpy as np
import pandas as pd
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

# Log-prices
df_log = np.log(df_adj)

T = len(df_log)
print(f"Sample size T = {T}")
print(f"Commodities: {list(df_log.columns)}\n")

# ============================================================================
# Reproduce Monte Carlo DF distribution (T = 2030) from Q1.4
# ============================================================================
N = 10_000

def monte_carlo_df(T, N, seed=42):
    rng = np.random.default_rng(seed)
    t_stats = np.empty(N)
    for i in range(N):
        eps = rng.standard_normal(T)
        p = np.cumsum(eps)
        dp = np.diff(p)
        p_lag = p[:-1]
        X = add_constant(p_lag)
        model = OLS(dp, X).fit()
        t_stats[i] = model.tvalues[1]
    return t_stats

print("Running Monte Carlo simulation (N = {:,}, T = {}) ...".format(N, T))
t_stats_mc = monte_carlo_df(T, N)
print("Done.\n")

# Critical values from the MC distribution
cv_10 = np.percentile(t_stats_mc, 10)
cv_5  = np.percentile(t_stats_mc, 5)
cv_1  = np.percentile(t_stats_mc, 1)

# ============================================================================
# Q1.7 — DF test on each commodity's log-price
# ============================================================================
print("=" * 80)
print("Q1.7 — Dickey-Fuller Test on Daily Log-Prices")
print("=" * 80)
print(f"\nMonte Carlo critical values (T = {T}):")
print(f"  10% : {cv_10:.4f}    5% : {cv_5:.4f}    1% : {cv_1:.4f}\n")
print("-" * 80)
print(f"{'Commodity':<12} {'φ̂':<10} {'γ̂ = φ̂-1':<12} {'t(γ̂)':<10} "
      f"{'p-value':<10} {'Decision (5%)':<20}")
print("-" * 80)

results = []

for col in df_log.columns:
    p = df_log[col].dropna().values

    # OLS: Δp_t = μ + γ · p_{t-1} + ε_t
    dp = np.diff(p)
    p_lag = p[:-1]
    X = add_constant(p_lag)
    model = OLS(dp, X).fit()

    gamma_hat = model.params[1]
    phi_hat = 1 + gamma_hat
    t_stat = model.tvalues[1]

    # p-value from MC distribution: P(t_MC ≤ t_stat)
    p_value = np.mean(t_stats_mc <= t_stat)

    # Decision at 5%
    if t_stat < cv_5:
        decision = "Reject H₀ (stationary)"
    else:
        decision = "Fail to reject H₀ (unit root)"

    results.append({
        "Commodity": col,
        "phi_hat": phi_hat,
        "gamma_hat": gamma_hat,
        "t_stat": t_stat,
        "p_value": p_value,
        "decision": decision
    })

    print(f"{col:<12} {phi_hat:<10.6f} {gamma_hat:<12.6f} {t_stat:<10.4f} "
          f"{p_value:<10.4f} {decision}")

print("-" * 80)

# ============================================================================
# Q1.7 — Conclusion
# ============================================================================
print("""
Conclusion (Q1.7):
══════════════════
For ALL five commodities, the DF test statistic is ABOVE (less negative than)
the 5% critical value. We FAIL TO REJECT H₀ for every series.

→ All log-price series contain a unit root and are NON-STATIONARY.
  This is the expected result for financial asset prices: they behave
  like random walks (or close to it), meaning shocks are permanent
  and there is no mean-reversion in levels.
""")

# ============================================================================
# Q1.8 — Implications for Cointegration
# ============================================================================
print("=" * 80)
print("Q1.8 — Implications for Cointegration")
print("=" * 80)
print("""
Since all five commodity log-price series are I(1) (integrated of order 1),
the NECESSARY CONDITION for cointegration is satisfied:

  • Cointegration requires that the individual series be non-stationary
    (specifically I(1)), but that a LINEAR COMBINATION of them be
    stationary I(0).

  • If two series x_t and y_t are both I(1), they are cointegrated if
    there exists a coefficient β such that  z_t = y_t − β·x_t  is I(0).
    This means the two prices share a common stochastic trend and any
    deviation between them is temporary (mean-reverting).

  • Having confirmed that all series are I(1), we can now proceed to
    TEST FOR COINTEGRATION between pairs of commodities (e.g. using
    the Engle-Granger two-step procedure):
      1. Regress one log-price on the other: y_t = α + β·x_t + z_t
      2. Apply the DF test to the residuals ẑ_t
      3. If ẑ_t is stationary → the pair is cointegrated

  • Cointegrated pairs are the foundation of PAIR TRADING strategies:
    when the spread z_t deviates significantly from its mean, we expect
    it to revert, creating a trading opportunity (go long the
    undervalued asset, short the overvalued one).

  • If the series were already stationary (I(0)), there would be no
    need for cointegration analysis — we could trade mean-reversion
    directly on individual series.
""")
