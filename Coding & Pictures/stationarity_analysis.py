import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

np.random.seed(42)

# ============================================================================
# Load data to get T (sample size)
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)
T = len(df)
print(f"Sample size T = {T}")

# ============================================================================
# Q1.1 — Null and Alternative Hypotheses
# ============================================================================
print("\n" + "=" * 70)
print("Q1.1 — Null and Alternative Hypotheses")
print("=" * 70)
print("""
The AR(1) model is:  p_t = μ + φ·p_{t-1} + ε_t

The Dickey-Fuller test hypotheses are:

   H₀ : φ = 1   (unit root → the series is non-stationary / random walk)
   H₁ : φ < 1   (the series is stationary)

Intuition behind H₀:
- Under H₀ (φ = 1), the log-price follows a random walk: p_t = μ + p_{t-1} + ε_t.
  Shocks have a permanent effect and the variance grows without bound over time.
  There is no mean-reversion: the series drifts away and never returns
  to any long-run equilibrium level.

- Under H₁ (φ < 1), the process is mean-reverting (stationary):
  deviations from the long-run mean μ/(1-φ) are temporary, and shocks
  dissipate over time. The series fluctuates around a constant mean
  with finite variance.
""")

# ============================================================================
# Q1.2 — Decision Rule
# ============================================================================
print("=" * 70)
print("Q1.2 — Decision Rule")
print("=" * 70)
print("""
To implement the test we reparametrise the model. Subtracting p_{t-1}:

   Δp_t = μ + (φ - 1)·p_{t-1} + ε_t  =  μ + γ·p_{t-1} + ε_t

where γ = φ - 1.  The hypotheses become:

   H₀ : γ = 0    vs.    H₁ : γ < 0

Procedure:
  1. Run the OLS regression of Δp_t on a constant and p_{t-1}.
  2. Compute the t-statistic:  t(γ̂) = γ̂ / se(γ̂)
  3. Compare t(γ̂) to the DF critical values (NOT the standard Normal
     quantiles, because under H₀ the regressor is I(1) and the
     t-statistic follows the Dickey-Fuller distribution).

Decision:
  - If t(γ̂) < critical value  →  reject H₀  →  the series is stationary.
  - If t(γ̂) ≥ critical value  →  fail to reject H₀  →  the series is
    non-stationary (unit root).

Fuller (1976) critical values:  -2.58 (10%),  -2.89 (5%),  -3.51 (1%).
""")

# ============================================================================
# Q1.3 — Why simulate a random walk?
# ============================================================================
print("=" * 70)
print("Q1.3 — Why simulate a random walk?")
print("=" * 70)
print("""
We simulate a random walk because:

Under H₀ (φ = 1), the data-generating process IS a random walk.
To find the critical values of the DF test, we need the distribution
of the t-statistic t(φ̂ - 1) UNDER THE NULL.

The key difficulty is that, under H₀, the OLS t-statistic does NOT
follow the standard Student-t or Normal distribution. It follows a
non-standard distribution (the Dickey-Fuller distribution) that depends
on the sample size T.

By simulating many (N = 10,000) random walks of length T, estimating
the AR(1) model on each, and collecting the t-statistics, we build an
empirical approximation of this distribution for our specific T.
The quantiles of this empirical distribution give us the critical values.
""")

# ============================================================================
# Q1.4 & Q1.5 — Monte Carlo Simulation for T = 2030 (sample size)
# ============================================================================
print("=" * 70)
print("Q1.4 & Q1.5 — Monte Carlo Simulation  (T = {})".format(T))
print("=" * 70)

N = 10_000  # number of replications


def monte_carlo_df(T, N, seed=42):
    """
    Monte Carlo simulation of the Dickey-Fuller t-statistic.
    
    For each replication i = 1, ..., N:
      1. Simulate T errors ε ~ N(0,1)
      2. Build a random walk  p_t = p_{t-1} + ε_t  (with p_0 = 0)
      3. Estimate  Δp_t = μ + γ·p_{t-1} + ε_t  by OLS
      4. Store t(γ̂)
    
    Returns array of N t-statistics.
    """
    rng = np.random.default_rng(seed)
    t_stats = np.empty(N)

    for i in range(N):
        # Step 1: simulate T error terms
        eps = rng.standard_normal(T)

        # Step 2: random walk (cumulative sum of shocks)
        p = np.cumsum(eps)  # length T, p[0] = eps[0]

        # Step 3: OLS  Δp_t = μ + γ · p_{t-1} + ε_t
        dp = np.diff(p)            # Δp_t = p_t - p_{t-1}, length T-1
        p_lag = p[:-1]             # p_{t-1}, length T-1
        X = add_constant(p_lag)    # [1, p_{t-1}]
        model = OLS(dp, X).fit()

        # Step 4: t-statistic for γ (coefficient index 1)
        t_stats[i] = model.tvalues[1]

    return t_stats


t_stats_T = monte_carlo_df(T, N)

# --- Histogram (Q1.4) ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(t_stats_T, bins=80, density=True, color="steelblue", edgecolor="white",
        alpha=0.85, label=f"Empirical DF dist. (T={T})")

# Overlay a standard Normal for comparison
x_grid = np.linspace(-5, 3, 300)
ax.plot(x_grid, (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid ** 2),
        "r-", lw=2, label="Standard Normal N(0,1)")

ax.set_title(f"Distribution of $t(\\hat{{\\phi}}^{{(i)}} - 1)$ under $H_0$  —  "
             f"N = {N:,}, T = {T}", fontsize=14, fontweight="bold")
ax.set_xlabel("$t(\\hat{\\phi} - 1)$", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("histogram_df_T2030.png", dpi=150)
plt.savefig("histogram_df_T2030.pdf")
plt.show()

print("""
Observations (Q1.4):
  • The empirical distribution of t(φ̂ - 1) is shifted to the LEFT
    relative to the standard Normal N(0,1).
  • It has a longer left tail and is slightly skewed.
  • This confirms that using standard Normal critical values (e.g. -1.645
    at 5%) would lead to OVER-REJECTION of H₀. The DF critical values
    are more negative (e.g. ≈ -2.89 at 5%).
  • The distribution represents the sampling distribution of the
    t-statistic for φ̂ - 1 when the true DGP is a random walk (φ = 1).
""")

# --- Critical values (Q1.5) ---
cv_10 = np.percentile(t_stats_T, 10)
cv_5  = np.percentile(t_stats_T, 5)
cv_1  = np.percentile(t_stats_T, 1)

print(f"Critical values of the DF test (T = {T}, N = {N:,}):")
print(f"  10% :  {cv_10:.4f}")
print(f"   5% :  {cv_5:.4f}")
print(f"   1% :  {cv_1:.4f}")
print()
print("Fuller (1976) reference values:  -2.58 (10%),  -2.89 (5%),  -3.51 (1%)")

# ============================================================================
# Q1.6 — Redo for T = 500
# ============================================================================
print("\n" + "=" * 70)
print("Q1.6 — Monte Carlo Simulation  (T = 500)")
print("=" * 70)

T_500 = 500
t_stats_500 = monte_carlo_df(T_500, N, seed=123)

cv_10_500 = np.percentile(t_stats_500, 10)
cv_5_500  = np.percentile(t_stats_500, 5)
cv_1_500  = np.percentile(t_stats_500, 1)

print(f"\nCritical values of the DF test (T = 500, N = {N:,}):")
print(f"  10% :  {cv_10_500:.4f}")
print(f"   5% :  {cv_5_500:.4f}")
print(f"   1% :  {cv_1_500:.4f}")

# --- Histogram for T = 500 ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(t_stats_500, bins=80, density=True, color="darkorange", edgecolor="white",
        alpha=0.85, label=f"Empirical DF dist. (T=500)")

ax.plot(x_grid, (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid ** 2),
        "r-", lw=2, label="Standard Normal N(0,1)")

ax.set_title(f"Distribution of $t(\\hat{{\\phi}}^{{(i)}} - 1)$ under $H_0$  —  "
             f"N = {N:,}, T = 500", fontsize=14, fontweight="bold")
ax.set_xlabel("$t(\\hat{\\phi} - 1)$", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("histogram_df_T500.png", dpi=150)
plt.savefig("histogram_df_T500.pdf")
plt.show()

# --- Comparison table ---
print("\n" + "=" * 70)
print("Summary — Comparison of critical values")
print("=" * 70)
print(f"{'Level':<10} {'Fuller (1976)':<16} {'T = {}':<16} {'T = 500':<16}".format(T))
print("-" * 58)
print(f"{'10%':<10} {-2.58:<16.4f} {cv_10:<16.4f} {cv_10_500:<16.4f}")
print(f"{'5%':<10} {-2.89:<16.4f} {cv_5:<16.4f} {cv_5_500:<16.4f}")
print(f"{'1%':<10} {-3.51:<16.4f} {cv_1:<16.4f} {cv_1_500:<16.4f}")
