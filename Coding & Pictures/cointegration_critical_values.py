import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant

np.random.seed(42)

# ============================================================================
# Load data to get T
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)
T = len(df)
print(f"Sample size T = {T}")

N = 10_000  # number of Monte Carlo replications

# ============================================================================
# Monte Carlo simulation for Engle-Granger cointegration test
# ============================================================================
def monte_carlo_cointegration(T, N, seed=42):
    """
    Monte Carlo simulation for the cointegration DF test.

    For each replication i = 1, ..., N:
      1. Simulate two INDEPENDENT random walks p_A and p_B of length T
      2. Regress p_A on p_B:  p_A = α + β·p_B + z  →  get residuals ẑ
      3. Run DF test on ẑ:  Δẑ_t = μ + (φ-1)·ẑ_{t-1} + ε_t
      4. Store t(φ̂ - 1)

    Under no cointegration (independent RWs), residuals should be I(1).
    """
    rng = np.random.default_rng(seed)
    t_stats = np.empty(N)

    for i in range(N):
        # Step 1: two independent random walks
        eps_A = rng.standard_normal(T)
        eps_B = rng.standard_normal(T)
        p_A = np.cumsum(eps_A)
        p_B = np.cumsum(eps_B)

        # Step 2: regress p_A on p_B  →  residuals
        X_coint = add_constant(p_B)
        model_coint = OLS(p_A, X_coint).fit()
        z_hat = model_coint.resid

        # Step 3: DF test on residuals
        dz = np.diff(z_hat)
        z_lag = z_hat[:-1]
        X_df = add_constant(z_lag)
        model_df = OLS(dz, X_df).fit()

        # Step 4: t-statistic for (φ - 1)
        t_stats[i] = model_df.tvalues[1]

    return t_stats


# ============================================================================
# Q2.1 — Simulation for T = 2030 (our sample size)
# ============================================================================
print("\n" + "=" * 70)
print(f"Q2.1 — Cointegration DF Critical Values  (T = {T}, N = {N:,})")
print("=" * 70)
print("\nRunning Monte Carlo simulation ...")
t_stats_coint = monte_carlo_cointegration(T, N)
print("Done.\n")

# Critical values
cv_10 = np.percentile(t_stats_coint, 10)
cv_5  = np.percentile(t_stats_coint, 5)
cv_1  = np.percentile(t_stats_coint, 1)

print(f"Critical values (T = {T}):")
print(f"  10% :  {cv_10:.4f}")
print(f"   5% :  {cv_5:.4f}")
print(f"   1% :  {cv_1:.4f}")
print(f"\nPhillips & Ouliaris (1988) reference (T=100):  "
      f"-3.07 (10%),  -3.37 (5%),  -3.96 (1%)")

# --- Histogram ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(t_stats_coint, bins=80, density=True, color="steelblue",
        edgecolor="white", alpha=0.85,
        label=f"Cointegration DF dist. (T={T})")

x_grid = np.linspace(-6, 3, 300)
ax.plot(x_grid, (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid ** 2),
        "r-", lw=2, label="Standard Normal N(0,1)")

# Mark critical values
for pct, cv, color in [(10, cv_10, "green"), (5, cv_5, "orange"), (1, cv_1, "red")]:
    ax.axvline(cv, color=color, ls="--", lw=1.5, label=f"CV {pct}% = {cv:.3f}")

ax.set_title(f"Cointegration DF distribution under $H_0$ (no cointegration)\n"
             f"N = {N:,}, T = {T}", fontsize=14, fontweight="bold")
ax.set_xlabel("$t(\\hat{\\phi} - 1)$", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("histogram_coint_df_T2030.png", dpi=150)
plt.savefig("histogram_coint_df_T2030.pdf")
plt.show()

# ============================================================================
# Redo for T = 500
# ============================================================================
print("\n" + "=" * 70)
print(f"Cointegration DF Critical Values  (T = 500, N = {N:,})")
print("=" * 70)
print("\nRunning Monte Carlo simulation ...")
t_stats_coint_500 = monte_carlo_cointegration(500, N, seed=123)
print("Done.\n")

cv_10_500 = np.percentile(t_stats_coint_500, 10)
cv_5_500  = np.percentile(t_stats_coint_500, 5)
cv_1_500  = np.percentile(t_stats_coint_500, 1)

print(f"Critical values (T = 500):")
print(f"  10% :  {cv_10_500:.4f}")
print(f"   5% :  {cv_5_500:.4f}")
print(f"   1% :  {cv_1_500:.4f}")

# --- Histogram for T=500 ---
fig, ax = plt.subplots(figsize=(10, 6))
ax.hist(t_stats_coint_500, bins=80, density=True, color="darkorange",
        edgecolor="white", alpha=0.85,
        label="Cointegration DF dist. (T=500)")
ax.plot(x_grid, (1 / np.sqrt(2 * np.pi)) * np.exp(-0.5 * x_grid ** 2),
        "r-", lw=2, label="Standard Normal N(0,1)")
for pct, cv, color in [(10, cv_10_500, "green"), (5, cv_5_500, "orange"),
                        (1, cv_1_500, "red")]:
    ax.axvline(cv, color=color, ls="--", lw=1.5, label=f"CV {pct}% = {cv:.3f}")
ax.set_title(f"Cointegration DF distribution under $H_0$ (no cointegration)\n"
             f"N = {N:,}, T = 500", fontsize=14, fontweight="bold")
ax.set_xlabel("$t(\\hat{\\phi} - 1)$", fontsize=12)
ax.set_ylabel("Density", fontsize=12)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("histogram_coint_df_T500.png", dpi=150)
plt.savefig("histogram_coint_df_T500.pdf")
plt.show()

# ============================================================================
# Summary comparison
# ============================================================================
print("\n" + "=" * 70)
print("Summary — Cointegration DF Critical Values")
print("=" * 70)
print(f"{'Level':<10} {'P&O (T=100)':<16} {'T = {}':<16} {'T = 500':<16}".format(T))
print("-" * 58)
print(f"{'10%':<10} {-3.07:<16.4f} {cv_10:<16.4f} {cv_10_500:<16.4f}")
print(f"{'5%':<10} {-3.37:<16.4f} {cv_5:<16.4f} {cv_5_500:<16.4f}")
print(f"{'1%':<10} {-3.96:<16.4f} {cv_1:<16.4f} {cv_1_500:<16.4f}")

print("""
Observations (Q2.1):
═══════════════════
• The cointegration DF distribution is shifted even FURTHER to the left
  compared to the standard DF distribution (from Section 1).

• The critical values are MORE NEGATIVE than the simple DF critical
  values (e.g. ≈ -3.39 vs -2.88 at 5% for T=2030). This is because
  the residuals from the first-stage regression are "pre-filtered" to
  minimize variance, creating a BIAS toward stationarity. The test
  must compensate with stricter critical values.

• This means it is HARDER to reject the null of no cointegration than
  to reject the null of a unit root in a single series. This is the
  well-known "spurious regression" problem: when you regress two
  independent I(1) series, the residuals can LOOK stationary even
  though there is no true relationship.

• Our Monte Carlo critical values for T=2030 are close to (but slightly
  less negative than) the Phillips & Ouliaris (1988) values for T=100,
  reflecting the convergence of the DF distribution for larger samples.
""")
