import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

# ============================================================================
# Load data — use ADJUSTED CLOSE PRICES (not log-prices)
# ============================================================================
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)

adj_close_cols = [col for col in df.columns if "Adj Close" in col]
df_adj = df[adj_close_cols].copy()
rename_map = {col: col.replace("_Adj Close", "") for col in adj_close_cols}
df_adj = df_adj.rename(columns=rename_map)

T = len(df_adj)
print(f"Sample size T = {T}")

# Best cointegrated pair from Q2.4: A = ZW=F (Wheat), B = ZC=F (Corn)
pair_A = "ZW=F"
pair_B = "ZC=F"
print(f"Cointegrated pair: A = {pair_A} (Wheat), B = {pair_B} (Corn)\n")

# ============================================================================
# Estimate cointegrating regression using PRICES (not log-prices)
# P_A = α + β·P_B + z_t
# ============================================================================
P_A = df_adj[pair_A].values
P_B = df_adj[pair_B].values

X_coint = add_constant(P_B)
model_coint = OLS(P_A, X_coint).fit()
alpha_hat = model_coint.params[0]
beta_hat  = model_coint.params[1]

print(f"Cointegrating regression (prices):  P^A = α + β·P^B + z_t")
print(f"  α̂ = {alpha_hat:.4f}")
print(f"  β̂ = {beta_hat:.4f}")
print(f"  R² = {model_coint.rsquared:.4f}\n")

# ============================================================================
# Q3.1 — Main property of z_t
# ============================================================================
print("=" * 70)
print("Q3.1 — Properties of the spread z_t")
print("=" * 70)
print(f"""
Since (A, B) = ({pair_A}, {pair_B}) are cointegrated, the main property
of the spread z_t = P^A - α - β·P^B is that it is STATIONARY (I(0)):

  • z_t is MEAN-REVERTING: it fluctuates around zero (its long-run mean)
    and any deviation from zero is temporary.

  • If z_t >> 0:  P^A is TOO HIGH relative to β·P^B + α.
    Asset A (Wheat) is OVERVALUED relative to asset B (Corn).
    We expect z_t to revert toward 0, meaning:
      → P^A will decrease (or P^B will increase)
    Trading signal: SHORT A (Wheat) and LONG B (Corn)

  • If z_t << 0:  P^A is TOO LOW relative to β·P^B + α.
    Asset A (Wheat) is UNDERVALUED relative to asset B (Corn).
    Trading signal: LONG A (Wheat) and SHORT B (Corn)

  • Statistical arbitrage: unlike classical arbitrage, this is not
    risk-free. It exploits the STATISTICAL REGULARITY that z_t reverts
    to its mean. The profit comes from the convergence of the spread,
    but timing and magnitude of convergence are uncertain.
""")

# ============================================================================
# Q3.2 — Compute and plot the normalized spread z̃_t
# ============================================================================
print("=" * 70)
print("Q3.2 — Normalized spread z̃_t")
print("=" * 70)

# Spread: z_t = P^A - α - β·P^B
z_t = P_A - alpha_hat - beta_hat * P_B
sigma_z = np.std(z_t)
z_tilde = z_t / sigma_z

print(f"  σ(z_t) = {sigma_z:.4f}")
print(f"  Mean(z̃_t) = {np.mean(z_tilde):.6f}")
print(f"  Std(z̃_t)  = {np.std(z_tilde):.6f}")
print(f"  Min(z̃_t)  = {np.min(z_tilde):.4f}")
print(f"  Max(z̃_t)  = {np.max(z_tilde):.4f}\n")

# --- Plot z̃_t ---
dates = df_adj.index

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dates, z_tilde, linewidth=0.9, color="steelblue", label="$\\tilde{z}_t$")
ax.axhline(0, color="black", ls="-", lw=0.8)
ax.axhline(2, color="red", ls="--", lw=1, alpha=0.7, label="$\\pm 2$ (entry thresholds)")
ax.axhline(-2, color="red", ls="--", lw=1, alpha=0.7)
ax.axhline(1, color="orange", ls=":", lw=0.8, alpha=0.7)
ax.axhline(-1, color="orange", ls=":", lw=0.8, alpha=0.7)
ax.fill_between(dates, -2, 2, alpha=0.05, color="green")

ax.set_title(f"Normalized Spread $\\tilde{{z}}_t = z_t / \\sigma(z_t)$\n"
             f"Pair: {pair_A} (A) — {pair_B} (B)   |   "
             f"α̂ = {alpha_hat:.2f},  β̂ = {beta_hat:.4f}",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("$\\tilde{z}_t$", fontsize=13)
ax.legend(fontsize=10, loc="upper right")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("normalized_spread.png", dpi=150)
plt.savefig("normalized_spread.pdf")
plt.show()

# ============================================================================
# Q3.3 — Autocorrelogram + Ljung-Box test
# ============================================================================
print("=" * 70)
print("Q3.3 — Autocorrelogram & Ljung-Box Test")
print("=" * 70)

max_lags = 10

# Compute ACF
acf_values, confint = acf(z_tilde, nlags=max_lags, alpha=0.05)

# --- Plot autocorrelogram ---
fig, ax = plt.subplots(figsize=(10, 5))
lags = np.arange(0, max_lags + 1)

# Plot bars
ax.bar(lags[1:], acf_values[1:], color="steelblue", edgecolor="white",
       width=0.5, alpha=0.85, label="ACF")

# Confidence interval (95%)
ci_lower = confint[1:, 0] - acf_values[1:]
ci_upper = confint[1:, 1] - acf_values[1:]
# Approximate 95% CI
n = len(z_tilde)
ci_bound = 1.96 / np.sqrt(n)
ax.axhline(ci_bound, color="red", ls="--", lw=1, label=f"95% CI (±{ci_bound:.4f})")
ax.axhline(-ci_bound, color="red", ls="--", lw=1)
ax.axhline(0, color="black", ls="-", lw=0.5)

ax.set_title(f"Autocorrelogram of $\\tilde{{z}}_t$  —  Lags 1 to {max_lags}",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Lag", fontsize=12)
ax.set_ylabel("Autocorrelation", fontsize=12)
ax.set_xticks(lags[1:])
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("acf_spread.png", dpi=150)
plt.savefig("acf_spread.pdf")
plt.show()

# --- Print ACF values ---
print(f"\n{'Lag':<6} {'ACF':<10} {'95% CI lower':<15} {'95% CI upper':<15}")
print("-" * 46)
for k in range(1, max_lags + 1):
    print(f"{k:<6} {acf_values[k]:<10.4f} {confint[k, 0]:<15.4f} {confint[k, 1]:<15.4f}")

# --- Ljung-Box test ---
print("\n" + "-" * 60)
print("Ljung-Box Test (H₀: no autocorrelation up to lag k)")
print("-" * 60)

lb_result = acorr_ljungbox(z_tilde, lags=max_lags, return_df=True)
print(lb_result.to_string())

print(f"""
Observations (Q3.3):
════════════════════
• ALL autocorrelations from lag 1 to {max_lags} are STRONGLY POSITIVE
  and HIGHLY SIGNIFICANT (well above the 95% confidence band).

• The ACF at lag 1 is very high (≈ {acf_values[1]:.3f}), and it decays
  slowly — this is the hallmark of a PERSISTENT, MEAN-REVERTING process.
  The spread z̃_t today is highly predictive of z̃_t tomorrow.

• The Ljung-Box test REJECTS H₀ of no autocorrelation at ALL lags
  (p-values ≈ 0), confirming strong serial dependence in the spread.

Implications for pair trading:
  → The spread is PREDICTABLE: a large positive z̃_t today predicts a
    still-positive (but slightly smaller) z̃_t tomorrow. This serial
    correlation is the source of PROFIT for the pair-trading strategy.

  → The slow decay of the ACF means the spread reverts SLOWLY to its
    mean, so positions need to be held for multiple days/weeks.

  → An AR(1) model can capture the dominant autocorrelation structure,
    which will be useful for modeling the half-life of mean-reversion
    and calibrating entry/exit thresholds.
""")
