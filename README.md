# Cointegration and Pair Trading

> **Empirical Methods in Finance 2 — Assignment**

## Overview

This project explores **cointegration-based pair trading** on commodity futures. The analysis follows a rigorous econometric workflow:

1. **Test for unit roots** (Dickey–Fuller) to confirm all price series are $I(1)$.
2. **Simulate critical value distributions** via Monte Carlo (10,000 replications) for both the standard DF test and the Engle–Granger cointegration DF test.
3. **Test for cointegration** across all commodity pairs to identify long-run equilibrium relationships.
4. **Build a pair-trading strategy** on the most cointegrated pair, with configurable leverage, entry/exit thresholds, and stop-loss rules.
5. **Validate out-of-sample** using rolling-window estimation with rolling cointegration checks.
