# Cointegration and Pair Trading

> **Empirical Methods in Finance 2 — Assignment**

## Overview

This project explores **cointegration-based pair trading** on commodity futures. The analysis follows a rigorous econometric workflow:

1. **Test for unit roots** (Dickey–Fuller) to confirm all price series are $I(1)$.
2. **Simulate critical value distributions** via Monte Carlo (10,000 replications) for both the standard DF test and the Engle–Granger cointegration DF test.
3. **Test for cointegration** across all commodity pairs to identify long-run equilibrium relationships.
4. **Build a pair-trading strategy** on the most cointegrated pair, with configurable leverage, entry/exit thresholds, and stop-loss rules.
5. **Validate out-of-sample** using rolling-window estimation with rolling cointegration checks.

## Data

The dataset (`commodities.csv`) contains daily prices for **5 commodity futures** from **January 2, 2014 to February 2022** (~2,030 trading days):

| Ticker | Commodity |
|--------|-----------|
| ZC=F   | Corn      |
| ZW=F   | Wheat     |
| ZS=F   | Soybean   |
| KC=F   | Coffee    |
| CC=F   | Cocoa     |

Fields include High, Low, Open, Close, Volume, and **Adjusted Close** (used for analysis).
