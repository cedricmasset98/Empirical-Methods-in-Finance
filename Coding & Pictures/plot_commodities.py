import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# --- Import CSV ---
df = pd.read_csv("commodities.csv", sep=";", parse_dates=["Date"], dayfirst=True)
df.set_index("Date", inplace=True)

# --- Extract Adj Close columns ---
adj_close_cols = [col for col in df.columns if "Adj Close" in col]
df_adj = df[adj_close_cols]

# Rename columns for readability (ticker only)
rename_map = {col: col.replace("_Adj Close", "") for col in adj_close_cols}
df_adj = df_adj.rename(columns=rename_map)

print("Commodities loaded:", list(df_adj.columns))
print(f"Period: {df_adj.index.min().date()} → {df_adj.index.max().date()}")
print(f"Rows: {len(df_adj)}")

# --- Plot ---
fig, ax = plt.subplots(figsize=(14, 7))

for col in df_adj.columns:
    ax.plot(df_adj.index, df_adj[col], linewidth=1.2, label=col)

ax.set_title("Commodities — Adjusted Close Prices", fontsize=16, fontweight="bold")
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Adj Close", fontsize=12)
ax.legend(fontsize=11, loc="upper left")
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.xaxis.set_major_locator(mdates.YearLocator())
fig.autofmt_xdate()
plt.tight_layout()
plt.show()
