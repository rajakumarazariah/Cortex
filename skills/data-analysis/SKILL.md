---
name: data-analysis
description: Use this skill when exploring, cleaning, summarizing, or charting tabular datasets such as CSV files in the sandbox.
---

## Inspection First
1. Load CSV files with `pandas` (`pd.read_csv`) from `/workspace`; if parsing fails, check the delimiter, header row, or encoding.
2. Always inspect and print `df.shape`, `df.dtypes`, `df.isna().sum()`, and `df.head(5)` before running calculations.
3. Check for duplicate rows, unexpected nulls, mixed types, and extreme outliers before aggregating.
4. Parse dates with `pd.to_datetime(..., errors="coerce")` and numeric text with `pd.to_numeric(..., errors="coerce")` when columns load as `object`.
5. If expected columns are missing or the dataset is empty, print `df.columns.tolist()` and report the mismatch immediately.

## Analysis and Reporting
- Compute every metric directly in Python—never estimate totals, averages, or trends by eye.
- Format printed tables cleanly (rounded floats, limited rows) so stdout stays readable and avoids truncation.
- Report findings with concrete numbers, units, percentages, and sample sizes (for example, median, mean, min/max, and `n`).
- Explicitly state all assumptions, filters, missing-value rules (dropped vs. imputed), and data quality caveats.

## Visualization
- Create charts with `matplotlib` using a descriptive title, labeled axes with units, clear legends, and readable tick marks.
- Save the primary chart to `/workspace/plot.png` with `plt.tight_layout()`, `plt.savefig("/workspace/plot.png", dpi=150)`, and `plt.close()`.
- Confirm `exit_code=0` and verify `/workspace/plot.png` exists before referencing it in your response.
- Pair the saved chart with a brief numeric summary of what the plot shows.