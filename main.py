from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

# ── Paths ──────────────────────────────────────────────────────────────────
DATA_DIR = Path(__file__).parent / "data"
CHARTS_DIR = Path(__file__).parent / "charts"
SALES_PRICE_CSV = DATA_DIR / "medianSalesPrice_All.csv"

# ── Sub-markets ────────────────────────────────────────────────────────────
SELECTED_AREAS: list[str] = [
    "All Downtown",
    "All Midtown",
    "All Upper East Side",
    "All Upper Manhattan",
    "All Upper West Side",
]

# ── Period definitions: (label, start YYYY-MM, end YYYY-MM | None) ─────────
# end=None means "use the latest available month in the dataset"
# Dates use the 1st of each month — matching the CSV column format exactly.
PERIODS: list[tuple[str, str, str | None]] = [
    ("2010 – 2015",         "2010-01", "2015-01"),
    ("2015 – Oct 2020",     "2015-01", "2020-10"),
    ("Oct 2020 – Jun 2022", "2020-10", "2022-06"),
    ("Jun 2022 – Present",  "2022-06", None),
]


def load_sales_prices(csv_path: Path, areas: list[str]) -> pd.DataFrame:
    """Load, melt, and filter the median sales price CSV for the given areas.

    Returns a tidy long-form DataFrame with a `YearMonth` Period column so
    that date comparisons are unambiguous (no day-of-month component).
    """
    raw = pd.read_csv(csv_path)
    melted = raw.melt(
        id_vars=["areaName", "Borough", "areaType"],
        var_name="YearMonth",
        value_name="MedianSalesPrice",
    )
    # Convert to monthly Period — removes day ambiguity that caused silent
    # lookup misses in the original notebook code.
    melted["YearMonth"] = pd.to_datetime(melted["YearMonth"]).dt.to_period("M")
    return (
        melted
        .loc[melted["areaName"].isin(areas)]
        .dropna(subset=["MedianSalesPrice"])
        .reset_index(drop=True)
    )


def calculate_cagr(
    df: pd.DataFrame,
    start_ym: str,
    end_ym: str | None,
) -> pd.DataFrame:
    """Calculate CAGR for each area between `start_ym` and `end_ym`.

    `start_ym` and `end_ym` are 'YYYY-MM' strings.
    If `end_ym` is None, the latest available month in the data is used.

    `n_years` is derived from the period boundaries — not from per-row data —
    so every area uses the same denominator and bars are directly comparable.
    """
    start_period = pd.Period(start_ym, "M")
    end_period = (
        df["YearMonth"].max() if end_ym is None else pd.Period(end_ym, "M")
    )

    n_years = (
        (end_period.year - start_period.year)
        + (end_period.month - start_period.month) / 12
    )

    start_prices = (
        df.loc[df["YearMonth"] == start_period, ["areaName", "MedianSalesPrice"]]
        .rename(columns={"MedianSalesPrice": "StartPrice"})
    )
    end_prices = (
        df.loc[df["YearMonth"] == end_period, ["areaName", "MedianSalesPrice"]]
        .rename(columns={"MedianSalesPrice": "EndPrice"})
    )

    merged = start_prices.merge(end_prices, on="areaName")
    merged["CAGR"] = (merged["EndPrice"] / merged["StartPrice"]) ** (1 / n_years) - 1
    merged["NYears"] = round(n_years, 3)
    return merged[["areaName", "StartPrice", "EndPrice", "NYears", "CAGR"]]


def build_cagr_chart(cagr_df: pd.DataFrame, period_label: str) -> go.Figure:
    """Build a Plotly bar chart for the given CAGR DataFrame.

    Bars are colored green for positive CAGR and red for negative — making
    the direction of price change immediately readable at a glance.
    """
    colors = ["#27ae60" if v >= 0 else "#e74c3c" for v in cagr_df["CAGR"]]

    fig = go.Figure(
        go.Bar(
            x=cagr_df["areaName"],
            y=cagr_df["CAGR"],
            text=[f"{v:+.2%}" for v in cagr_df["CAGR"]],
            textposition="outside",
            marker_color=colors,
        )
    )
    fig.update_layout(
        title=dict(
            text=f"CAGR of Median Sales Price<br><sup>{period_label}</sup>",
            font=dict(size=18),
        ),
        xaxis_title="Sub-Market",
        yaxis_title="Compounded Annual Growth Rate",
        yaxis_tickformat=".1%",
        plot_bgcolor="white",
        paper_bgcolor="white",
        yaxis=dict(
            zeroline=True,
            zerolinewidth=2,
            zerolinecolor="#333333",
            gridcolor="#eeeeee",
        ),
        xaxis=dict(tickfont=dict(size=11)),
        margin=dict(t=100, b=60),
    )
    return fig


def main() -> None:
    CHARTS_DIR.mkdir(exist_ok=True)

    df = load_sales_prices(SALES_PRICE_CSV, SELECTED_AREAS)

    for label, start_ym, end_ym in PERIODS:
        cagr_df = calculate_cagr(df, start_ym, end_ym)

        print(f"\n{'=' * 50}")
        print(f"  {label}")
        print(f"{'=' * 50}")
        print(cagr_df.to_string(index=False))

        fig = build_cagr_chart(cagr_df, label)
        fig.show()

        safe_label = label.replace(" ", "_").replace("–", "-").replace("/", "-")
        output_path = CHARTS_DIR / f"cagr_{safe_label}.html"
        fig.write_html(output_path)
        print(f"  → Saved: {output_path}")


if __name__ == "__main__":
    main()
