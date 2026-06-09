from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def summarize_trades(trades: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    rows = []
    for keys, group in trades.groupby(by, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        wins = group[group["pnl"] > 0]
        losses = group[group["pnl"] < 0]
        gross_profit = float(wins["pnl"].sum())
        gross_loss = abs(float(losses["pnl"].sum()))
        row = dict(zip(by, keys))
        row.update(
            {
                "trades": int(len(group)),
                "win_rate": float((group["pnl"] > 0).mean()),
                "avg_r": float(group["r_multiple"].mean()),
                "median_r": float(group["r_multiple"].median()),
                "total_pnl": float(group["pnl"].sum()),
                "avg_pnl": float(group["pnl"].mean()),
                "profit_factor": gross_profit / gross_loss if gross_loss > 0 else np.inf,
                "max_drawdown": _max_drawdown(group["pnl"]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["avg_r", "trades"], ascending=[False, False])


def build_recommendations(trades: pd.DataFrame, min_trades: int = 20) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    summary = summarize_trades(trades, ["system", "direction"])
    if summary.empty:
        return summary
    recs = summary.copy()
    recs["sample_ok"] = recs["trades"] >= min_trades
    recs["score"] = (
        recs["avg_r"].clip(-2, 2) * 45
        + (recs["win_rate"] - 0.5) * 35
        + np.log1p(recs["trades"]).clip(0, 5) * 4
        + recs["profit_factor"].replace(np.inf, 5).clip(0, 5) * 4
    )
    recs["stance"] = "avoid"
    recs.loc[(recs["sample_ok"]) & (recs["avg_r"] > 0.15) & (recs["profit_factor"] > 1.25), "stance"] = "favor"
    recs.loc[(recs["sample_ok"]) & (recs["avg_r"].between(0.0, 0.15)) & (recs["profit_factor"] > 1.0), "stance"] = "watch"
    recs.loc[~recs["sample_ok"], "stance"] = "needs_more_data"
    return recs.sort_values(["stance", "score"], ascending=[True, False])


def write_report(trades: pd.DataFrame, output_dir: str | Path, min_trades: int = 20) -> dict[str, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "trades": out / "trades.csv",
        "summary_by_system": out / "summary_by_system.csv",
        "summary_by_symbol": out / "summary_by_symbol.csv",
        "recommendations": out / "recommendations.csv",
        "recommendations_md": out / "recommendations.md",
    }
    trades.to_csv(paths["trades"], index=False)
    summarize_trades(trades, ["system", "direction"]).to_csv(paths["summary_by_system"], index=False)
    summarize_trades(trades, ["symbol"]).to_csv(paths["summary_by_symbol"], index=False)
    recs = build_recommendations(trades, min_trades=min_trades)
    recs.to_csv(paths["recommendations"], index=False)
    paths["recommendations_md"].write_text(_recommendations_markdown(recs), encoding="utf-8")
    return paths


def _recommendations_markdown(recs: pd.DataFrame) -> str:
    if recs.empty:
        return "# Recommendations\n\nNo trades were generated.\n"
    lines = ["# Recommendations", ""]
    for _, row in recs.iterrows():
        direction = "long" if int(row["direction"]) == 1 else "short"
        lines.append(
            f"- **{row['stance']}** `{row['system']}` {direction}: "
            f"{int(row['trades'])} trades, avg R {row['avg_r']:.2f}, "
            f"win rate {row['win_rate']:.1%}, PF {row['profit_factor']:.2f}"
        )
    lines.append("")
    lines.append("Interpret these as research filters, not live trading instructions.")
    return "\n".join(lines)


def _max_drawdown(pnl: pd.Series) -> float:
    equity = pnl.cumsum()
    peak = equity.cummax()
    dd = equity - peak
    return float(dd.min()) if len(dd) else 0.0
