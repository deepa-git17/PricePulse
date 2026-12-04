"""src/simulator.py

Backtests and compares four pricing policies over historical data:

1. Static Pricing   - keep the baseline price fixed.
2. Rule-Based       - simple competitor/stock/promo rules.
3. ML Elasticity    - grid-search the price that maximizes predicted profit.
4. RL Adaptive      - greedy Q-learning agent decisions, step by step.

All policies are scored with the SAME demand model on a shared grid of
candidate prices, so the comparison is apples-to-apples. Returns summary
KPIs plus per-SKU and per-step results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.data_pipeline import NUMERIC_FEATURES
from src.models import (
    DEFAULTS,
    RLPriceAgent,
    apply_guardrails,
    margin_floor,
)

# Candidate price multipliers every ML decision searches over.
PRICE_GRID = np.round(np.array([0.85, 0.90, 0.95, 0.97, 1.00, 1.03, 1.05, 1.10, 1.15]), 4)


@dataclass
class SimulationResult:
    summary: pd.DataFrame          # one row per policy
    per_sku: pd.DataFrame          # policy x SKU rollup
    timeline: pd.DataFrame         # per-step rows for every policy
    model_metrics: dict = field(default_factory=dict)
    feature_importance: pd.DataFrame | None = None
    rl_agent: RLPriceAgent | None = None


# ---------------------------------------------------------------------------
# Policies: given a context row and current price, pick the next price
# ---------------------------------------------------------------------------

def static_policy(row: pd.Series, current_price: float, **kwargs) -> float:
    """Keep the reference (base) price."""
    return float(row["base_price"])


def rule_based_policy(
    row: pd.Series,
    current_price: float,
    min_margin_pct: float = DEFAULTS["min_margin_pct"],
    max_step_pct: float = DEFAULTS["max_step_pct"],
    anchor_price: float | None = None,
    **kwargs,
) -> float:
    """Simple business rules:
    - Undercut competitor by 2% when we are priced above them.
    - Raise price 3% when stock is running low (scarcity).
    - Extra 5% discount on promo days.
    Clamped by the same guardrails as every other policy.
    """
    competitor = max(float(row["competitor_price"]), 0.01)
    target = current_price

    if current_price > competitor:
        target = competitor * 0.98
    if float(row.get("stock_pressure", 30.0)) < 5.0:  # low stock: raise price
        target = current_price * 1.03
    if int(row.get("promo_flag", 0)) > 0:
        target *= 0.95

    price, _ = apply_guardrails(
        target, current_price, float(row["unit_cost"]), min_margin_pct, max_step_pct,
        anchor_price=anchor_price,
    )
    return price


def ml_elasticity_policy(
    row: pd.Series,
    current_price: float,
    model: Any | None = None,
    min_margin_pct: float = DEFAULTS["min_margin_pct"],
    max_step_pct: float = DEFAULTS["max_step_pct"],
    anchor_price: float | None = None,
    **kwargs,
) -> float:
    """Pick the candidate price that maximizes predicted gross profit.

    Demand predictions for each candidate on the PRICE_GRID are computed
    by the caller and passed in via `row._grid_preds`.
    """
    preds = row.get("_grid_preds")
    if preds is None:
        return static_policy(row, current_price)
    unit_cost = float(row["unit_cost"])
    profits = (PRICE_GRID * current_price - unit_cost) * np.asarray(preds, dtype=float)
    best = float(PRICE_GRID[int(np.argmax(profits))] * current_price)

    floor = margin_floor(unit_cost, min_margin_pct)
    price, _ = apply_guardrails(
        max(best, floor),
        current_price,
        unit_cost,
        min_margin_pct,
        max_step_pct,
        anchor_price=anchor_price,
    )
    return price


def rl_policy(
    row: pd.Series,
    current_price: float,
    agent: RLPriceAgent | None = None,
    anchor_price: float | None = None,
    **kwargs,
) -> float:
    """Greedy action from the trained Q-learning agent, guardrailed."""
    if agent is None:
        return static_policy(row, current_price)
    ctx = build_rl_context(row, current_price)
    state = agent.discretize_state(ctx)
    action = agent.select_action(state, explore=False)
    price, _ = agent.safe_price(
        current_price, float(row["unit_cost"]), action, anchor_price=anchor_price
    )
    return price


def build_rl_context(row: pd.Series, current_price: float) -> dict[str, float]:
    """Assemble the RL state features from a data row."""
    return {
        "unit_cost": float(row["unit_cost"]),
        "stock": float(row.get("stock", 0.0)),
        "promo_flag": float(row.get("promo_flag", 0.0)),
        "price_vs_comp": float(current_price / max(float(row["competitor_price"]), 0.01)),
        "price_vs_base": float(current_price / max(float(row["base_price"]), 0.01)),
        "stock_pressure": float(row.get("stock_pressure", 30.0)),
        "dow": float(row.get("dow", 0.0)),
        "month": float(row.get("month", 1.0)),
        "trend": float(row.get("trend", 0.0)),
        "lag_7": float(row.get("lag_7", 0.0)),
        "lag_14": float(row.get("lag_14", 0.0)),
        "roll_mean_7": float(row.get("roll_mean_7", 0.0)),
        "roll_std_7": float(row.get("roll_std_7", 0.0)),
    }


POLICIES: dict[str, Callable[..., float]] = {
    "Static": static_policy,
    "Rule-Based": rule_based_policy,
    "ML Elasticity": ml_elasticity_policy,
    "RL Adaptive": rl_policy,
}


# ---------------------------------------------------------------------------
# Batch demand prediction (keeps the simulation fast)
# ---------------------------------------------------------------------------

def predict_demand_batch(
    model: Any | None,
    rows: pd.DataFrame,
    feats: list[str],
) -> np.ndarray:
    """Predict demand for many context rows at once (falls back to mean)."""
    if model is None:
        base = rows["units_sold"].to_numpy(dtype=float) if "units_sold" in rows else np.full(len(rows), 10.0)
        return np.clip(base, 0, None)
    X = rows.reindex(columns=feats, fill_value=0.0).astype(float)
    return np.clip(np.asarray(model.predict(X), dtype=float), 0, None)


# ---------------------------------------------------------------------------
# Policy simulation
# ---------------------------------------------------------------------------

def simulate_policy(
    df: pd.DataFrame,
    policy_name: str,
    model: Any | None = None,
    feats: list[str] | None = None,
    agent: RLPriceAgent | None = None,
    guardrails: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Replay history under one policy, scoring with a shared demand model.

    Demand responds to the chosen price through a constant-elasticity
    curve applied to the model's baseline prediction. Stock depletes and
    restocks as the simulation proceeds per SKU.
    """
    g = dict(DEFAULTS)
    if guardrails:
        g.update(guardrails)
    policy_fn = POLICIES[policy_name]
    feats = [f for f in (feats or NUMERIC_FEATURES) if f in df.columns]
    min_margin = g["min_margin_pct"]
    max_step = g["max_step_pct"]

    records: list[dict] = []
    for sku_id, sku_df in df.groupby("sku_id"):
        sku_df = sku_df.sort_values("date").copy()
        # Every policy starts from, and is step-clamped around, the same
        # anchor: the SKU's base price. This keeps guardrails meaningful
        # across the whole horizon instead of compounding drift.
        anchor = float(sku_df["base_price"].iloc[0])
        price = anchor
        stock = float(sku_df["stock"].iloc[0]) if "stock" in sku_df.columns else np.inf
        avg_daily = max(float(sku_df["units_sold"].mean()), 0.1)

        # Baseline demand prediction at the historical price, per row
        # (used as a fallback when no model is available).
        hist = sku_df.copy()
        hist["price"] = sku_df["price"]
        hist["price_vs_comp"] = hist["price"] / hist["competitor_price"].clip(lower=0.01)
        hist["price_vs_base"] = hist["price"] / hist["base_price"].clip(lower=0.01)
        baseline = predict_demand_batch(model, hist, feats)

        # Guardrail band around the anchor: min-margin floor and a
        # +/-25% corridor so no policy can ratchet prices away from the
        # market, but each policy's own step rule still shapes moves.
        band_lo = max(anchor * 0.75, margin_floor(float(sku_df["unit_cost"].iloc[0]), min_margin))
        band_hi = anchor * 1.25

        for pos, (_, raw_row) in enumerate(sku_df.iterrows()):
            row = raw_row.copy()
            row["price"] = price
            row["price_vs_comp"] = price / max(float(row["competitor_price"]), 0.01)
            row["price_vs_base"] = price / max(float(row["base_price"]), 0.01)
            row["stock"] = stock
            row["stock_pressure"] = stock / avg_daily

            # ML policy: pre-compute demand predictions on the price grid.
            if policy_name == "ML Elasticity" and model is not None:
                grid_rows = []
                for mult in PRICE_GRID:
                    g_row = row.copy()
                    g_row["price"] = price * mult
                    g_row["price_vs_comp"] = g_row["price"] / max(
                        float(row["competitor_price"]), 0.01
                    )
                    g_row["price_vs_base"] = g_row["price"] / max(
                        float(row["base_price"]), 0.01
                    )
                    grid_rows.append(g_row)
                grid_df = pd.DataFrame(grid_rows)
                row["_grid_preds"] = predict_demand_batch(model, grid_df, feats)

            chosen = policy_fn(
                row, price, model=model, agent=agent,
                min_margin_pct=min_margin, max_step_pct=max_step,
                anchor_price=anchor,
            )

            # Demand prediction at the chosen price, from the shared
            # demand model so every policy is scored identically.
            if policy_name == "ML Elasticity" and row.get("_grid_preds") is not None:
                # Chosen price came from the same grid: reuse its prediction.
                mult_idx = int(np.argmin(np.abs(PRICE_GRID * price - price)))
                level = float(np.asarray(row["_grid_preds"])[mult_idx])
            else:
                score_row = row.copy()
                score_row["price"] = price
                score_row["price_vs_comp"] = price / max(float(raw_row["competitor_price"]), 0.01)
                score_row["price_vs_base"] = price / max(float(raw_row["base_price"]), 0.01)
                level = float(predict_demand_batch(model, pd.DataFrame([score_row]), feats)[0])
            demand = min(level, stock) if np.isfinite(stock) else level

            revenue = price * demand
            profit = (price - float(row["unit_cost"])) * demand

            records.append(
                {
                    "sku_id": sku_id,
                    "date": row["date"],
                    "policy": policy_name,
                    "price": price,
                    "chosen_price": chosen,
                    "units_sold": demand,
                    "revenue": revenue,
                    "gross_profit": profit,
                    "stock_after": max(stock - demand, 0.0) if np.isfinite(stock) else np.nan,
                }
            )

            # Move to the policy's chosen price, clamped to the band.
            price = float(np.clip(chosen, band_lo, band_hi))
            if np.isfinite(stock):
                stock = max(stock - demand, 0.0)
                if stock < 5 * avg_daily:  # restock trigger
                    stock = avg_daily * 20

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Full backtest
# ---------------------------------------------------------------------------

def run_simulation(
    df: pd.DataFrame,
    train_models: bool = True,
    guardrails: dict[str, float] | None = None,
    rl_episodes: int = 8,
    seed: int = 42,
    progress_callback=None,
) -> SimulationResult:
    """Run the full backtest: train models, train RL, simulate all policies."""
    from src.models import train_demand_models, train_rl_agent, feature_importance

    models: dict = {}
    metrics: dict = {}
    importance: pd.DataFrame | None = None
    agent: RLPriceAgent | None = None

    if train_models:
        if progress_callback:
            progress_callback("Training Random Forest and XGBoost demand models...")
        models, metrics = train_demand_models(df, seed=seed)
        importance = feature_importance(models["xgboost"], metrics["features"])

    if progress_callback:
        progress_callback("Training RL pricing agent...")
    agent = train_rl_agent(
        df,
        demand_model=models.get("xgboost"),
        episodes=rl_episodes,
        guardrails=guardrails,
        seed=seed,
    )

    demand_model = models.get("xgboost")
    feats = metrics.get("features") if metrics else None

    frames = []
    for name in POLICIES:
        if progress_callback:
            progress_callback(f"Simulating {name} pricing...")
        frames.append(
            simulate_policy(
                df,
                name,
                model=demand_model,
                feats=feats,
                agent=agent,
                guardrails=guardrails,
            )
        )
    results = pd.concat(frames, ignore_index=True)

    summary = (
        results.groupby("policy")
        .agg(
            total_revenue=("revenue", "sum"),
            total_gross_profit=("gross_profit", "sum"),
            total_units=("units_sold", "sum"),
            avg_price=("price", "mean"),
        )
        .reset_index()
    )
    margins = (
        results.assign(
            margin_pct=np.where(
                results["revenue"] > 0,
                results["gross_profit"] / results["revenue"].replace(0, np.nan),
                0.0,
            )
        )
        .groupby("policy")["margin_pct"]
        .mean()
        .reset_index()
        .rename(columns={"margin_pct": "avg_margin_pct"})
    )
    summary = summary.merge(margins, on="policy")

    static_row = summary[summary["policy"] == "Static"].iloc[0]
    summary["revenue_lift_pct"] = (
        summary["total_revenue"] / static_row["total_revenue"] - 1.0
    ) * 100
    summary["profit_lift_pct"] = (
        summary["total_gross_profit"] / static_row["total_gross_profit"] - 1.0
    ) * 100
    summary["avg_margin_pct"] = summary["avg_margin_pct"] * 100

    per_sku = (
        results.groupby(["policy", "sku_id"])
        .agg(
            total_revenue=("revenue", "sum"),
            total_gross_profit=("gross_profit", "sum"),
            total_units=("units_sold", "sum"),
            avg_price=("price", "mean"),
        )
        .reset_index()
    )

    return SimulationResult(
        summary=summary,
        per_sku=per_sku,
        timeline=results,
        model_metrics=metrics,
        feature_importance=importance,
        rl_agent=agent,
    )


def recommendations_table(result: SimulationResult) -> pd.DataFrame:
    """Per-SKU recommended price and expected lift vs. Static pricing.

    The RL Adaptive policy is the recommendation engine: its average
    simulated price per SKU is the recommendation, compared against the
    same SKU under Static pricing.
    """
    per_sku = result.per_sku
    rl = per_sku[per_sku["policy"] == "RL Adaptive"].set_index("sku_id")
    static = per_sku[per_sku["policy"] == "Static"].set_index("sku_id")
    timeline_rl = result.timeline[result.timeline["policy"] == "RL Adaptive"]
    avg_price = timeline_rl.groupby("sku_id")["price"].mean()

    out = pd.DataFrame(
        {
            "sku_id": rl.index,
            "recommended_price": rl["avg_price"].round(2).values,
            "expected_revenue": rl["total_revenue"].round(2).values,
            "expected_gross_profit": rl["total_gross_profit"].round(2).values,
            "expected_units": rl["total_units"].round(0).values,
        }
    ).reset_index(drop=True)
    out["static_revenue"] = out["sku_id"].map(static["total_revenue"])
    out["revenue_lift_pct"] = (
        (out["expected_revenue"] / out["static_revenue"] - 1.0) * 100
    ).round(1)
    out = out.drop(columns=["static_revenue"])
    out["avg_sim_price"] = out["sku_id"].map(avg_price).round(2)
    cols = [
        "sku_id",
        "recommended_price",
        "avg_sim_price",
        "expected_revenue",
        "expected_gross_profit",
        "expected_units",
        "revenue_lift_pct",
    ]
    return out[cols].sort_values("revenue_lift_pct", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    from src.data_pipeline import engineer_features, load_builtin_data

    df = engineer_features(load_builtin_data())
    result = run_simulation(df, rl_episodes=3)
    print(result.summary.round(2))
