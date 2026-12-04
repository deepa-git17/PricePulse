"""src/models.py

Demand forecasting models (Random Forest, XGBoost) and a
Reinforcement Learning (Q-learning) dynamic pricing agent with
business guardrails.

Artifacts are saved/loaded with joblib (models) and json (RL tables).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.data_pipeline import NUMERIC_FEATURES

ARTIFACT_DIR = Path(__file__).resolve().parent.parent / "artifacts"

# Discrete price-adjustment actions available to the RL agent.
ACTIONS: list[float] = [-0.10, -0.05, 0.0, 0.05, 0.10]
ACTION_LABELS = ["-10%", "-5%", "0%", "+5%", "+10%"]

# Guardrail defaults (overridable from the dashboard / simulator).
DEFAULTS: dict[str, float] = {
    "min_margin_pct": 0.15,   # price must be >= cost / (1 - min_margin_pct)
    "max_step_pct": 0.10,     # max price change per decision step
    "stockout_penalty": 5.0,  # penalty weight per unit of unmet demand
    "volatility_penalty": 0.5,  # penalty weight per 5% price change
}


# ---------------------------------------------------------------------------
# Model training / evaluation
# ---------------------------------------------------------------------------

def build_rf(seed: int = 42) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=5,
        random_state=seed,
        n_jobs=-1,
    )


def build_xgb(seed: int = 42):
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE / RMSE / R2 for a demand model."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0,
    }


def train_demand_models(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, dict[str, float]]]:
    """Train RF and XGBoost demand models on the prepared frame.

    Returns (models, metrics) where models maps name -> fitted estimator
    and metrics maps name -> {mae, rmse, r2} on the time-ordered test set.
    """
    from src.data_pipeline import prepare_datasets

    X_train, y_train, X_test, y_test, features = prepare_datasets(df)
    models: dict[str, Any] = {}
    metrics: dict[str, dict[str, float]] = {}

    for name, builder in [("random_forest", build_rf), ("xgboost", build_xgb)]:
        model = builder(seed)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        models[name] = model
        metrics[name] = regression_metrics(y_test, pred)

    metrics["features"] = features  # type: ignore[assignment]
    return models, metrics


def predict_demand(model: Any, row: pd.Series, features: list[str]) -> float:
    """Predict expected units sold for one engineered context row."""
    x = pd.DataFrame([row.reindex(features).astype(float)])
    return float(max(model.predict(x)[0], 0.0))


def feature_importance(model: Any, features: list[str]) -> pd.DataFrame:
    """Sorted feature importances for tree-based models."""
    importances = getattr(model, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame({"feature": features, "importance": [0.0] * len(features)})
    out = pd.DataFrame({"feature": features, "importance": importances})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

def margin_floor(unit_cost: float, min_margin_pct: float) -> float:
    """Lowest price that still achieves the target gross margin."""
    return unit_cost / max(1.0 - min_margin_pct, 1e-6)


def apply_guardrails(
    candidate_price: float,
    current_price: float,
    unit_cost: float,
    min_margin_pct: float = DEFAULTS["min_margin_pct"],
    max_step_pct: float = DEFAULTS["max_step_pct"],
    anchor_price: float | None = None,
) -> tuple[float, bool]:
    """Clamp a candidate price to the business guardrails.

    The max-step limit is measured against `anchor_price` (defaults to
    the current price) so repeated +5% moves cannot compound into
    runaway prices. Returns (allowed_price, guardrail_was_violated).
    """
    floor = margin_floor(unit_cost, min_margin_pct)
    ref = current_price if anchor_price is None else anchor_price
    lo = max(ref * (1 - max_step_pct), floor)
    hi = ref * (1 + max_step_pct)
    allowed = float(np.clip(candidate_price, lo, hi))
    violated = not np.isclose(allowed, candidate_price, rtol=1e-6)
    return round(allowed, 2), violated


# ---------------------------------------------------------------------------
# Reinforcement Learning pricing agent (tabular Q-learning)
# ---------------------------------------------------------------------------

class RLPriceAgent:
    """Tabular Q-learning agent for sequential dynamic pricing.

    State (discretized): price_vs_comp bucket, price_vs_base bucket,
    stock-pressure bucket, promo flag.
    Actions: the five discrete price adjustments in ACTIONS.
    The environment step and reward live in `step_environment`, so the
    agent itself stays a pure Q-table learner.
    """

    def __init__(
        self,
        min_margin_pct: float = DEFAULTS["min_margin_pct"],
        max_step_pct: float = DEFAULTS["max_step_pct"],
        stockout_penalty: float = DEFAULTS["stockout_penalty"],
        volatility_penalty: float = DEFAULTS["volatility_penalty"],
        alpha: float = 0.1,
        gamma: float = 0.9,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ) -> None:
        self.min_margin_pct = min_margin_pct
        self.max_step_pct = max_step_pct
        self.stockout_penalty = stockout_penalty
        self.volatility_penalty = volatility_penalty
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q: dict[tuple, np.ndarray] = {}

    # -- state discretization ------------------------------------------------
    @staticmethod
    def _bucket(value: float, edges: list[float]) -> int:
        return int(np.searchsorted(edges, value, side="right"))

    def discretize_state(self, ctx: dict[str, float]) -> tuple:
        """Map a continuous context dict to a discrete state key."""
        price_vs_comp = ctx.get("price_vs_comp", 1.0)
        stock_pressure = ctx.get("stock_pressure", 30.0)
        promo = int(ctx.get("promo_flag", 0) > 0)
        return (
            self._bucket(price_vs_comp, [0.9, 1.0, 1.1]),
            self._bucket(stock_pressure, [3.0, 10.0, 30.0]),
            promo,
        )

    # -- action selection ----------------------------------------------------
    def select_action(self, state: tuple, explore: bool = True) -> int:
        """Epsilon-greedy action choice over the Q-table."""
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        q_values = self.q.get(state)
        if q_values is None:
            return int(self.rng.integers(len(ACTIONS)))
        return int(np.argmax(q_values))

    def action_to_price(self, current_price: float, action: int) -> float:
        """Translate an action index into a raw candidate price."""
        return current_price * (1.0 + ACTIONS[action])

    def safe_price(
        self,
        current_price: float,
        unit_cost: float,
        action: int,
        anchor_price: float | None = None,
    ) -> tuple[float, bool]:
        """Candidate price for an action after guardrail clamping."""
        candidate = self.action_to_price(current_price, action)
        return apply_guardrails(
            candidate,
            current_price,
            unit_cost,
            self.min_margin_pct,
            self.max_step_pct,
            anchor_price=anchor_price,
        )

    # -- learning --------------------------------------------------------------
    def update(
        self, state: tuple, action: int, reward: float, next_state: tuple
    ) -> None:
        """One Q-learning update step."""
        q_row = self.q.setdefault(state, np.zeros(len(ACTIONS)))
        next_max = float(np.max(self.q.get(next_state, np.zeros(len(ACTIONS)))))
        target = reward + self.gamma * next_max
        q_row[action] += self.alpha * (target - q_row[action])

    def decay(self) -> None:
        """Decay exploration rate after each training episode."""
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_min)

    # -- persistence -----------------------------------------------------------
    def save(self, directory: Path | str = ARTIFACT_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "q": {f"{k[0]}|{k[1]}|{k[2]}": v.tolist() for k, v in self.q.items()},
            "hyperparams": {
                "min_margin_pct": self.min_margin_pct,
                "max_step_pct": self.max_step_pct,
                "stockout_penalty": self.stockout_penalty,
                "volatility_penalty": self.volatility_penalty,
                "alpha": self.alpha,
                "gamma": self.gamma,
                "epsilon": self.epsilon,
            },
            "actions": ACTIONS,
        }
        path = directory / "rl_policy.json"
        path.write_text(json.dumps(payload, indent=2))
        return path

    @classmethod
    def load(cls, directory: Path | str = ARTIFACT_DIR) -> "RLPriceAgent":
        path = Path(directory) / "rl_policy.json"
        payload = json.loads(path.read_text())
        hp = payload.get("hyperparams", {})
        agent = cls(
            min_margin_pct=hp.get("min_margin_pct", DEFAULTS["min_margin_pct"]),
            max_step_pct=hp.get("max_step_pct", DEFAULTS["max_step_pct"]),
            stockout_penalty=hp.get("stockout_penalty", DEFAULTS["stockout_penalty"]),
            volatility_penalty=hp.get(
                "volatility_penalty", DEFAULTS["volatility_penalty"]
            ),
        )
        agent.epsilon = hp.get("epsilon", agent.epsilon_min)
        agent.q = {
            tuple(int(x) for x in k.split("|")): np.array(v)
            for k, v in payload.get("q", {}).items()
        }
        return agent


# ---------------------------------------------------------------------------
# RL environment
# ---------------------------------------------------------------------------

def step_environment(
    agent: RLPriceAgent,
    ctx: dict[str, float],
    price: float,
    action: int,
    demand_model: Any | None = None,
    base_demand: float | None = None,
    elasticity: float = -1.2,
    anchor_price: float | None = None,
) -> tuple[float, float, tuple, dict[str, float]]:
    """Advance the pricing environment by one step.

    Returns (next_price, reward, next_state, info). Demand is estimated
    with a constant-elasticity curve centered on the current demand level
    (from the ML model when available), then stock-capped.
    """
    unit_cost = ctx["unit_cost"]
    stock = ctx.get("stock", np.inf)
    next_price, violated = agent.safe_price(
        price, unit_cost, action, anchor_price=anchor_price
    )

    # Baseline demand level for this context. `ctx` must already contain
    # every model feature except `price`, which is set to next_price.
    if demand_model is not None:
        row = {f: float(ctx.get(f, 0.0)) for f in NUMERIC_FEATURES}
        row["price"] = next_price
        level = float(
            max(demand_model.predict(pd.DataFrame([row])[NUMERIC_FEATURES])[0], 0.0)
        )
    else:
        level = float(base_demand or 10.0)

    # Constant-elasticity adjustment from current price to next price.
    if price > 0:
        level *= (next_price / price) ** elasticity
    expected_demand = min(level, stock) if np.isfinite(stock) else level

    revenue = next_price * expected_demand
    gross_profit = (next_price - unit_cost) * expected_demand

    unmet = max(level - expected_demand, 0.0)
    stockout_pen = agent.stockout_penalty * unmet
    # Volatility penalty grows with the size of the price move.
    step_pct = abs(next_price / price - 1.0) if price > 0 else 0.0
    volatility_pen = agent.volatility_penalty * (step_pct / 0.05)

    reward = gross_profit + 0.1 * revenue - stockout_pen - volatility_pen

    next_ctx = dict(ctx)
    next_ctx["price"] = next_price
    next_ctx["stock"] = max(stock - expected_demand, 0.0) if np.isfinite(stock) else stock
    next_state = agent.discretize_state(next_ctx)
    info = {
        "expected_demand": float(expected_demand),
        "revenue": float(revenue),
        "gross_profit": float(gross_profit),
        "unmet": float(unmet),
        "violated": bool(violated),
        "next_price": float(next_price),
    }
    return next_price, float(reward), next_state, info


def train_rl_agent(
    df: pd.DataFrame,
    demand_model: Any | None = None,
    episodes: int = 12,
    guardrails: dict[str, float] | None = None,
    seed: int = 42,
) -> RLPriceAgent:
    """Train the Q-learning agent on historical SKU trajectories.

    Replays each SKU's timeline as an episode; context features come from
    the data, demand from the ML model when supplied.
    """
    g = dict(DEFAULTS)
    if guardrails:
        g.update(guardrails)
    agent = RLPriceAgent(
        min_margin_pct=g["min_margin_pct"],
        max_step_pct=g["max_step_pct"],
        stockout_penalty=g["stockout_penalty"],
        volatility_penalty=g["volatility_penalty"],
        seed=seed,
    )

    from src.data_pipeline import NUMERIC_FEATURES as FEATS

    for _ in range(episodes):
        for _sku_id, sku_df in df.groupby("sku_id"):
            sku_df = sku_df.sort_values("date")
            # Anchor each episode at the SKU's base price so guardrails
            # stay meaningful across the whole horizon.
            anchor = float(sku_df["base_price"].iloc[0])
            price = anchor
            for _, row in sku_df.iterrows():
                competitor_price = max(float(row["competitor_price"]), 0.01)
                ctx = {
                    "competitor_price": competitor_price,
                    "price_vs_comp": float(price / competitor_price),
                    "price_vs_base": float(price / max(float(row["base_price"]), 0.01)),
                    "stock_pressure": float(row.get("stock_pressure", 30.0)),
                    "promo_flag": float(row.get("promo_flag", 0.0)),
                    "dow": float(row["dow"]) if "dow" in row else 0.0,
                    "month": float(row["month"]) if "month" in row else 1.0,
                    "trend": float(row["trend"]) if "trend" in row else 0.0,
                    "lag_7": float(row.get("lag_7", 0.0)),
                    "lag_14": float(row.get("lag_14", 0.0)),
                    "roll_mean_7": float(row.get("roll_mean_7", 0.0)),
                    "roll_std_7": float(row.get("roll_std_7", 0.0)),
                }
                # Demand curve elasticity implied by this row's price gap.
                elasticity = float(
                    np.clip(
                        np.log(max(price, 0.01) / competitor_price), -2.5, -0.5
                    )
                )
                ctx["unit_cost"] = float(row["unit_cost"])
                ctx["stock"] = float(row.get("stock", 0.0))
                state = agent.discretize_state(ctx)
                action = agent.select_action(state)
                next_price, reward, next_state, _ = step_environment(
                    agent,
                    ctx,
                    price,
                    action,
                    demand_model=demand_model,
                    base_demand=float(row["units_sold"]),
                    elasticity=elasticity,
                    anchor_price=anchor,
                )
                agent.update(state, action, reward, next_state)
                price = next_price
        agent.decay()

    return agent


def save_models(models: dict[str, Any], directory: Path | str = ARTIFACT_DIR) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        joblib.dump(model, directory / f"{name}.joblib")


def load_models(directory: Path | str = ARTIFACT_DIR) -> dict[str, Any]:
    directory = Path(directory)
    models: dict[str, Any] = {}
    for path in directory.glob("*.joblib"):
        models[path.stem] = joblib.load(path)
    return models


if __name__ == "__main__":
    from src.data_pipeline import ensure_sample_csv, load_builtin_data, engineer_features

    ensure_sample_csv()
    df = engineer_features(load_builtin_data())
    models, metrics = train_demand_models(df)
    for name, m in metrics.items():
        print(name, m)
    agent = train_rl_agent(df, demand_model=models["xgboost"], episodes=3)
    agent.save()
    print("RL Q-states:", len(agent.q))
