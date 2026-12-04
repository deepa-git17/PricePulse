"""src/data_pipeline.py

Loads built-in or uploaded CSV retail data, cleans it, engineers
time-series and pricing features, and prepares train/test splits.

Run `python -m src.data_pipeline` to generate the built-in sample dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAMPLE_CSV_PATH = DATA_DIR / "sample_retail_data.csv"

# Canonical column names used across the whole project.
REQUIRED_COLUMNS = [
    "date",
    "sku_id",
    "category",
    "base_price",
    "unit_cost",
    "competitor_price",
    "stock",
    "promo_flag",
    "units_sold",
]

NUMERIC_FEATURES = [
    "price",
    "competitor_price",
    "price_vs_comp",
    "price_vs_base",
    "stock_pressure",
    "promo_flag",
    "dow",
    "month",
    "trend",
    "lag_7",
    "lag_14",
    "roll_mean_7",
    "roll_std_7",
]


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def generate_sample_data(
    n_skus: int = 12,
    n_days: int = 365,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic multi-SKU e-commerce/retail time-series dataset.

    One row per (date, SKU) with prices, competitor prices, stock,
    promotions, seasonality, and units sold driven by a latent
    price-elasticity demand curve plus noise.
    """
    rng = np.random.default_rng(seed)
    categories = ["Electronics", "Apparel", "Home & Kitchen", "Beauty", "Sports"]

    # Per-SKU static attributes.
    skus = []
    for i in range(n_skus):
        category = categories[i % len(categories)]
        base_price = round(float(rng.uniform(8.0, 220.0)), 2)
        skus.append(
            {
                "sku_id": f"SKU-{i + 1:03d}",
                "category": category,
                "base_price": base_price,
                # Margin between 25% and 55%.
                "unit_cost": round(base_price * float(rng.uniform(0.45, 0.75)), 2),
                # Elasticity: how strongly demand reacts to price (negative).
                "elasticity": float(rng.uniform(-2.2, -0.7)),
                "base_demand": float(rng.uniform(15, 90)),
            }
        )
    sku_df = pd.DataFrame(skus)

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days, freq="D")

    frames = []
    for _, sku in sku_df.iterrows():
        df = pd.DataFrame({"date": dates})
        df["sku_id"] = sku["sku_id"]
        df["category"] = sku["category"]
        df["base_price"] = sku["base_price"]
        df["unit_cost"] = sku["unit_cost"]

        # Current price: wanders around base price with occasional promos.
        noise = rng.normal(0, 0.03, n_days).cumsum() * 0.15
        price_factor = 1.0 + noise - noise.mean()
        promo = (rng.random(n_days) < 0.08).astype(int)
        price_factor = price_factor * (1 - 0.15 * promo)
        df["promo_flag"] = promo
        df["price"] = np.clip(
            sku["base_price"] * price_factor,
            sku["unit_cost"] * 0.95,
            None,
        ).round(2)

        # Competitor price tracks the market with its own noise.
        comp_noise = rng.normal(0, 0.05, n_days).cumsum() * 0.1
        df["competitor_price"] = (
            sku["base_price"] * (1.0 + comp_noise - comp_noise.mean())
        ).round(2)

        # Seasonality: yearly cycle + weekend uplift.
        day_of_year = df["date"].dt.day_of_year
        dow = df["date"].dt.day_of_week
        seasonal = (
            1.0
            + 0.18 * np.sin(2 * np.pi * (day_of_year / 365.0))
            + 0.10 * np.isin(dow, [5, 6]).astype(float)
            + 0.25 * promo
        )

        # Demand: constant-elasticity curve around the base price.
        price_ratio = df["price"] / sku["base_price"]
        lam = rng.poisson(
            np.clip(
                sku["base_demand"] * np.power(price_ratio, sku["elasticity"]) * seasonal,
                0.1,
                None,
            )
        )
        df["units_sold"] = lam.astype(int)

        # Stock: starts healthy, depleted by sales, restocked periodically.
        stock = np.zeros(n_days)
        level = sku["base_demand"] * 20
        for t in range(n_days):
            level = max(level - lam[t], 0)
            if level < sku["base_demand"] * 5:
                level = float(rng.uniform(15, 25) * sku["base_demand"])
            stock[t] = level
        df["stock"] = stock.astype(float)

        df["revenue"] = (df["price"] * df["units_sold"]).round(2)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["sku_id", "date"]).reset_index(drop=True)
    return out


def ensure_sample_csv(path: Path = SAMPLE_CSV_PATH) -> Path:
    """Create the sample CSV on disk if it does not exist yet."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_sample_data().to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------

def load_builtin_data(path: Path = SAMPLE_CSV_PATH) -> pd.DataFrame:
    """Load the built-in sample dataset, generating it on first use."""
    ensure_sample_csv(path)
    df = pd.read_csv(path, parse_dates=["date"])
    return clean_data(df)


COLUMN_ALIASES = {
    "date": ["date", "timestamp", "day", "order_date"],
    "sku_id": ["sku_id", "sku", "product_id", "product", "item_id", "item"],
    "category": ["category", "product_category", "dept", "department"],
    "base_price": ["base_price", "list_price", "reference_price", "msrp"],
    "unit_cost": ["unit_cost", "cost", "item_cost", "product_cost"],
    "competitor_price": ["competitor_price", "comp_price", "market_price", "rival_price"],
    "stock": ["stock", "inventory", "inventory_level", "on_hand", "stock_level"],
    "promo_flag": ["promo_flag", "promotion", "promo", "is_promo", "on_sale"],
    "price": ["price", "selling_price", "current_price", "unit_price", "sale_price"],
    "units_sold": ["units_sold", "units", "quantity", "qty", "sales", "demand"],
}


def map_uploaded_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Best-effort rename of common column names to canonical names.

    Returns the renamed frame and a list of still-missing required columns.
    """
    lowered = {c.strip().lower().replace(" ", "_"): c for c in df.columns}
    renames: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered and canonical not in df.columns:
                renames[lowered[alias]] = canonical
                break
    df = df.rename(columns=renames)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    return df, missing


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean missing/invalid values and enforce sane types and ranges."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "sku_id"])

    for col in ["base_price", "unit_cost", "price", "competitor_price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["units_sold"] = pd.to_numeric(df.get("units_sold"), errors="coerce").fillna(0)
    df["units_sold"] = df["units_sold"].clip(lower=0)
    df["stock"] = pd.to_numeric(df.get("stock"), errors="coerce").fillna(0).clip(lower=0)
    df["promo_flag"] = pd.to_numeric(df.get("promo_flag"), errors="coerce").fillna(0)
    df["promo_flag"] = (df["promo_flag"] > 0).astype(int)

    if "category" not in df.columns:
        df["category"] = "Unknown"
    if "base_price" not in df.columns or df["base_price"].isna().all():
        df["base_price"] = df["price"]
    if "price" not in df.columns:
        df["price"] = df["base_price"]
    if "unit_cost" not in df.columns:
        df["unit_cost"] = df["price"] * 0.6
    if "competitor_price" not in df.columns:
        df["competitor_price"] = df["base_price"]

    # Drop rows with non-positive prices or costs (invalid for pricing work).
    df = df[(df["price"] > 0) & (df["unit_cost"] > 0) & (df["base_price"] > 0)]
    df = df.dropna(subset=["price", "unit_cost", "base_price"])

    df["revenue"] = df["price"] * df["units_sold"]
    return df.sort_values(["sku_id", "date"]).reset_index(drop=True)


def load_uploaded_csv(file_obj) -> pd.DataFrame:
    """Load and validate an uploaded CSV; raises ValueError if unusable."""
    df = pd.read_csv(file_obj)
    df, missing = map_uploaded_columns(df)
    if len(missing) > 0:
        raise ValueError(
            "Uploaded CSV is missing required columns: "
            + ", ".join(missing)
            + ". Required: "
            + ", ".join(REQUIRED_COLUMNS)
        )
    df = clean_data(df)
    if df.empty:
        raise ValueError("Uploaded CSV has no usable rows after cleaning.")
    return df


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-series lags/rollings and pricing/competitive features.

    Expects a cleaned frame with canonical columns. Lags are computed per
    SKU so history is not leaked across products.
    """
    df = df.copy()
    df = df.sort_values(["sku_id", "date"]).reset_index(drop=True)

    grouped = df.groupby("sku_id", sort=False)

    # Time-series features.
    df["dow"] = df["date"].dt.dayofweek.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["trend"] = grouped.cumcount().astype(float)
    df["lag_7"] = grouped["units_sold"].shift(7)
    df["lag_14"] = grouped["units_sold"].shift(14)
    df["roll_mean_7"] = grouped["units_sold"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).mean()
    )
    df["roll_std_7"] = grouped["units_sold"].transform(
        lambda s: s.shift(1).rolling(7, min_periods=3).std()
    )
    # Fill early-history NaNs with the SKU's overall mean demand.
    sku_mean = grouped["units_sold"].transform("mean")
    for col in ["lag_7", "lag_14", "roll_mean_7", "roll_std_7"]:
        df[col] = df[col].fillna(sku_mean)

    # Pricing / competitive features.
    df["price_vs_comp"] = df["price"] / df["competitor_price"].clip(lower=0.01)
    df["price_vs_base"] = df["price"] / df["base_price"].clip(lower=0.01)
    avg_daily_sales = grouped["units_sold"].transform("mean").clip(lower=0.1)
    df["stock_pressure"] = (df["stock"] / avg_daily_sales).clip(upper=60)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(
        {
            "price_vs_comp": 1.0,
            "price_vs_base": 1.0,
            "stock_pressure": 30.0,
        }
    )
    return df


def prepare_datasets(df: pd.DataFrame, test_frac: float = 0.2):
    """Time-ordered train/test split: last `test_frac` of dates is test.

    Returns (X_train, y_train, X_test, y_test) using NUMERIC_FEATURES to
    predict units_sold.
    """
    features = [c for c in NUMERIC_FEATURES if c in df.columns]
    cutoff = df["date"].quantile(1 - test_frac)
    train = df[df["date"] < cutoff]
    test = df[df["date"] >= cutoff]
    return (
        train[features],
        train["units_sold"],
        test[features],
        test["units_sold"],
        features,
    )


def load_and_prepare(source: str = "builtin", upload=None) -> pd.DataFrame:
    """Convenience loader used by the app and simulator.

    source: "builtin" or "upload". upload: file-like CSV for "upload".
    Falls back to the built-in dataset when the upload is unusable.
    """
    if source == "upload" and upload is not None:
        try:
            return load_uploaded_csv(upload)
        except Exception:
            return load_builtin_data()
    return load_builtin_data()


if __name__ == "__main__":
    ensure_sample_csv()
    print(f"Sample dataset written to {SAMPLE_CSV_PATH}")
