import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import hashlib
import datetime

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# =========================
# SIMPLE BLOCKCHAIN (LEDGER)
# =========================
class SimpleBlockchain:
    """
    Tamper-evident ledger that matches:
    H_i = SHA256( H_(i-1) || T_i || N_i )
    where:
      - H_(i-1) = previous_hash
      - T_i     = transactions (data)
      - N_i     = nonce
    """
    def __init__(self, seed: int = 42):
        self.chain = []
        self.rng = np.random.default_rng(seed)
        # Genesis block
        self.create_block(transactions={"genesis": True}, previous_hash="0")

    @staticmethod
    def _sha256_hex(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()

    def create_block(self, transactions: dict, previous_hash: str) -> dict:
        # N_i
        nonce = int(self.rng.integers(0, 10**9))

        # H_i = SHA256(H_(i-1) || T_i || N_i)
        payload = f"{previous_hash}|{transactions}|{nonce}"
        current_hash = self._sha256_hex(payload)

        block = {
            "index": len(self.chain) + 1,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "transactions": transactions,   # T_i
            "nonce": nonce,                 # N_i
            "previous_hash": previous_hash, # H_(i-1)
            "hash": current_hash            # H_i
        }
        self.chain.append(block)
        return block

    def last_hash(self) -> str:
        return self.chain[-1]["hash"]

    def is_valid(self) -> bool:
        """
        Validates hash linking + recomputes each block hash using:
        H_i = SHA256(H_(i-1) || T_i || N_i)
        """
        for i in range(1, len(self.chain)):
            prev = self.chain[i - 1]
            cur = self.chain[i]

            if cur["previous_hash"] != prev["hash"]:
                return False

            payload = f"{cur['previous_hash']}|{cur['transactions']}|{cur['nonce']}"
            expected_hash = self._sha256_hex(payload)

            if cur["hash"] != expected_hash:
                return False

        # also validate genesis hash
        genesis = self.chain[0]
        payload0 = f"{genesis['previous_hash']}|{genesis['transactions']}|{genesis['nonce']}"
        if genesis["hash"] != self._sha256_hex(payload0):
            return False

        return True


# ===============================
# 1) SYNTHETIC USD/FX GENERATION
# ===============================
def make_synthetic_usd_dataset(
    n: int = 5000,
    seed: int = 42,
    start_price: float = 1.0,
    start_date: str = "2010-01-01",
    freq: str = "B",
    risk_noise_std: float = 0.03,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n, freq=freq)

    inflation_pct = np.clip(rng.normal(3.0, 1.2, n).cumsum() / 250 + 3.0, 0.0, 12.0)
    rate_diff_pct = np.clip(rng.normal(0.0, 0.4, n).cumsum() / 120, -4.0, 4.0)
    risk_sentiment = np.tanh(rng.normal(0.0, 1.0, n).cumsum() / 60)
    oil_index = np.clip(80 + rng.normal(0.0, 1.2, n).cumsum(), 50, 160)

    base_vol = 0.006
    regime = rng.choice([0, 1], size=n, p=[0.85, 0.15])
    vol = base_vol * (1 + 2.5 * regime)

    drift = (
        0.00010
        + 0.00005 * (inflation_pct - 3.0) / 10.0
        - 0.00008 * rate_diff_pct
        + 0.00010 * (-risk_sentiment)
        + 0.00003 * (oil_index - 80) / 100.0
    )

    shocks = rng.normal(0.0, 1.0, n)
    log_ret = drift + vol * shocks

    close = np.zeros(n, dtype=float)
    close[0] = start_price
    for t in range(1, n):
        close[t] = close[t - 1] * np.exp(log_ret[t])

    open_ = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.0015, n))
    spread = np.abs(rng.normal(0.0, 0.004, n)) + 0.001
    high = np.maximum(open_, close) * (1 + spread)
    low = np.minimum(open_, close) * (1 - spread)
    volume = (1e6 * (1 + 40 * vol) * np.exp(rng.normal(0, 0.25, n))).astype(int)

    df = pd.DataFrame({
        "date": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
        "log_return": log_ret,
        "inflation_pct": inflation_pct,
        "rate_diff_pct": rate_diff_pct,
        "risk_sentiment": risk_sentiment,
        "oil_index": oil_index
    })

    df["sma_20"] = df["close"].rolling(20).mean()
    df["sma_60"] = df["close"].rolling(60).mean()
    df["vol_20d"] = df["log_return"].rolling(20).std() * np.sqrt(252)

    delta = df["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / (loss + 1e-9)
    df["rsi_14"] = 100 - (100 / (1 + rs))

    v = df["vol_20d"].fillna(df["vol_20d"].mean())
    inf = df["inflation_pct"]
    sent = df["risk_sentiment"]
    rsi = df["rsi_14"].fillna(50)

    raw_risk = (
        1.8 * (v / (v.median() + 1e-9))
        + 0.9 * (inf / 10.0)
        + 1.2 * (-sent)
        + 0.4 * np.abs((rsi - 50) / 50.0)
        + rng.normal(0, risk_noise_std, len(df))
    )
    risk_index = 100 / (1 + np.exp(-2.3 * (raw_risk - raw_risk.mean())))
    df["risk_index"] = np.clip(risk_index, 0, 100)

    df = df.dropna().reset_index(drop=True)
    return df


# ==================================
# 2) INDUSTRIAL FEATURE GENERATION
# ==================================
def build_industrial_features_from_fx(
    df_fx: pd.DataFrame,
    seed: int = 42,
    energy_noise_std: float = 0.003,
    demand_noise_std: float = 2.0,
    supply_noise_std: float = 0.02,
    cost_noise_std: float = 3000.0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(df_fx)

    fx_volatility_pct = np.clip(df_fx["vol_20d"].to_numpy() * 100, 0.1, 25.0)
    inflation_pct = df_fx["inflation_pct"].to_numpy()

    oil = df_fx["oil_index"].to_numpy()
    energy_price_usd_kwh = 0.06 + 0.0020 * (oil - 50) / (160 - 50) + rng.normal(0, energy_noise_std, n)
    energy_price_usd_kwh = np.clip(energy_price_usd_kwh, 0.05, 0.30)

    sent = df_fx["risk_sentiment"].to_numpy()
    demand_index = 85 + 18 * (sent) + rng.normal(0, demand_noise_std, n)
    demand_index = np.clip(demand_index, 40, 130)

    supply_stability = 0.85 - 0.015 * fx_volatility_pct - 0.10 * (-sent) + rng.normal(0, supply_noise_std, n)
    supply_stability = np.clip(supply_stability, 0.0, 1.0)

    base_cost = (
        50_000
        + 8000 * (inflation_pct / 10)
        + 90_000 * (energy_price_usd_kwh - 0.05)
        + 2000 * fx_volatility_pct
    )
    production_cost_usd = base_cost + rng.normal(0, cost_noise_std, n)
    production_cost_usd = np.clip(production_cost_usd, 20_000, 250_000)

    return pd.DataFrame({
        "date": df_fx["date"].values,
        "production_cost_usd": production_cost_usd,
        "energy_price_usd_kwh": energy_price_usd_kwh,
        "demand_index": demand_index,
        "inflation_pct": inflation_pct,
        "fx_volatility_pct": fx_volatility_pct,
        "supply_stability": supply_stability,
        "risk_index": df_fx["risk_index"].to_numpy()
    })


# ==================================
# 3) TRAIN MODEL + HEDGING + BLOCKCHAIN + PLOT
# ==================================
def train_mlp_risk_predictor(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
    save_outputs: bool = True
) -> None:
    features = [
        "production_cost_usd",
        "energy_price_usd_kwh",
        "demand_index",
        "inflation_pct",
        "fx_volatility_pct",
        "supply_stability"
    ]

    X = df[features].to_numpy()
    y = df["risk_index"].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    print("[INFO] Training started...")

    model = MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        batch_size=256,
        alpha=1e-4,
        max_iter=2500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=seed,
        verbose=True
    )

    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)

    mse = mean_squared_error(y_test, pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, pred)
    r2 = r2_score(y_test, pred)

    print("\n=== RESULTS ===")
    print(f"MSE={mse:.3f}  RMSE={rmse:.3f}  MAE={mae:.3f}  R2={r2:.4f}")

    # ---- Hedging decision from predicted risk ----
    df_test = pd.DataFrame({
        "date": df.loc[df.index[X_test_s.shape[0]*0:]].iloc[:len(y_test)].get("date", pd.NaT),  # safe if date exists
        "real_risk": y_test,
        "predicted_risk": pred
    })

    df_test["hedge_strategy"] = np.where(
        df_test["predicted_risk"] >= 70, "FULL_HEDGE_100",
        np.where(df_test["predicted_risk"] >= 40, "PARTIAL_HEDGE_50", "NO_HEDGE")
    )

    print("\n=== HEDGING DISTRIBUTION ===")
    print(df_test["hedge_strategy"].value_counts())

    # ---- Blockchain storage (matches your formula) ----
    print("\n[INFO] Storing predictions + hedging decisions on SimpleBlockchain...")
    bc = SimpleBlockchain(seed=seed)

    for i in range(len(df_test)):
        tx = {
            "real_risk": float(df_test.iloc[i]["real_risk"]),
            "predicted_risk": float(df_test.iloc[i]["predicted_risk"]),
            "hedge_strategy": str(df_test.iloc[i]["hedge_strategy"])
        }
        bc.create_block(transactions=tx, previous_hash=bc.last_hash())

    print("[OK] Blockchain blocks:", len(bc.chain))
    print("[OK] Blockchain valid:", bc.is_valid())
    print("[OK] Last block hash:", bc.last_hash())

    if save_outputs:
        pd.DataFrame(bc.chain).to_csv("blockchain_ledger.csv", index=False)
        df_test.to_csv("hedging_decisions_testset.csv", index=False)
        print("[OK] Saved: blockchain_ledger.csv")
        print("[OK] Saved: hedging_decisions_testset.csv")

    # ---- Plot: Real vs Predicted Risk ----
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, pred, alpha=0.5)
    plt.xlabel("Real Risk Index")
    plt.ylabel("Predicted Risk Index")
    plt.title("Real vs Predicted Risk")

    min_val = float(min(np.min(y_test), np.min(pred)))
    max_val = float(max(np.max(y_test), np.max(pred)))
    plt.plot([min_val, max_val], [min_val, max_val])

    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ===============================
# MAIN
# ===============================
def main():
    print("[INFO] Generating synthetic dataset...")
    df_fx = make_synthetic_usd_dataset(
        n=5000,
        seed=42,
        start_price=1.0,
        risk_noise_std=0.03
    )

    print("[INFO] Building industrial features...")
    df_ind = build_industrial_features_from_fx(
        df_fx,
        seed=42,
        energy_noise_std=0.003,
        demand_noise_std=2.0,
        supply_noise_std=0.02,
        cost_noise_std=3000.0
    )

    df_ind.to_csv("industrial_fx_combined_usd.csv", index=False)
    print("[OK] Saved: industrial_fx_combined_usd.csv")
    print("[OK] Rows:", len(df_ind))

    train_mlp_risk_predictor(df_ind, test_size=0.2, seed=42, save_outputs=True)


if __name__ == "__main__":
    main()
