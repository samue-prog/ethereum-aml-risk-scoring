import argparse
import os
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from fetch_onchain import fetch_etherscan_transactions, generate_synthetic_eth_network


def extract_wallet_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build velocity, pass-through, and NetworkX graph features per wallet."""
    G = nx.DiGraph()
    for row in df.itertuples(index=False):
        if G.has_edge(row.from_address, row.to_address):
            G[row.from_address][row.to_address]["weight"] += row.value_eth
            G[row.from_address][row.to_address]["count"] += 1
        else:
            G.add_edge(row.from_address, row.to_address, weight=row.value_eth, count=1)

    degree_cent = nx.degree_centrality(G)
    wallets = sorted(set(df["from_address"]).union(set(df["to_address"])))

    funder_map = {}
    for w in wallets:
        in_txs = df[df["to_address"] == w]
        if not in_txs.empty:
            top_funder = in_txs.groupby("from_address")["value_eth"].sum().idxmax()
            funder_map[w] = top_funder
    funder_counts = pd.Series(funder_map).value_counts().to_dict() if funder_map else {}

    rows = []
    for w in wallets:
        in_txs = df[df["to_address"] == w]
        out_txs = df[df["from_address"] == w]
        all_txs = pd.concat([in_txs, out_txs]).sort_values("timestamp")

        inflow = float(in_txs["value_eth"].sum())
        outflow = float(out_txs["value_eth"].sum())
        in_count = len(in_txs)
        out_count = len(out_txs)
        total_tx = in_count + out_count

        passthrough_ratio = min(outflow / max(inflow, 1e-9), 2.0) if inflow > 0 else 0.0

        if len(all_txs) >= 2:
            diffs_mins = all_txs["timestamp"].diff().dropna().dt.total_seconds() / 60.0
            median_gap_mins = float(diffs_mins.median())
        else:
            median_gap_mins = 9999.0

        unique_peers = len(set(in_txs["from_address"]).union(set(out_txs["to_address"])))
        top_funder = funder_map.get(w)
        shared_funder_siblings = int(funder_counts.get(top_funder, 1)) if top_funder else 1

        rows.append(
            {
                "wallet": w,
                "total_tx": total_tx,
                "in_tx_count": in_count,
                "out_tx_count": out_count,
                "inflow_eth": round(inflow, 4),
                "outflow_eth": round(outflow, 4),
                "passthrough_ratio": round(passthrough_ratio, 3),
                "median_tx_gap_mins": round(median_gap_mins, 2),
                "unique_counterparties": unique_peers,
                "degree_centrality": round(float(degree_cent.get(w, 0.0)), 4),
                "shared_funder_siblings": shared_funder_siblings,
            }
        )

    return pd.DataFrame(rows)


def score_wallets(features_df: pd.DataFrame) -> pd.DataFrame:
    """Combine IsolationForest anomaly scoring with explainable AML typology rules."""
    feature_cols = [
        "total_tx",
        "inflow_eth",
        "outflow_eth",
        "passthrough_ratio",
        "median_tx_gap_mins",
        "unique_counterparties",
        "degree_centrality",
        "shared_funder_siblings",
    ]

    X = StandardScaler().fit_transform(features_df[feature_cols].fillna(0))
    iso = IsolationForest(contamination=0.12, random_state=42)
    iso.fit(X)

    raw_scores = -iso.decision_function(X)
    min_s, max_s = raw_scores.min(), raw_scores.max()
    ml_anomaly = (raw_scores - min_s) / max(max_s - min_s, 1e-9)

    results = features_df.copy()
    results["ml_anomaly_score"] = np.round(ml_anomaly, 3)

    final_scores = []
    tiers = []
    reasons_list = []

    for _, row in results.iterrows():
        score = float(row["ml_anomaly_score"]) * 40.0
        reasons = []

        if row["ml_anomaly_score"] >= 0.70:
            reasons.append("ML_BEHAVIORAL_ANOMALY")

        if row["passthrough_ratio"] >= 0.85 and row["inflow_eth"] >= 5.0 and row["median_tx_gap_mins"] <= 15.0:
            score += 35.0
            reasons.append("RAPID_PASSTHROUGH_PEEL_CHAIN")

        if row["shared_funder_siblings"] >= 5:
            score += 25.0
            reasons.append("SYBIL_SHARED_FUNDER_RING")

        if row["out_tx_count"] >= 8 and row["unique_counterparties"] >= 6 and row["median_tx_gap_mins"] <= 10.0:
            score += 20.0
            reasons.append("HIGH_VELOCITY_FANOUT_HUB")

        score = round(min(score, 100.0), 1)
        if score >= 75:
            tier = "CRITICAL"
        elif score >= 50:
            tier = "HIGH"
        elif score >= 25:
            tier = "MEDIUM"
        else:
            tier = "LOW"

        if not reasons:
            reasons.append("NORMAL_ACTIVITY")

        final_scores.append(score)
        tiers.append(tier)
        reasons_list.append(" | ".join(reasons))

    results["aml_risk_score"] = final_scores
    results["risk_tier"] = tiers
    results["reason_codes"] = reasons_list
    return results.sort_values("aml_risk_score", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Ethereum On-Chain AML Risk Scoring Engine")
    parser.add_argument("--address", type=str, default=None, help="Target Ethereum wallet address")
    args = parser.parse_args()

    if args.address:
        print(f"[*] Fetching live Ethereum transactions for {args.address}...")
        tx_df = fetch_etherscan_transactions(args.address)
    else:
        print("[*] Running in offline demo mode (synthetic Ethereum AML network)...")
        tx_df = generate_synthetic_eth_network()

    features_df = extract_wallet_features(tx_df)
    scored_df = score_wallets(features_df)

    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/aml_risk_report.csv"
    scored_df.to_csv(out_path, index=False)

    print("\n=== TOP 10 FLAGGED WALLETS (STR / EDD TRIAGE) ===")
    cols = ["wallet", "aml_risk_score", "risk_tier", "inflow_eth", "passthrough_ratio", "shared_funder_siblings", "reason_codes"]
    print(scored_df[cols].head(10).to_string(index=False))
    print(f"\n[+] Full report saved to {out_path}")


if __name__ == "__main__":
    main()
