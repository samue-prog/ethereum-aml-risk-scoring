import argparse
import os
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from fetch_onchain import fetch_combined_wallet_activity, generate_synthetic_eth_network
from vasp_allowlist import get_vasp_label, is_known_vasp


def extract_wallet_features(df: pd.DataFrame, extra_vasps: set | None = None) -> pd.DataFrame:
    """Build multi-asset velocity, structuring, VASP, and NetworkX graph features."""
    G = nx.DiGraph()
    for row in df.itertuples(index=False):
        if G.has_edge(row.from_address, row.to_address):
            G[row.from_address][row.to_address]["count"] += 1
        else:
            G.add_edge(row.from_address, row.to_address, count=1)

    degree_cent = nx.degree_centrality(G)
    wallets = sorted(set(df["from_address"]).union(set(df["to_address"])))

    funder_map = {}
    for w in wallets:
        in_txs = df[df["to_address"] == w]
        if not in_txs.empty:
            top_funder = in_txs.groupby("from_address")["amount"].sum().idxmax()
            funder_map[w] = top_funder
    funder_counts = pd.Series(funder_map).value_counts().to_dict() if funder_map else {}

    rows = []
    for w in wallets:
        in_txs = df[df["to_address"] == w]
        out_txs = df[df["from_address"] == w]
        all_txs = pd.concat([in_txs, out_txs]).sort_values("timestamp")

        eth_in = float(in_txs.loc[in_txs["asset"] == "ETH", "amount"].sum())
        eth_out = float(out_txs.loc[out_txs["asset"] == "ETH", "amount"].sum())
        usd_in = float(in_txs.loc[in_txs["is_stablecoin"], "amount"].sum())
        usd_out = float(out_txs.loc[out_txs["is_stablecoin"], "amount"].sum())

        eth_pt = (eth_out / max(eth_in, 1e-9)) if eth_in > 0 else 0.0
        usd_pt = (usd_out / max(usd_in, 1e-9)) if usd_in > 0 else 0.0
        passthrough_ratio = min(max(eth_pt, usd_pt), 2.0)

        structuring_tx_count = int(
            len(
                out_txs[
                    (out_txs["is_stablecoin"])
                    & (out_txs["amount"] >= 9000.0)
                    & (out_txs["amount"] < 10000.0)
                ]
            )
        )

        if len(all_txs) >= 2:
            diffs_mins = all_txs["timestamp"].diff().dropna().dt.total_seconds() / 60.0
            median_gap_mins = float(diffs_mins.median())
        else:
            median_gap_mins = 9999.0

        unique_peers = len(set(in_txs["from_address"]).union(set(out_txs["to_address"])))
        top_funder = funder_map.get(w)
        shared_funder_siblings = int(funder_counts.get(top_funder, 1)) if top_funder else 1
        funder_is_vasp = is_known_vasp(top_funder, extra_vasps) if top_funder else False

        rows.append(
            {
                "wallet": w,
                "entity_label": get_vasp_label(w, extra_vasps),
                "is_vasp": is_known_vasp(w, extra_vasps),
                "total_tx": len(in_txs) + len(out_txs),
                "out_tx_count": len(out_txs),
                "eth_inflow": round(eth_in, 4),
                "eth_outflow": round(eth_out, 4),
                "usd_stable_inflow": round(usd_in, 2),
                "usd_stable_outflow": round(usd_out, 2),
                "passthrough_ratio": round(passthrough_ratio, 3),
                "structuring_tx_count": structuring_tx_count,
                "median_tx_gap_mins": round(median_gap_mins, 2),
                "unique_counterparties": unique_peers,
                "degree_centrality": round(float(degree_cent.get(w, 0.0)), 4),
                "shared_funder_siblings": shared_funder_siblings,
                "funder_is_vasp": funder_is_vasp,
            }
        )

    return pd.DataFrame(rows)


def score_wallets(features_df: pd.DataFrame) -> pd.DataFrame:
    """Score wallets using IsolationForest + AML typologies + VASP FP suppression."""
    feature_cols = [
        "total_tx",
        "eth_inflow",
        "eth_outflow",
        "usd_stable_inflow",
        "usd_stable_outflow",
        "passthrough_ratio",
        "structuring_tx_count",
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
    suppressed_list = []

    for _, row in results.iterrows():
        score = float(row["ml_anomaly_score"]) * 40.0
        reasons = []
        suppressed = []

        if row["is_vasp"]:
            reasons.append("KNOWN_VASP_HUB")
            suppressed.append("SUPPRESSED_RETAIL_TYPOLOGIES_FOR_VASP")
            score = min(score, 35.0)  # Cap informational VASP monitoring score
        else:
            if row["ml_anomaly_score"] >= 0.70:
                reasons.append("ML_BEHAVIORAL_ANOMALY")

            # Typology 1: Rapid Pass-Through / Peel Chain (ETH or Stablecoin)
            high_value = row["eth_inflow"] >= 5.0 or row["usd_stable_inflow"] >= 10000.0
            if row["passthrough_ratio"] >= 0.85 and high_value and row["median_tx_gap_mins"] <= 15.0:
                score += 35.0
                reasons.append("RAPID_PASSTHROUGH_PEEL_CHAIN")

            # Typology 2: ERC-20 Stablecoin Sub-$10k Structuring / Smurfing
            if row["structuring_tx_count"] >= 3:
                score += 35.0
                reasons.append("STABLECOIN_SUB10K_STRUCTURING")

            # Typology 3: Unlabeled Sybil Ring (Suppressed if shared funder is a Known VASP)
            if row["shared_funder_siblings"] >= 5:
                if row["funder_is_vasp"]:
                    suppressed.append("SUPPRESSED_SYBIL_FROM_KNOWN_VASP")
                else:
                    score += 25.0
                    reasons.append("SYBIL_SHARED_FUNDER_RING")

            # Typology 4: High-Velocity Fan-Out Hub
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
        suppressed_list.append(" | ".join(suppressed) if suppressed else "NONE")

    results["aml_risk_score"] = final_scores
    results["risk_tier"] = tiers
    results["reason_codes"] = reasons_list
    results["suppressed_fp_flags"] = suppressed_list
    return results.sort_values("aml_risk_score", ascending=False).reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Ethereum Multi-Asset AML Risk Scoring Engine")
    parser.add_argument("--address", type=str, default=None, help="Target Ethereum wallet address")
    parser.add_argument("--mode", choices=["eth", "erc20", "all"], default="all", help="Asset scope for live Etherscan fetch")
    parser.add_argument("--vasp", action="append", default=[], help="Additional known VASP address(es) to allowlist")
    args = parser.parse_args()

    extra_vasps = {v.lower() for v in args.vasp}

    if args.address:
        print(f"[*] Fetching live Ethereum ({args.mode.upper()}) activity for {args.address}...")
        tx_df = fetch_combined_wallet_activity(args.address, mode=args.mode)
    else:
        print("[*] Running in offline multi-asset demo mode (ETH + USDT/USDC + VASP allowlist)...")
        tx_df = generate_synthetic_eth_network()

    features_df = extract_wallet_features(tx_df, extra_vasps=extra_vasps)
    scored_df = score_wallets(features_df)

    os.makedirs("outputs", exist_ok=True)
    out_path = "outputs/aml_risk_report.csv"
    scored_df.to_csv(out_path, index=False)

    print("\n=== TOP 12 FLAGGED WALLETS (STR / EDD TRIAGE) ===")
    cols = [
        "wallet",
        "entity_label",
        "aml_risk_score",
        "risk_tier",
        "eth_inflow",
        "usd_stable_inflow",
        "structuring_tx_count",
        "reason_codes",
        "suppressed_fp_flags",
    ]
    print(scored_df[cols].head(12).to_string(index=False))
    print(f"\n[+] Full report saved to {out_path}")


if __name__ == "__main__":
    main()
