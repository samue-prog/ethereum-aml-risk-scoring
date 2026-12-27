import os
import time
import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


def fetch_etherscan_transactions(address: str, limit: int = 200) -> pd.DataFrame:
    """
    Fetch normal ETH transactions for a wallet using Etherscan API V2.
    Requires ETHERSCAN_API_KEY in your .env file.
    """
    api_key = os.getenv("ETHERSCAN_API_KEY")
    if not api_key:
        raise ValueError(
            "ETHERSCAN_API_KEY not found. Add it to your .env file or run in demo mode."
        )

    url = "https://api.etherscan.io/v2/api"
    params = {
        "chainid": 1,
        "module": "account",
        "action": "txlist",
        "address": address,
        "startblock": 0,
        "endblock": 99999999,
        "page": 1,
        "offset": limit,
        "sort": "asc",
        "apikey": api_key,
    }

    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()

    if payload.get("status") != "1" or not payload.get("result"):
        raise RuntimeError(f"Etherscan API error/empty result: {payload.get('message')}")

    df = pd.DataFrame(payload["result"])
    df["value_eth"] = df["value"].astype(float) / 1e18
    df["timestamp"] = pd.to_datetime(df["timeStamp"].astype(int), unit="s", utc=True)
    df = df.rename(columns={"from": "from_address", "to": "to_address"})
    df["from_address"] = df["from_address"].str.lower()
    df["to_address"] = df["to_address"].str.lower().fillna("contract_creation")
    df["is_error"] = df["isError"].astype(int)

    return df[["hash", "timestamp", "from_address", "to_address", "value_eth", "is_error"]]


def generate_synthetic_eth_network(seed: int = 42) -> pd.DataFrame:
    """
    Generate a realistic public-style Ethereum transaction graph containing:
    - Normal retail/DeFi wallets
    - A rapid pass-through laundering ('peel chain') wallet
    - A coordinated multi-wallet Sybil syndicate funded by one hub
    """
    rng = np.random.default_rng(seed)
    base_time = int(time.time()) - 86400 * 14
    records = []
    tx_idx = 0

    normal_wallets = [f"0xnormal_{i:02d}" for i in range(1, 26)]

    # 1. Normal background activity
    for _ in range(180):
        src, dst = rng.choice(normal_wallets, size=2, replace=False)
        ts = base_time + int(rng.integers(0, 86400 * 14))
        val = round(float(rng.lognormal(mean=-0.5, sigma=0.9)), 4)
        records.append((f"0xtx_{tx_idx:04d}", ts, src, dst, val, 0))
        tx_idx += 1

    # 2. Typology A: Rapid Pass-Through / Peel-Chain Wallet (0xlaunder_hub)
    peel_ts = base_time + 86400 * 5
    for hop in range(12):
        records.append((f"0xtx_{tx_idx:04d}", peel_ts + hop * 180, f"0xsource_{hop}", "0xlaunder_hub", 15.0, 0))
        tx_idx += 1
        records.append((f"0xtx_{tx_idx:04d}", peel_ts + hop * 180 + 45, "0xlaunder_hub", f"0xexit_{hop}", 14.85, 0))
        tx_idx += 1

    # 3. Typology B: Multi-Account Sybil Syndicate (1 funder -> 8 coordinated wallets)
    sybil_ts = base_time + 86400 * 9
    sybil_funder = "0xsybil_funder_master"
    for i in range(1, 9):
        mule = f"0xsybil_mule_{i:02d}"
        records.append((f"0xtx_{tx_idx:04d}", sybil_ts + i * 30, sybil_funder, mule, 0.25, 0))
        tx_idx += 1
        for j in range(4):
            records.append((f"0xtx_{tx_idx:04d}", sybil_ts + i * 30 + 60 + j * 20, mule, "0xairdrop_target", 0.05, 0))
            tx_idx += 1

    df = pd.DataFrame(
        records,
        columns=["hash", "timestamp", "from_address", "to_address", "value_eth", "is_error"],
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)
