import os
import time
from pathlib import Path
import requests
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from vasp_allowlist import STABLECOIN_CONTRACTS, STABLECOIN_SYMBOLS

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

STANDARD_COLUMNS = [
    "hash",
    "timestamp",
    "from_address",
    "to_address",
    "amount",
    "asset",
    "is_stablecoin",
    "is_error",
]


def _get_api_key() -> str:
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    api_key = (os.getenv("ETHERSCAN_API_KEY") or "").strip()
    if not api_key or api_key == "your_etherscan_api_key_here":
        raise ValueError(
            f"Valid ETHERSCAN_API_KEY not found in {ENV_PATH}. "
            "Add your real key to .env or run without --address for demo mode."
        )
    return api_key


def _call_etherscan(params: dict) -> list:
    url = "https://api.etherscan.io/v2/api"
    response = requests.get(url, params=params, timeout=20)
    response.raise_for_status()
    payload = response.json()

    status = str(payload.get("status", "0"))
    message = str(payload.get("message", ""))
    result = payload.get("result", [])

    if status == "1" and isinstance(result, list):
        return result
    if "No transactions found" in message or "No token transfers found" in message:
        return []
    raise RuntimeError(f"Etherscan API error: {message} | {result}")


def fetch_etherscan_transactions(address: str, limit: int = 200) -> pd.DataFrame:
    """Fetch normal ETH transactions for an address via Etherscan API V2."""
    api_key = _get_api_key()
    rows = _call_etherscan(
        {
            "chainid": 1,
            "module": "account",
            "action": "txlist",
            "address": address,
            "startblock": 0,
            "endblock": 99999999,
            "page": 1,
            "offset": limit,
            "sort": "desc",
            "apikey": api_key,
        }
    )
    if not rows:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    df = pd.DataFrame(rows)
    df["amount"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0) / 1e18
    df["timestamp"] = pd.to_datetime(df["timeStamp"].astype(int), unit="s", utc=True)
    df = df.rename(columns={"from": "from_address", "to": "to_address"})
    df["from_address"] = df["from_address"].str.lower()
    df["to_address"] = df["to_address"].str.lower().replace("", "contract_creation").fillna("contract_creation")
    df["asset"] = "ETH"
    df["is_stablecoin"] = False
    df["is_error"] = pd.to_numeric(df.get("isError", 0), errors="coerce").fillna(0).astype(int)

    return df[STANDARD_COLUMNS]


def fetch_erc20_transfers(address: str, limit: int = 200) -> pd.DataFrame:
    """Fetch ERC-20 token transfers (USDT, USDC, etc.) via Etherscan API V2."""
    api_key = _get_api_key()
    rows = _call_etherscan(
        {
            "chainid": 1,
            "module": "account",
            "action": "tokentx",
            "address": address,
            "startblock": 0,
            "endblock": 99999999,
            "page": 1,
            "offset": limit,
            "sort": "desc",
            "apikey": api_key,
        }
    )
    if not rows:
        return pd.DataFrame(columns=STANDARD_COLUMNS)

    df = pd.DataFrame(rows)
    decimals = pd.to_numeric(df.get("tokenDecimal", 18), errors="coerce").fillna(18).clip(0, 36).astype(int)
    raw_val = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    df["amount"] = raw_val / (10.0 ** decimals)
    df["timestamp"] = pd.to_datetime(df["timeStamp"].astype(int), unit="s", utc=True)
    df = df.rename(columns={"from": "from_address", "to": "to_address"})
    df["from_address"] = df["from_address"].str.lower()
    df["to_address"] = df["to_address"].str.lower().fillna("unknown")
    df["asset"] = df.get("tokenSymbol", "ERC20").fillna("ERC20").str.upper()

    contracts = df.get("contractAddress", "").astype(str).str.lower()
    df["is_stablecoin"] = contracts.isin(STABLECOIN_CONTRACTS) | df["asset"].isin(STABLECOIN_SYMBOLS)
    df["is_error"] = 0

    return df[STANDARD_COLUMNS]


def fetch_combined_wallet_activity(address: str, mode: str = "all", limit: int = 200) -> pd.DataFrame:
    """Fetch ETH, ERC-20, or combined wallet activity."""
    frames = []
    if mode in ("eth", "all"):
        frames.append(fetch_etherscan_transactions(address, limit=limit))
    if mode in ("erc20", "all"):
        if mode == "all":
            time.sleep(0.25)  # Respect Etherscan free-tier rate limit
        frames.append(fetch_erc20_transfers(address, limit=limit))

    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        raise RuntimeError(f"No {mode.upper()} transactions found for {address}.")

    combined = pd.concat(non_empty, ignore_index=True)
    return combined.sort_values("timestamp").reset_index(drop=True)


def generate_synthetic_eth_network(seed: int = 42) -> pd.DataFrame:
    """
    Generate a multi-asset (ETH + USDT/USDC) synthetic Ethereum transaction graph:
    - Normal retail ETH & stablecoin wallets
    - Rapid ETH pass-through laundering ('peel chain')
    - Unlabeled Sybil funding ring
    - Sub-$10k ERC-20 stablecoin structuring ('smurfing') hub
    - Known VASP withdrawal hub (demonstrating false-positive suppression)
    """
    rng = np.random.default_rng(seed)
    base_time = int(time.time()) - 86400 * 14
    records = []
    tx_idx = 0

    normal_wallets = [f"0xnormal_{i:02d}" for i in range(1, 26)]

    # 1. Normal background ETH & USDC activity
    for _ in range(160):
        src, dst = rng.choice(normal_wallets, size=2, replace=False)
        ts = base_time + int(rng.integers(0, 86400 * 14))
        if rng.random() < 0.65:
            val = round(float(rng.lognormal(mean=-0.5, sigma=0.8)), 4)
            records.append((f"0xtx_{tx_idx:04d}", ts, src, dst, val, "ETH", False, 0))
        else:
            val = round(float(rng.uniform(150.0, 2800.0)), 2)
            records.append((f"0xtx_{tx_idx:04d}", ts, src, dst, val, "USDC", True, 0))
        tx_idx += 1

    # 2. Typology A: Rapid ETH Peel-Chain Wallet (0xlaunder_hub)
    peel_ts = base_time + 86400 * 5
    for hop in range(12):
        records.append((f"0xtx_{tx_idx:04d}", peel_ts + hop * 180, f"0xsource_{hop}", "0xlaunder_hub", 15.0, "ETH", False, 0))
        tx_idx += 1
        records.append((f"0xtx_{tx_idx:04d}", peel_ts + hop * 180 + 45, "0xlaunder_hub", f"0xexit_{hop}", 14.85, "ETH", False, 0))
        tx_idx += 1

    # 3. Typology B: Unlabeled Sybil Syndicate (1 funder -> 8 mule wallets)
    sybil_ts = base_time + 86400 * 9
    for i in range(1, 9):
        mule = f"0xsybil_mule_{i:02d}"
        records.append((f"0xtx_{tx_idx:04d}", sybil_ts + i * 30, "0xsybil_funder_master", mule, 0.25, "ETH", False, 0))
        tx_idx += 1
        for j in range(4):
            records.append((f"0xtx_{tx_idx:04d}", sybil_ts + i * 30 + 60 + j * 20, mule, "0xairdrop_target", 0.05, "ETH", False, 0))
            tx_idx += 1

    # 4. Typology C: ERC-20 Stablecoin Structuring / Smurfing (sub-$10k splits)
    smurf_ts = base_time + 86400 * 11
    records.append((f"0xtx_{tx_idx:04d}", smurf_ts, "0xillicit_bridge", "0xstable_smurf_hub", 48500.0, "USDT", True, 0))
    tx_idx += 1
    for k in range(5):
        amt = round(9500.0 + k * 75.0, 2)  # Repeated $9,500-$9,800 structuring band
        records.append((f"0xtx_{tx_idx:04d}", smurf_ts + 90 + k * 60, "0xstable_smurf_hub", f"0xcashout_mule_{k}", amt, "USDT", True, 0))
        tx_idx += 1

    # 5. Known VASP (Binance Cold Wallet 20) distributing to 7 normal users (should NOT trigger Sybil)
    vasp_addr = "0xf977814e90da44bfa03b6295a0616a897441acec"
    vasp_ts = base_time + 86400 * 12
    for u in range(1, 8):
        records.append((f"0xtx_{tx_idx:04d}", vasp_ts + u * 600, vasp_addr, f"0xvasp_user_{u:02d}", 2.5, "ETH", False, 0))
        tx_idx += 1

    df = pd.DataFrame(records, columns=STANDARD_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)
