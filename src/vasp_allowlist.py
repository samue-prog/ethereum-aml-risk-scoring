"""
Registry of known Virtual Asset Service Providers (VASPs), exchange hubs,
and system contracts used to suppress downstream Sybil false positives
while preserving full AML auditability.
"""

KNOWN_VASPS = {
    "0xf977814e90da44bfa03b6295a0616a897441acec": "Binance: Cold Wallet 20",
    "0x3f5ce5fbfe3e9af3971dd833d26ba9b5c936f0be": "Binance: Hot Wallet",
    "0x0000000000000000000000000000000000000000": "Ethereum: Zero / Mint-Burn",
}

STABLECOIN_CONTRACTS = {
    "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT",
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC",
}

STABLECOIN_SYMBOLS = {"USDT", "USDC", "DAI", "FDUSD", "PYUSD"}


def get_vasp_label(address: str, extra_vasps: set | None = None) -> str:
    addr = address.lower()
    if addr in KNOWN_VASPS:
        return KNOWN_VASPS[addr]
    if extra_vasps and addr in extra_vasps:
        return "User-Specified Known VASP"
    return "UNLABELED"


def is_known_vasp(address: str, extra_vasps: set | None = None) -> bool:
    addr = address.lower()
    return addr in KNOWN_VASPS or (extra_vasps is not None and addr in extra_vasps)
