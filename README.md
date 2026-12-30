# Ethereum Multi-Asset AML & On-Chain Risk Scoring Toolkit

An end-to-end Python & SQL forensic analytics and Anti-Money Laundering (AML) risk-scoring pipeline for Ethereum (`ETH`) and `ERC-20` stablecoins (`USDT`, `USDC`).

This project adapts banking transaction monitoring controls, velocity profiling, sub-$10k structuring detection, VASP false-positive suppression, and link analysis to public Ethereum blockchain data.

## Features
- **Multi-Asset On-Chain Ingestion (`src/fetch_onchain.py`):** Pulls live `ETH` (`txlist`) and `ERC-20` (`tokentx`) transfers via Etherscan API V2, plus an offline multi-typology simulator.
- **VASP Allowlist & False-Positive Suppression (`src/vasp_allowlist.py`):** Distinguishes known exchange hubs from illicit Sybil syndicates while recording an explicit `suppressed_fp_flags` audit trail.
- **Hybrid ML + AML Typology Engine (`src/aml_risk_engine.py`):** Combines `scikit-learn` (`IsolationForest`), `NetworkX` link analysis, rapid peel-chain detection, and `$9,000–$9,999` stablecoin structuring rules into a `0–100` STR/EDD triage score.
- **Dune Analytics SQL Monitor (`sql/dune_erc20_aml_monitoring.sql`):** Production DuneSQL query for tracking 7-day `USDT`/`USDC` pass-through and structuring clusters.

## Quick Start

Install dependencies and run the offline multi-asset demo:

    pip install -r requirements.txt
    python src/aml_risk_engine.py

Run against a live Ethereum address (`ETH` + `ERC-20` combined):

    python src/aml_risk_engine.py --address 0xF977814e90dA44bFA03b6295A0616a897441aceC --mode all

Allowlist an additional exchange/VASP address dynamically during investigation:

    python src/aml_risk_engine.py --address 0xTargetAddress --vasp 0xExchangeHubAddress

## Disclaimer
Built strictly for educational, research, and defensive AML/forensic analytics purposes using publicly available blockchain data.
