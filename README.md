# Ethereum AML & On-Chain Risk Scoring Toolkit

An end-to-end Python forensic analytics and Anti-Money Laundering (AML) risk-scoring pipeline for Ethereum (`ETH`) wallets and transaction networks.

This project adapts banking transaction monitoring controls—velocity profiling, link analysis, and explainable risk scoring—to public Ethereum blockchain data.

## Features
- **On-Chain Ingestion (`src/fetch_onchain.py`):** Pulls live Ethereum transactions via the Etherscan V2 API, with an offline synthetic typology simulator (peel chains + Sybil funding rings) for reproducible testing.
- **Graph & Syndicate Detection (`src/aml_risk_engine.py`):** Uses `NetworkX` to detect multi-wallet funding clusters and high-centrality bridge nodes.
- **Hybrid ML + Rule Scoring:** Combines `scikit-learn` (`IsolationForest`) behavioral anomaly detection with AML typology rules to output a `0–100` risk score, tier (`LOW`/`MEDIUM`/`HIGH`/`CRITICAL`), and explainable reason codes for STR/EDD triage.

## Quick Start

Install dependencies and run in offline demo mode (peel-chain & Sybil ring simulation):

    pip install -r requirements.txt
    python src/aml_risk_engine.py

Or fetch live Ethereum transactions for a wallet (requires a free Etherscan API key in `.env`):

    python src/aml_risk_engine.py --address 0xYourTargetEthereumAddress

## Disclaimer
Built strictly for educational, research, and defensive AML/forensic analytics purposes using publicly available blockchain data.
