import os
import sys
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aml_risk_engine import extract_wallet_features, score_wallets
from fetch_onchain import fetch_combined_wallet_activity, generate_synthetic_eth_network

st.set_page_config(
    page_title="Ethereum AML & On-Chain Forensics",
    page_icon="🔍",
    layout="wide",
)

TIER_COLORS = {
    "CRITICAL": "#ef4444",
    "HIGH": "#f97316",
    "MEDIUM": "#eab308",
    "LOW": "#22c55e",
}


def build_network_figure(tx_df: pd.DataFrame, scored_df: pd.DataFrame, max_nodes: int = 60) -> go.Figure:
    """Create an interactive NetworkX + Plotly transaction flow graph."""
    score_lookup = scored_df.set_index("wallet").to_dict("index")

    # Prioritize highest-risk / highest-activity wallets so the graph stays readable
    top_wallets = set(scored_df.head(max_nodes)["wallet"])
    sub_df = tx_df[
        tx_df["from_address"].isin(top_wallets) & tx_df["to_address"].isin(top_wallets)
    ]
    if sub_df.empty:
        sub_df = tx_df.head(100)

    G = nx.DiGraph()
    for row in sub_df.itertuples(index=False):
        if G.has_edge(row.from_address, row.to_address):
            G[row.from_address][row.to_address]["tx_count"] += 1
        else:
            G.add_edge(row.from_address, row.to_address, tx_count=1)

    pos = nx.spring_layout(G, k=0.75, iterations=40, seed=42)

    edge_x, edge_y = [], []
    for src, dst in G.edges():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=0.9, color="#64748b"),
        hoverinfo="none",
        mode="lines",
    )

    node_x, node_y, node_colors, node_sizes, node_text = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        info = score_lookup.get(node, {})
        tier = info.get("risk_tier", "LOW")
        score = info.get("aml_risk_score", 0.0)
        label = info.get("entity_label", "UNLABELED")
        reasons = info.get("reason_codes", "N/A")
        eth_in = info.get("eth_inflow", 0.0)
        usd_in = info.get("usd_stable_inflow", 0.0)

        node_x.append(x)
        node_y.append(y)
        node_colors.append(TIER_COLORS.get(tier, "#94a3b8"))
        node_sizes.append(12 + min(score * 0.25, 24))
        short_addr = f"{node[:10]}...{node[-6:]}" if len(node) > 18 else node
        node_text.append(
            f"<b>{short_addr}</b><br>"
            f"Entity: {label}<br>"
            f"Risk Score: {score} ({tier})<br>"
            f"ETH In: {eth_in:,.2f} | Stable In: ${usd_in:,.2f}<br>"
            f"Flags: {reasons}"
        )

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers",
        hoverinfo="text",
        text=node_text,
        marker=dict(
            color=node_colors,
            size=node_sizes,
            line=dict(width=1.5, color="#0f172a"),
        ),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        title="On-Chain Wallet Link & Flow Network (Top Flagged Nodes)",
        showlegend=False,
        hovermode="closest",
        margin=dict(b=10, l=10, r=10, t=40),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        height=430,
    )
    return fig


def build_risk_bar_figure(scored_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of top 12 risk-scored wallets."""
    top12 = scored_df.head(12).iloc[::-1]
    short_labels = [
        f"{w[:10]}...{w[-4:]}" if len(w) > 16 else w for w in top12["wallet"]
    ]
    colors = [TIER_COLORS.get(t, "#94a3b8") for t in top12["risk_tier"]]

    fig = go.Figure(
        go.Bar(
            x=top12["aml_risk_score"],
            y=short_labels,
            orientation="h",
            marker_color=colors,
            text=top12["risk_tier"],
            textposition="auto",
            hovertext=top12["reason_codes"],
        )
    )
    fig.update_layout(
        title="Top 12 Flagged Wallets by AML Risk Score",
        xaxis_title="AML Risk Score (0 - 100)",
        xaxis=dict(range=[0, 105]),
        margin=dict(b=30, l=10, r=10, t=40),
        height=430,
    )
    return fig


def run_analysis(mode_choice: str, address: str, asset_mode: str, vasp_input: str, api_key_input: str):
    extra_vasps = {v.strip().lower() for v in vasp_input.split(",") if v.strip()}

    if mode_choice == "Live Etherscan Lookup":
        if api_key_input.strip():
            os.environ["ETHERSCAN_API_KEY"] = api_key_input.strip()
        else:
            try:
                if "ETHERSCAN_API_KEY" in st.secrets:
                    os.environ["ETHERSCAN_API_KEY"] = str(st.secrets["ETHERSCAN_API_KEY"]).strip()
            except Exception:
                pass

        tx_df = fetch_combined_wallet_activity(address.strip(), mode=asset_mode)
    else:
        tx_df = generate_synthetic_eth_network()

    features_df = extract_wallet_features(tx_df, extra_vasps=extra_vasps)
    scored_df = score_wallets(features_df)
    return tx_df, scored_df


# --- UI Header ---
st.title("Ethereum Multi-Asset AML & On-Chain Forensics")
st.caption(
    "Hybrid IsolationForest + NetworkX link analysis + AML typology scoring (ETH & ERC-20 USDT/USDC) | Built by Moturi Samwel Mauti, CFE"
)

# --- Sidebar ---
with st.sidebar:
    st.header("Investigation Controls")
    mode_choice = st.radio(
        "Data Source",
        ["Offline Multi-Asset Demo", "Live Etherscan Lookup"],
        index=0,
    )

    address = st.text_input(
        "Target Ethereum Address (0x...)",
        value="0xF977814e90dA44bFA03b6295A0616a897441aceC",
        disabled=(mode_choice == "Offline Multi-Asset Demo"),
    )
    asset_mode = st.selectbox(
        "Asset Scope (Live Mode)",
        ["all", "eth", "erc20"],
        index=0,
        disabled=(mode_choice == "Offline Multi-Asset Demo"),
    )
    vasp_input = st.text_input(
        "Extra VASP Allowlist (comma-separated 0x...)",
        value="",
        help="Optional exchange/custodian addresses to suppress downstream Sybil false positives.",
    )
    api_key_input = st.text_input(
        "Etherscan API Key (optional for Live Mode)",
        type="password",
        help="Uses local .env or Streamlit Secrets if left blank.",
        disabled=(mode_choice == "Offline Multi-Asset Demo"),
    )

    run_clicked = st.button("Run AML Investigation", type="primary", use_container_width=True)

# Auto-run demo on initial visit
if "scored_df" not in st.session_state or run_clicked:
    try:
        with st.spinner("Running on-chain feature extraction, NetworkX graph, and ML risk scoring..."):
            tx_df, scored_df = run_analysis(mode_choice, address, asset_mode, vasp_input, api_key_input)
        st.session_state["tx_df"] = tx_df
        st.session_state["scored_df"] = scored_df
        st.session_state["last_source"] = (
            f"Live Etherscan ({address})" if mode_choice == "Live Etherscan Lookup" else "Offline Multi-Asset Demo"
        )
    except Exception as exc:
        st.error(f"Investigation failed: {exc}")

if "scored_df" in st.session_state:
    tx_df = st.session_state["tx_df"]
    scored_df = st.session_state["scored_df"]

    st.info(f"Active Dataset: **{st.session_state['last_source']}** ({len(tx_df):,} transactions analyzed)")

    # KPI Row
    high_risk_count = int(scored_df["risk_tier"].isin(["CRITICAL", "HIGH"]).sum())
    suppressed_count = int((scored_df["suppressed_fp_flags"] != "NONE").sum())
    total_stable_vol = float(scored_df["usd_stable_inflow"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Wallets Analyzed", f"{len(scored_df):,}")
    c2.metric("CRITICAL / HIGH Alerts", f"{high_risk_count:,}")
    c3.metric("VASP False Positives Suppressed", f"{suppressed_count:,}")
    c4.metric("Stablecoin Inflow Analyzed", f"${total_stable_vol:,.0f}")

    # Charts Row
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(build_risk_bar_figure(scored_df), use_container_width=True)
    with col_right:
        st.plotly_chart(build_network_figure(tx_df, scored_df), use_container_width=True)

    # Triage Table
    st.subheader("STR / EDD Triage Queue")
    selected_tiers = st.multiselect(
        "Filter by Risk Tier",
        ["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
    )
    filtered_df = scored_df[scored_df["risk_tier"].isin(selected_tiers)]

    display_cols = [
        "wallet",
        "entity_label",
        "aml_risk_score",
        "risk_tier",
        "eth_inflow",
        "usd_stable_inflow",
        "passthrough_ratio",
        "structuring_tx_count",
        "reason_codes",
        "suppressed_fp_flags",
    ]
    st.dataframe(filtered_df[display_cols], use_container_width=True, hide_index=True)

    csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered STR/EDD Report (CSV)",
        data=csv_bytes,
        file_name="ethereum_aml_risk_report.csv",
        mime="text/csv",
    )
