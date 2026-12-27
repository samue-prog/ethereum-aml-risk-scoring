-- ============================================================================
-- Ethereum ERC-20 Stablecoin (USDT / USDC) AML & Structuring Monitor (DuneSQL)
-- Paste directly into https://dune.com/queries to build a live compliance dashboard
-- ============================================================================

WITH stablecoin_transfers AS (
    SELECT
        evt_block_time,
        evt_tx_hash,
        "from" AS from_address,
        "to" AS to_address,
        CASE
            WHEN contract_address = 0xdac17f958d2ee523a2206206994597c13d831ec7 THEN 'USDT'
            WHEN contract_address = 0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48 THEN 'USDC'
        END AS token_symbol,
        CAST(value AS DOUBLE) / 1e6 AS amount_usd
    FROM erc20_ethereum.evt_Transfer
    WHERE contract_address IN (
        0xdac17f958d2ee523a2206206994597c13d831ec7, -- Tether USD (USDT)
        0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48  -- USD Coin (USDC)
    )
      AND evt_block_time >= NOW() - INTERVAL '7' DAY
      AND CAST(value AS DOUBLE) / 1e6 >= 100
),

wallet_inflow AS (
    SELECT
        to_address AS wallet,
        COUNT(*) AS in_tx_count,
        SUM(amount_usd) AS total_inflow_usd
    FROM stablecoin_transfers
    GROUP BY 1
),

wallet_outflow AS (
    SELECT
        from_address AS wallet,
        COUNT(*) AS out_tx_count,
        COUNT(DISTINCT to_address) AS unique_recipients,
        SUM(amount_usd) AS total_outflow_usd,
        COUNT(CASE WHEN amount_usd >= 9000 AND amount_usd < 10000 THEN 1 END) AS structuring_band_txs
    FROM stablecoin_transfers
    GROUP BY 1
)

SELECT
    COALESCE(o.wallet, i.wallet) AS wallet,
    COALESCE(i.in_tx_count, 0) AS in_tx_count,
    COALESCE(o.out_tx_count, 0) AS out_tx_count,
    COALESCE(o.unique_recipients, 0) AS unique_recipients,
    ROUND(COALESCE(i.total_inflow_usd, 0), 2) AS total_inflow_usd,
    ROUND(COALESCE(o.total_outflow_usd, 0), 2) AS total_outflow_usd,
    ROUND(
        CASE
            WHEN COALESCE(i.total_inflow_usd, 0) > 0
            THEN COALESCE(o.total_outflow_usd, 0) / i.total_inflow_usd
            ELSE 0
        END,
        3
    ) AS passthrough_ratio,
    COALESCE(o.structuring_band_txs, 0) AS structuring_sub10k_txs
FROM wallet_outflow o
FULL OUTER JOIN wallet_inflow i ON o.wallet = i.wallet
WHERE COALESCE(o.structuring_band_txs, 0) >= 3
   OR (
       COALESCE(i.total_inflow_usd, 0) >= 50000
       AND COALESCE(o.total_outflow_usd, 0) / NULLIF(i.total_inflow_usd, 0) BETWEEN 0.85 AND 1.15
       AND COALESCE(o.out_tx_count, 0) >= 5
   )
ORDER BY structuring_sub10k_txs DESC, total_outflow_usd DESC
LIMIT 100;
