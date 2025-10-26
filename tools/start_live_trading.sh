#!/bin/bash
# -*- coding: utf-8 -*-
#
# MR BEN Live Trading Startup Script
# Launches FX+Gold and Crypto orchestrators with supervisor
#

set -e

WORKSPACE="/workspace"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")

echo "======================================================================" echo " MR BEN LIVE TRADING - STARTUP"
echo "======================================================================"
echo ""
echo "Timestamp: $TIMESTAMP"
echo "Workspace: $WORKSPACE"
echo ""

# Step 1: Run safety orchestrator
echo "Step 1: Running safety checks..."
python3 "$WORKSPACE/tools/go_live_orchestrator.py"

if [ $? -ne 0 ]; then
    echo "❌ Safety checks FAILED. Aborting."
    exit 1
fi

echo ""
echo "✅ Safety checks PASSED"
echo ""

# Step 2: Start FX+Gold orchestrator
echo "Step 2: Starting FX+Gold orchestrator..."
nohup python3 "$WORKSPACE/tools/live_multi_symbol_runner.py" \
    --config "$WORKSPACE/config.json" \
    --mode LIVE \
    --max-cycles 0 \
    > "$WORKSPACE/logs/live/fx_orchestrator_$TIMESTAMP.out" 2>&1 &

FX_PID=$!
echo "  ✓ FX+Gold orchestrator started (PID: $FX_PID)"
echo "$FX_PID" > "$WORKSPACE/logs/live/orchestrator_fx_$TIMESTAMP.pid"

# Step 3: Start Crypto orchestrator
echo "Step 3: Starting Crypto orchestrator..."
nohup python3 "$WORKSPACE/tools/live_multi_symbol_crypto.py" \
    --config "$WORKSPACE/config.json" \
    --mode LIVE \
    --max-cycles 0 \
    > "$WORKSPACE/logs/live/crypto_orchestrator_$TIMESTAMP.out" 2>&1 &

CRYPTO_PID=$!
echo "  ✓ Crypto orchestrator started (PID: $CRYPTO_PID)"
echo "$CRYPTO_PID" > "$WORKSPACE/logs/live/orchestrator_crypto_$TIMESTAMP.pid"

# Step 4: Start supervisor
echo "Step 4: Starting supervisor/heartbeat monitor..."
nohup python3 "$WORKSPACE/tools/ops/heartbeat_monitor.py" \
    --interval 60 \
    --auto-heal \
    > "$WORKSPACE/logs/ops/supervisor_$TIMESTAMP.out" 2>&1 &

SUPERVISOR_PID=$!
echo "  ✓ Supervisor started (PID: $SUPERVISOR_PID)"
echo "$SUPERVISOR_PID" > "$WORKSPACE/logs/ops/supervisor_$TIMESTAMP.pid"

# Give processes time to initialize
sleep 3

echo ""
echo "======================================================================"
echo "✅ LIVE MODE PERMANENT: RUNNING"
echo "======================================================================"
echo ""
echo "Active Processes:"
echo "  - FX+Gold Orchestrator: PID $FX_PID"
echo "    Symbols: EURUSD, XAUUSD (active) + GBPUSD, USDJPY, USDCAD (observe)"
echo "  - Crypto Orchestrator: PID $CRYPTO_PID"
echo "    Symbols: BTCUSD, ETHUSD (24/7)"
echo "  - Supervisor: PID $SUPERVISOR_PID"
echo ""
echo "Safety Controls:"
echo "  - Position caps: 2 per symbol, 4 total"
echo "  - Cooldown: 300s"
echo "  - Spread caps: FX ≤2 pips, XAU ≤60c, BTC ≤50pts, ETH ≤5pts"
echo "  - Dynamic SL/TP + trailing enabled"
echo "  - Anti-chop enabled"
echo ""
echo "Monitoring:"
echo "  - Heartbeat: /workspace/data/live/heartbeat.txt (updated every 60s)"
echo "  - Logs: /workspace/logs/live/*.log"
echo "  - Reports: /workspace/reports/live/"
echo "  - KPI snapshots: Every 5 minutes"
echo "  - Hourly reports: /workspace/reports/live/LIVE_HOURLY_*.md"
echo ""
echo "Emergency Stop:"
echo "  bash /workspace/tools/stop_live_trading.sh"
echo ""
echo "======================================================================"
echo ""

# Write startup report
REPORT_FILE="$WORKSPACE/reports/live/LIVE_START_$TIMESTAMP.md"
cat > "$REPORT_FILE" << EOF
# LIVE TRADING STARTUP REPORT

**Timestamp:** $TIMESTAMP

## Processes Started

### FX+Gold Orchestrator
- **PID:** $FX_PID
- **Config:** config.json
- **Mode:** LIVE
- **Symbols:** EURUSD, XAUUSD (active) + GBPUSD, USDJPY, USDCAD (observe)
- **Log:** logs/live/fx_orchestrator_$TIMESTAMP.out
- **PID File:** logs/live/orchestrator_fx_$TIMESTAMP.pid

### Crypto Orchestrator
- **PID:** $CRYPTO_PID
- **Config:** config.json
- **Mode:** LIVE
- **Symbols:** BTCUSD, ETHUSD
- **24/7 Trading:** YES
- **Log:** logs/live/crypto_orchestrator_$TIMESTAMP.out
- **PID File:** logs/live/orchestrator_crypto_$TIMESTAMP.pid

### Supervisor
- **PID:** $SUPERVISOR_PID
- **Interval:** 60s
- **Auto-heal:** YES
- **Log:** logs/ops/supervisor_$TIMESTAMP.out
- **PID File:** logs/ops/supervisor_$TIMESTAMP.pid

## Safety Controls

- **Position caps:** 2 per symbol, 4 total
- **Cooldown:** 300s
- **Thresholds:** BUY > 0.512, SELL < 0.488
- **Spread caps:**
  - EURUSD: 20 points (2 pips)
  - XAUUSD: 60 points (60 cents)
  - BTCUSD: 50 points
  - ETHUSD: 5 points
- **Dynamic SL/TP:** Enabled (ATR-based)
- **Trailing stops:** Enabled
- **Anti-chop:** Enabled

## Monitoring

- **Heartbeat file:** data/live/heartbeat.txt
- **Update frequency:** 60s
- **KPI snapshots:** Every 5 minutes
- **Hourly reports:** reports/live/LIVE_HOURLY_*.md
- **Trade ledger:** data/live/trades.csv

## Emergency Procedures

**Stop all trading:**
\`\`\`bash
bash /workspace/tools/stop_live_trading.sh
\`\`\`

**Check status:**
\`\`\`bash
ps aux | grep -E "(live_multi_symbol|heartbeat_monitor)"
tail -f /workspace/logs/live/*.log
\`\`\`

**Manual kill:**
\`\`\`bash
kill $FX_PID $CRYPTO_PID $SUPERVISOR_PID
\`\`\`

## Status

✅ LIVE TRADING ACTIVE

EOF

echo "Startup report written to: $REPORT_FILE"
echo ""
echo "🎯 Live trading is now running. Monitor logs for activity."
echo ""
