#!/bin/bash
# -*- coding: utf-8 -*-
#
# MR BEN Live Trading Emergency Stop Script
#

set -e

WORKSPACE="/workspace"

echo "======================================================================" echo " EMERGENCY STOP - LIVE TRADING"
echo "======================================================================"
echo ""

# Find and kill all live trading processes
echo "Stopping all live trading processes..."

# Kill orchestrators
for pid_file in "$WORKSPACE"/logs/live/orchestrator_*.pid; do
    if [ -f "$pid_file" ]; then
        PID=$(cat "$pid_file")
        if kill -0 "$PID" 2>/dev/null; then
            echo "  Stopping process PID $PID ($(basename $pid_file))..."
            kill -TERM "$PID" || true
            sleep 2
            # Force kill if still running
            if kill -0 "$PID" 2>/dev/null; then
                echo "  Force killing PID $PID..."
                kill -KILL "$PID" || true
            fi
        fi
        rm -f "$pid_file"
    fi
done

# Kill supervisor
for pid_file in "$WORKSPACE"/logs/ops/supervisor_*.pid; do
    if [ -f "$pid_file" ]; then
        PID=$(cat "$pid_file")
        if kill -0 "$PID" 2>/dev/null; then
            echo "  Stopping supervisor PID $PID..."
            kill -TERM "$PID" || true
            sleep 1
        fi
        rm -f "$pid_file"
    fi
done

# Cleanup any remaining processes by name
pkill -f "live_multi_symbol" || true
pkill -f "heartbeat_monitor" || true

echo ""
echo "✅ All live trading processes stopped"
echo ""

# Write stop report
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
REPORT_FILE="$WORKSPACE/reports/live/LIVE_STOP_$TIMESTAMP.md"

cat > "$REPORT_FILE" << EOF
# LIVE TRADING STOP REPORT

**Timestamp:** $TIMESTAMP

## Action

Emergency stop executed. All live trading processes terminated.

## Next Steps

1. Review logs in \`logs/live/\` and \`logs/ops/\`
2. Check for any open positions on broker
3. Review latest KPI reports in \`reports/live/\`
4. Investigate reason for stop

## Restart

To restart live trading:
\`\`\`bash
bash /workspace/tools/start_live_trading.sh
\`\`\`

EOF

echo "Stop report written to: $REPORT_FILE"
echo ""
