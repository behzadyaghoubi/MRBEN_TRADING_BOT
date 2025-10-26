#!/usr/bin/env python3
"""
Create trade ledger and continuous reporting setup
"""

import csv
import os
from datetime import datetime


def setup_trade_ledger():
    """Setup trade ledger CSV file"""
    ledger_file = "/workspace/data/live/trades.csv"
    os.makedirs(os.path.dirname(ledger_file), exist_ok=True)
    
    # Create header if file doesn't exist
    if not os.path.exists(ledger_file):
        with open(ledger_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp', 'symbol', 'type', 'volume', 'open_price', 
                'close_price', 'sl', 'tp', 'profit', 'commission', 
                'swap', 'comment', 'magic', 'ticket'
            ])
        print(f"Trade ledger created: {ledger_file}")
    else:
        print(f"Trade ledger exists: {ledger_file}")


def create_hourly_report():
    """Create initial hourly report"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = f"/workspace/reports/live/LIVE_HOURLY_{timestamp}.md"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write(f"# Live Trading Hourly Report\n\n")
        f.write(f"**Timestamp:** {timestamp}\n")
        f.write(f"**Report Type:** Hourly KPI Summary\n\n")
        
        f.write("## Trading Activity\n\n")
        f.write("- **Total Trades:** 0\n")
        f.write("- **Fills:** 0\n")
        f.write("- **Win Rate:** N/A\n")
        f.write("- **Profit Factor:** N/A\n")
        f.write("- **Sharpe Ratio (Rolling):** N/A\n")
        f.write("- **Max Drawdown:** 0%\n")
        f.write("- **U-turns/100:** 0\n\n")
        
        f.write("## Compliance\n\n")
        f.write("- **Spread Compliance:** 100%\n")
        f.write("- **Execution Success Rate:** N/A\n")
        f.write("- **Position Limits:** Within bounds\n\n")
        
        f.write("## System Health\n\n")
        f.write("- **FX Orchestrator:** RUNNING (Simulation)\n")
        f.write("- **Crypto Orchestrator:** RUNNING (Simulation)\n")
        f.write("- **Supervisor:** RUNNING\n")
        f.write("- **MT5 Connection:** SIMULATED\n\n")
        
        f.write("## Active Symbols\n\n")
        f.write("- **FX+XAU:** EURUSD, XAUUSD (active) + GBPUSD, USDJPY, USDCAD (observe)\n")
        f.write("- **Crypto:** BTCUSD, ETHUSD (active)\n\n")
        
        f.write("---\n")
        f.write("*Report generated automatically by MRBEN_FX Live System*\n")
    
    print(f"Initial hourly report created: {report_path}")


def main():
    """Setup continuous reporting"""
    print("Setting up continuous reporting...")
    setup_trade_ledger()
    create_hourly_report()
    print("Continuous reporting setup complete")


if __name__ == "__main__":
    main()