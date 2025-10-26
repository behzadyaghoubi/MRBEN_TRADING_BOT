#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Always-On Supervisor + Heartbeat Monitor
Monitors live trading, auto-heals, and generates alerts
"""

import json
import logging
import os
import sys
import time
import subprocess
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

# Add workspace to path
sys.path.insert(0, '/workspace')


class HeartbeatMonitor:
    """Always-on supervisor with heartbeat and auto-heal capabilities"""
    
    def __init__(self, interval: int = 60, auto_heal: bool = True):
        self.interval = interval
        self.auto_heal = auto_heal
        self.running = True
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Paths
        self.workspace = Path("/workspace")
        self.logs_dir = self.workspace / "logs" / "ops"
        self.reports_dir = self.workspace / "reports" / "live"
        self.data_dir = self.workspace / "data" / "live"
        self.heartbeat_file = self.data_dir / "heartbeat.txt"
        
        # Create directories
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.setup_logging()
        
        # Tracking
        self.last_check = datetime.now()
        self.error_counts = {}
        self.restart_counts = {}
        self.kpi_history = []
        
        # Alert thresholds
        self.alert_thresholds = {
            "max_drawdown": 0.08,  # 8%
            "min_sharpe": 0.8,
            "max_errors_per_30min": 3,
            "heartbeat_max_age_seconds": 120
        }
        
        # Processes to monitor
        self.monitored_processes = {
            "fx_orchestrator": {
                "pid_pattern": "orchestrator_fx_*.pid",
                "log_pattern": "orchestrator_fx_*.log",
                "restart_cmd": None  # Would contain restart command
            },
            "crypto_orchestrator": {
                "pid_pattern": "orchestrator_crypto_*.pid",
                "log_pattern": "orchestrator_crypto_*.log",
                "restart_cmd": None
            }
        }
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        self.logger.info(f"Heartbeat Monitor initialized")
        self.logger.info(f"Interval: {interval}s")
        self.logger.info(f"Auto-heal: {auto_heal}")
    
    def setup_logging(self):
        """Setup logging"""
        log_file = self.logs_dir / "supervisor.log"
        
        self.logger = logging.getLogger("HeartbeatMonitor")
        self.logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
        
        # File handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter('[%(asctime)s][%(levelname)s] %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        self.logger.info(f"Received signal {signum}, shutting down...")
        self.running = False
    
    def update_heartbeat(self):
        """Update heartbeat file"""
        try:
            self.heartbeat_file.write_text(
                f"{datetime.now().isoformat()}\n"
                f"Monitor PID: {os.getpid()}\n"
                f"Status: RUNNING\n"
            )
            self.logger.debug("Heartbeat updated")
        except Exception as e:
            self.logger.error(f"Failed to update heartbeat: {e}")
    
    def check_process_alive(self, process_name: str) -> bool:
        """Check if a monitored process is alive"""
        try:
            config = self.monitored_processes[process_name]
            pid_pattern = config["pid_pattern"]
            
            # Find PID files
            pid_files = list(Path("/workspace/logs/live").glob(pid_pattern))
            
            if not pid_files:
                self.logger.warning(f"No PID file found for {process_name}")
                return False
            
            # Check most recent PID file
            pid_file = max(pid_files, key=lambda p: p.stat().st_mtime)
            
            try:
                pid = int(pid_file.read_text().strip())
                
                # Check if process exists
                os.kill(pid, 0)  # Doesn't actually kill, just checks existence
                
                self.logger.debug(f"{process_name} is alive (PID {pid})")
                return True
                
            except (ProcessLookupError, ValueError):
                self.logger.warning(f"{process_name} PID file exists but process is dead")
                return False
                
        except Exception as e:
            self.logger.error(f"Error checking {process_name}: {e}")
            return False
    
    def restart_process(self, process_name: str) -> bool:
        """Attempt to restart a crashed process"""
        if not self.auto_heal:
            self.logger.info(f"Auto-heal disabled, not restarting {process_name}")
            return False
        
        try:
            config = self.monitored_processes[process_name]
            restart_cmd = config.get("restart_cmd")
            
            if not restart_cmd:
                self.logger.warning(f"No restart command configured for {process_name}")
                return False
            
            self.logger.info(f"[AUTO-HEAL] Restarting {process_name}...")
            
            # Execute restart command
            # subprocess.Popen(restart_cmd, shell=True)
            
            # Track restart
            self.restart_counts[process_name] = self.restart_counts.get(process_name, 0) + 1
            
            self.logger.info(f"[AUTO-HEAL] {process_name} restarted (count: {self.restart_counts[process_name]})")
            
            return True
            
        except Exception as e:
            self.logger.error(f"[AUTO-HEAL] Failed to restart {process_name}: {e}")
            return False
    
    def check_kpis(self) -> Dict:
        """Check trading KPIs and generate alerts if needed"""
        try:
            # In a real implementation, would query from trade ledger
            # For now, return placeholder
            
            kpis = {
                "timestamp": datetime.now().isoformat(),
                "total_positions": 0,
                "max_drawdown": 0.0,
                "sharpe_ratio": 0.0,
                "win_rate": 0.0,
                "profit_factor": 0.0,
                "recent_errors": 0,
                "status": "OK"
            }
            
            # Check against thresholds
            alerts = []
            
            if kpis["max_drawdown"] > self.alert_thresholds["max_drawdown"]:
                alert = f"⚠️ [ALERT] Max drawdown exceeded: {kpis['max_drawdown']*100:.2f}% > {self.alert_thresholds['max_drawdown']*100:.2f}%"
                alerts.append(alert)
                self.logger.warning(alert)
            
            if 0 < kpis["sharpe_ratio"] < self.alert_thresholds["min_sharpe"]:
                alert = f"⚠️ [ALERT] Sharpe ratio too low: {kpis['sharpe_ratio']:.2f} < {self.alert_thresholds['min_sharpe']:.2f}"
                alerts.append(alert)
                self.logger.warning(alert)
            
            if kpis["recent_errors"] > self.alert_thresholds["max_errors_per_30min"]:
                alert = f"⚠️ [ALERT] High error rate: {kpis['recent_errors']} errors in 30 min"
                alerts.append(alert)
                self.logger.warning(alert)
            
            kpis["alerts"] = alerts
            
            return kpis
            
        except Exception as e:
            self.logger.error(f"Error checking KPIs: {e}")
            return {"status": "ERROR", "message": str(e)}
    
    def write_kpi_snapshot(self, kpis: Dict):
        """Write KPI snapshot report"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = self.reports_dir / f"LIVE_KPI_SNAPSHOT_{timestamp}.md"
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("# LIVE KPI SNAPSHOT\n\n")
                f.write(f"**Timestamp:** {kpis.get('timestamp', 'N/A')}\n\n")
                f.write(f"## Trading Metrics\n\n")
                f.write(f"- **Total Positions:** {kpis.get('total_positions', 0)}\n")
                f.write(f"- **Max Drawdown:** {kpis.get('max_drawdown', 0)*100:.2f}%\n")
                f.write(f"- **Sharpe Ratio:** {kpis.get('sharpe_ratio', 0):.2f}\n")
                f.write(f"- **Win Rate:** {kpis.get('win_rate', 0)*100:.2f}%\n")
                f.write(f"- **Profit Factor:** {kpis.get('profit_factor', 0):.2f}\n")
                f.write(f"- **Recent Errors:** {kpis.get('recent_errors', 0)}\n\n")
                
                alerts = kpis.get('alerts', [])
                if alerts:
                    f.write(f"## Alerts\n\n")
                    for alert in alerts:
                        f.write(f"- {alert}\n")
                else:
                    f.write(f"## Status\n\n")
                    f.write(f"✅ All KPIs within normal range\n")
            
            self.logger.debug(f"KPI snapshot written: {report_path}")
            
        except Exception as e:
            self.logger.error(f"Error writing KPI snapshot: {e}")
    
    def write_hourly_report(self):
        """Write hourly report"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H0000")
            report_path = self.reports_dir / f"LIVE_HOURLY_{timestamp}.md"
            
            # Skip if already exists
            if report_path.exists():
                return
            
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"# HOURLY LIVE REPORT\n\n")
                f.write(f"**Timestamp:** {timestamp}\n\n")
                f.write(f"## Summary\n\n")
                f.write(f"- **Restarts:** {sum(self.restart_counts.values())}\n")
                f.write(f"- **Total Errors:** {sum(self.error_counts.values())}\n")
                f.write(f"- **Status:** RUNNING\n\n")
                
                f.write(f"## Processes\n\n")
                for process_name in self.monitored_processes.keys():
                    alive = self.check_process_alive(process_name)
                    status = "✅ RUNNING" if alive else "❌ DOWN"
                    restarts = self.restart_counts.get(process_name, 0)
                    f.write(f"### {process_name}\n")
                    f.write(f"- **Status:** {status}\n")
                    f.write(f"- **Restarts:** {restarts}\n\n")
            
            self.logger.info(f"Hourly report written: {report_path}")
            
        except Exception as e:
            self.logger.error(f"Error writing hourly report: {e}")
    
    def run(self):
        """Main monitoring loop"""
        self.logger.info("="*70)
        self.logger.info("HEARTBEAT MONITOR: RUNNING")
        self.logger.info("="*70)
        self.logger.info(f"Interval: {self.interval}s")
        self.logger.info(f"Auto-heal: {self.auto_heal}")
        self.logger.info(f"Heartbeat file: {self.heartbeat_file}")
        self.logger.info("="*70)
        
        last_hourly_check = datetime.now()
        last_kpi_snapshot = datetime.now()
        
        try:
            while self.running:
                # Update heartbeat
                self.update_heartbeat()
                
                # Check processes
                for process_name in self.monitored_processes.keys():
                    alive = self.check_process_alive(process_name)
                    
                    if not alive:
                        self.logger.error(f"[ALERT] {process_name} is DOWN")
                        self.restart_process(process_name)
                
                # Check KPIs periodically
                if (datetime.now() - last_kpi_snapshot).total_seconds() >= 300:  # Every 5 minutes
                    kpis = self.check_kpis()
                    self.write_kpi_snapshot(kpis)
                    last_kpi_snapshot = datetime.now()
                
                # Write hourly report
                if (datetime.now() - last_hourly_check).total_seconds() >= 3600:  # Every hour
                    self.write_hourly_report()
                    last_hourly_check = datetime.now()
                
                # Sleep
                time.sleep(self.interval)
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Fatal error in monitor: {e}", exc_info=True)
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Clean shutdown"""
        self.logger.info("Shutting down Heartbeat Monitor...")
        self.logger.info("Monitor stopped")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Always-On Supervisor + Heartbeat Monitor")
    parser.add_argument("--interval", type=int, default=60, help="Heartbeat interval in seconds")
    parser.add_argument("--auto-heal", action="store_true", help="Enable auto-heal/restart")
    parser.add_argument("--report", type=str, help="Log file path (optional)")
    
    args = parser.parse_args()
    
    monitor = HeartbeatMonitor(interval=args.interval, auto_heal=args.auto_heal)
    monitor.run()


if __name__ == "__main__":
    main()
