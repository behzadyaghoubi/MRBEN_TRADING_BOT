#!/usr/bin/env python3
"""
Heartbeat Monitor and Supervisor
Always-on monitoring with auto-heal capabilities
"""

import json
import logging
import os
import psutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path


class HeartbeatMonitor:
    """Heartbeat monitor and supervisor"""
    
    def __init__(self, interval: int = 60, auto_heal: bool = True, report_file: str = None):
        self.interval = interval
        self.auto_heal = auto_heal
        self.report_file = report_file or "/workspace/logs/ops/supervisor.log"
        self.setup_logging()
        self.running = False
        
        # Process tracking
        self.tracked_processes = {}
        self.restart_counts = {}
        self.max_restarts = 3
        
    def setup_logging(self):
        """Setup logging"""
        os.makedirs(os.path.dirname(self.report_file), exist_ok=True)
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.report_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def update_heartbeat(self):
        """Update main heartbeat file"""
        try:
            heartbeat_file = "/workspace/data/live/heartbeat.txt"
            os.makedirs(os.path.dirname(heartbeat_file), exist_ok=True)
            
            with open(heartbeat_file, 'w') as f:
                f.write(f"{datetime.now().isoformat()}\n")
                f.write(f"Supervisor PID: {os.getpid()}\n")
                f.write(f"Status: MONITORING\n")
                f.write(f"Tracked Processes: {len(self.tracked_processes)}\n")
                f.write(f"Auto-heal: {self.auto_heal}\n")
        except Exception as e:
            self.logger.error(f"Failed to update heartbeat: {e}")
    
    def check_process_health(self, pid: int) -> bool:
        """Check if process is healthy"""
        try:
            process = psutil.Process(pid)
            return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False
    
    def find_orchestrator_processes(self):
        """Find running orchestrator processes"""
        processes = []
        
        # Look for PID files
        pid_dir = "/workspace/logs/live"
        if os.path.exists(pid_dir):
            for pid_file in Path(pid_dir).glob("orchestrator_*.pid"):
                try:
                    with open(pid_file, 'r') as f:
                        pid = int(f.read().strip())
                    
                    if self.check_process_health(pid):
                        process_type = "fx" if "fx" in pid_file.name else "crypto"
                        processes.append({
                            "pid": pid,
                            "type": process_type,
                            "pid_file": str(pid_file)
                        })
                        self.logger.info(f"Found healthy {process_type} orchestrator: PID {pid}")
                    else:
                        self.logger.warning(f"Stale PID file: {pid_file}")
                        # Remove stale PID file
                        pid_file.unlink()
                        
                except (ValueError, FileNotFoundError) as e:
                    self.logger.error(f"Error reading PID file {pid_file}: {e}")
        
        return processes
    
    def restart_orchestrator(self, process_info: dict):
        """Restart a crashed orchestrator"""
        process_type = process_info["type"]
        
        # Check restart limit
        if process_info["pid"] in self.restart_counts:
            self.restart_counts[process_info["pid"]] += 1
        else:
            self.restart_counts[process_info["pid"]] = 1
        
        if self.restart_counts[process_info["pid"]] > self.max_restarts:
            self.logger.error(f"Max restart attempts reached for {process_type} orchestrator")
            return False
        
        self.logger.info(f"Restarting {process_type} orchestrator (attempt {self.restart_counts[process_info['pid']]})")
        
        try:
            # Determine restart command
            if process_type == "fx":
                cmd = [
                    "python3", "-m", "mrben_fx.cli", "live-multi-adaptive",
                    "--config", "/workspace/configs/live_multi.yaml",
                    "--mode", "live",
                    "--max-cycles", "0",
                    "--background"
                ]
            elif process_type == "crypto":
                cmd = [
                    "python3", "-m", "mrben_fx.cli", "live-multi-crypto",
                    "--config", "/workspace/configs/live_multi_crypto.yaml",
                    "--mode", "live",
                    "--max-cycles", "0",
                    "--background"
                ]
            else:
                self.logger.error(f"Unknown process type: {process_type}")
                return False
            
            # Start process
            env = os.environ.copy()
            env["PYTHONPATH"] = "/workspace/src:/workspace"
            
            process = subprocess.Popen(
                cmd,
                cwd="/workspace",
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE
            )
            
            self.logger.info(f"Restarted {process_type} orchestrator with PID {process.pid}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to restart {process_type} orchestrator: {e}")
            return False
    
    def check_mt5_connection(self):
        """Check MT5 connection and reconnect if needed"""
        try:
            import MetaTrader5 as mt5
            
            if not mt5.initialize():
                self.logger.warning("MT5 not initialized, attempting to initialize...")
                if mt5.initialize():
                    self.logger.info("MT5 reconnected successfully")
                else:
                    self.logger.error("Failed to reconnect MT5")
                    return False
            
            # Test connection with a simple operation
            account_info = mt5.account_info()
            if account_info is None:
                self.logger.warning("MT5 connection test failed")
                return False
            
            return True
            
        except Exception as e:
            self.logger.error(f"MT5 connection check failed: {e}")
            return False
    
    def generate_kpi_report(self):
        """Generate KPI snapshot report"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            report_path = f"/workspace/reports/live/LIVE_KPI_SNAPSHOT_{timestamp}.md"
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            
            # Collect system metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage('/workspace')
            
            with open(report_path, 'w') as f:
                f.write(f"# Live KPI Snapshot Report\n\n")
                f.write(f"**Timestamp:** {timestamp}\n")
                f.write(f"**Supervisor PID:** {os.getpid()}\n\n")
                
                f.write("## System Health\n\n")
                f.write(f"- **CPU Usage:** {cpu_percent:.1f}%\n")
                f.write(f"- **Memory Usage:** {memory.percent:.1f}% ({memory.used // (1024**3):.1f}GB / {memory.total // (1024**3):.1f}GB)\n")
                f.write(f"- **Disk Usage:** {disk.percent:.1f}% ({disk.used // (1024**3):.1f}GB / {disk.total // (1024**3):.1f}GB)\n\n")
                
                f.write("## Tracked Processes\n\n")
                for pid, info in self.tracked_processes.items():
                    status = "RUNNING" if self.check_process_health(pid) else "STOPPED"
                    f.write(f"- **PID {pid}** ({info.get('type', 'unknown')}): {status}\n")
                
                f.write(f"\n## Restart Counts\n\n")
                for pid, count in self.restart_counts.items():
                    f.write(f"- **PID {pid}**: {count} restarts\n")
            
            self.logger.info(f"KPI report generated: {report_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to generate KPI report: {e}")
    
    def monitor_cycle(self):
        """Run one monitoring cycle"""
        try:
            self.update_heartbeat()
            
            # Find and track orchestrator processes
            current_processes = self.find_orchestrator_processes()
            
            # Update tracked processes
            for process_info in current_processes:
                pid = process_info["pid"]
                if pid not in self.tracked_processes:
                    self.tracked_processes[pid] = process_info
                    self.logger.info(f"Now tracking {process_info['type']} orchestrator: PID {pid}")
            
            # Check health of tracked processes
            dead_processes = []
            for pid, process_info in self.tracked_processes.items():
                if not self.check_process_health(pid):
                    self.logger.warning(f"Process {pid} ({process_info.get('type', 'unknown')}) is not healthy")
                    dead_processes.append((pid, process_info))
            
            # Auto-heal if enabled
            if self.auto_heal:
                for pid, process_info in dead_processes:
                    if self.restart_orchestrator(process_info):
                        # Remove old PID from tracking
                        del self.tracked_processes[pid]
                
                # Check MT5 connection
                self.check_mt5_connection()
            
            # Generate periodic KPI report (every 10 cycles = ~10 minutes)
            if hasattr(self, 'cycle_count'):
                self.cycle_count += 1
            else:
                self.cycle_count = 1
            
            if self.cycle_count % 10 == 0:
                self.generate_kpi_report()
            
        except Exception as e:
            self.logger.error(f"Monitor cycle error: {e}")
    
    def run(self):
        """Main monitoring loop"""
        self.logger.info("Starting MRBEN_FX Heartbeat Monitor & Supervisor")
        self.logger.info(f"Interval: {self.interval}s, Auto-heal: {self.auto_heal}")
        
        self.running = True
        
        try:
            while self.running:
                self.monitor_cycle()
                time.sleep(self.interval)
                
        except KeyboardInterrupt:
            self.logger.info("Received interrupt signal")
        except Exception as e:
            self.logger.error(f"Monitor error: {e}")
        finally:
            self.running = False
            self.logger.info("Heartbeat monitor stopped")
    
    def stop(self):
        """Stop monitoring"""
        self.running = False


def signal_handler(signum, frame):
    """Handle shutdown signals"""
    print(f"\nReceived signal {signum}, shutting down...")
    global monitor
    if monitor:
        monitor.stop()


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MRBEN_FX Heartbeat Monitor')
    parser.add_argument('--interval', type=int, default=60, help='Monitoring interval in seconds')
    parser.add_argument('--auto-heal', action='store_true', default=True, help='Enable auto-healing')
    parser.add_argument('--report', help='Log file path')
    
    args = parser.parse_args()
    
    # Setup signal handlers
    global monitor
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    monitor = HeartbeatMonitor(
        interval=args.interval,
        auto_heal=args.auto_heal,
        report_file=args.report
    )
    
    monitor.run()


if __name__ == "__main__":
    main()