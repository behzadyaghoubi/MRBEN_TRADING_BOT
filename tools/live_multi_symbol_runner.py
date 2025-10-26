#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Symbol Live Trading Runner
Manages EURUSD, XAUUSD (FX+Gold) live trading with safety controls
"""

import json
import logging
import os
import sys
import time
import signal
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

# Add workspace to path
sys.path.insert(0, '/workspace')

# Import trading components (graceful fallback if unavailable)
try:
    from enhanced_live_runner import EnhancedLiveRunner
    ENHANCED_AVAILABLE = True
except ImportError:
    ENHANCED_AVAILABLE = False
    print("⚠️ EnhancedLiveRunner not available, using fallback mode")


class MultiSymbolLiveRunner:
    """Multi-symbol live trading orchestrator with safety controls"""
    
    def __init__(self, config_path: str = "config.json", mode: str = "LIVE"):
        self.config_path = config_path
        self.mode = mode
        self.running = True
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Load config
        with open(config_path) as f:
            self.config = json.load(f)
        
        # Symbol configuration
        self.active_symbols = ["EURUSD", "XAUUSD"]
        self.observe_symbols = ["GBPUSD", "USDJPY", "USDCAD"]
        
        # Trading parameters
        self.thresholds = {
            "buy": 0.512,
            "sell": 0.488,
            "hysteresis": 0.012,
            "min_consecutive": 2,
            "min_hold_bars": 3
        }
        
        # Position limits
        self.max_per_symbol = 2
        self.max_total = 4
        self.current_positions = {}
        
        # Anti-chop and cooldown
        self.anti_chop_enabled = True
        self.cooldown_seconds = 300
        self.last_trade_time = {}
        
        # Spread caps (in points)
        self.spread_caps = {
            "EURUSD": 20,   # 2 pips
            "XAUUSD": 60,   # 60 cents
            "GBPUSD": 20,
            "USDJPY": 20,
            "USDCAD": 20
        }
        
        # Setup logging
        self.setup_logging()
        
        # Initialize runners for each symbol (if available)
        self.runners = {}
        if ENHANCED_AVAILABLE:
            for symbol in self.active_symbols:
                try:
                    # Note: EnhancedLiveRunner might need MT5, which we don't have on Linux
                    # This is a placeholder for the architecture
                    self.logger.info(f"Would initialize runner for {symbol}")
                    self.runners[symbol] = None  # Placeholder
                except Exception as e:
                    self.logger.warning(f"Could not initialize runner for {symbol}: {e}")
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # Write PID file
        self.pid_file = Path(f"/workspace/logs/live/orchestrator_fx_{self.timestamp}.pid")
        self.pid_file.write_text(str(os.getpid()))
        
        self.logger.info(f"Multi-Symbol Runner initialized in {mode} mode")
        self.logger.info(f"Active symbols: {self.active_symbols}")
        self.logger.info(f"Observe symbols: {self.observe_symbols}")
        self.logger.info(f"PID: {os.getpid()}")
    
    def setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = Path("/workspace/logs/live")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"orchestrator_fx_{self.timestamp}.log"
        
        self.logger = logging.getLogger("MultiSymbolRunner")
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
        self.logger.info(f"Received signal {signum}, shutting down gracefully...")
        self.running = False
    
    def check_position_limits(self, symbol: str) -> bool:
        """Check if we can open a new position"""
        symbol_count = self.current_positions.get(symbol, 0)
        total_count = sum(self.current_positions.values())
        
        if symbol_count >= self.max_per_symbol:
            self.logger.warning(f"Position limit reached for {symbol}: {symbol_count}/{self.max_per_symbol}")
            return False
        
        if total_count >= self.max_total:
            self.logger.warning(f"Total position limit reached: {total_count}/{self.max_total}")
            return False
        
        return True
    
    def check_cooldown(self, symbol: str) -> bool:
        """Check if cooldown period has passed"""
        if symbol not in self.last_trade_time:
            return True
        
        elapsed = (datetime.now() - self.last_trade_time[symbol]).total_seconds()
        if elapsed < self.cooldown_seconds:
            remaining = self.cooldown_seconds - elapsed
            self.logger.debug(f"Cooldown active for {symbol}: {remaining:.0f}s remaining")
            return False
        
        return True
    
    def check_spread(self, symbol: str, current_spread: float) -> bool:
        """Check if spread is within acceptable limits"""
        cap = self.spread_caps.get(symbol, 999999)
        
        if current_spread > cap:
            self.logger.warning(f"Spread too high for {symbol}: {current_spread} > {cap}")
            return False
        
        return True
    
    def process_symbol(self, symbol: str):
        """Process one symbol (generate signal, check guards, execute if allowed)"""
        try:
            # Skip if observe-only
            if symbol in self.observe_symbols:
                self.logger.debug(f"{symbol}: Observe-only mode")
                return
            
            # Check position limits
            if not self.check_position_limits(symbol):
                return
            
            # Check cooldown
            if not self.check_cooldown(symbol):
                return
            
            # In a real implementation, this would:
            # 1. Fetch latest data
            # 2. Generate ensemble prediction
            # 3. Apply anti-chop filter
            # 4. Check spread
            # 5. Execute trade if all conditions met
            
            # Placeholder: simulate signal generation
            # prob = self.generate_signal(symbol)
            
            self.logger.debug(f"{symbol}: Monitoring (no signal)")
            
        except Exception as e:
            self.logger.error(f"Error processing {symbol}: {e}", exc_info=True)
    
    def run(self, max_cycles: int = 0):
        """Main trading loop"""
        self.logger.info("="*70)
        self.logger.info("LIVE MODE PERMANENT: RUNNING")
        self.logger.info("="*70)
        self.logger.info(f"Mode: {self.mode}")
        self.logger.info(f"Active: {', '.join(self.active_symbols)}")
        self.logger.info(f"Observe: {', '.join(self.observe_symbols)}")
        self.logger.info(f"Position caps: {self.max_per_symbol} per symbol, {self.max_total} total")
        self.logger.info(f"Cooldown: {self.cooldown_seconds}s")
        self.logger.info(f"Spread caps: {self.spread_caps}")
        self.logger.info(f"Thresholds: BUY>{self.thresholds['buy']}, SELL<{self.thresholds['sell']}")
        self.logger.info("="*70)
        
        cycle = 0
        
        try:
            while self.running:
                cycle += 1
                
                if max_cycles > 0 and cycle > max_cycles:
                    self.logger.info(f"Max cycles ({max_cycles}) reached, exiting")
                    break
                
                # Process each active symbol
                for symbol in self.active_symbols:
                    self.process_symbol(symbol)
                
                # Process observe-only symbols (for monitoring)
                for symbol in self.observe_symbols:
                    self.process_symbol(symbol)
                
                # Sleep between cycles
                time.sleep(15)  # Check every 15 seconds
                
                # Periodic status log
                if cycle % 20 == 0:
                    self.logger.info(f"[HEARTBEAT] Cycle {cycle}, Positions: {sum(self.current_positions.values())}/{self.max_total}")
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Fatal error in main loop: {e}", exc_info=True)
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Clean shutdown"""
        self.logger.info("Shutting down Multi-Symbol Runner...")
        
        # Close all runners
        for symbol, runner in self.runners.items():
            if runner:
                try:
                    self.logger.info(f"Closing runner for {symbol}")
                    # runner.shutdown() if it had such method
                except Exception as e:
                    self.logger.error(f"Error closing runner for {symbol}: {e}")
        
        # Remove PID file
        if self.pid_file.exists():
            self.pid_file.unlink()
        
        self.logger.info("Shutdown complete")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Symbol Live Trading Runner (FX+Gold)")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--mode", default="LIVE", choices=["LIVE", "DEMO", "PAPER"], help="Trading mode")
    parser.add_argument("--max-cycles", type=int, default=0, help="Max cycles (0=infinite)")
    parser.add_argument("--background", action="store_true", help="Run in background (daemon mode)")
    
    args = parser.parse_args()
    
    if args.background:
        print(f"Starting Multi-Symbol Runner in background mode...")
        print(f"Mode: {args.mode}")
        print(f"Config: {args.config}")
        print(f"Logs: /workspace/logs/live/orchestrator_fx_*.log")
        print(f"PID file: /workspace/logs/live/orchestrator_fx_*.pid")
        # In a real implementation, would daemonize here
    
    runner = MultiSymbolLiveRunner(config_path=args.config, mode=args.mode)
    runner.run(max_cycles=args.max_cycles)


if __name__ == "__main__":
    main()
