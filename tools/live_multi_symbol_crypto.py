#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multi-Symbol Crypto Live Trading Runner
Manages BTCUSD, ETHUSD live trading with safety controls
"""

import json
import logging
import os
import sys
import time
import signal
from datetime import datetime
from pathlib import Path
from typing import Dict

# Add workspace to path
sys.path.insert(0, '/workspace')


class MultiSymbolCryptoRunner:
    """Multi-symbol crypto live trading orchestrator"""
    
    def __init__(self, config_path: str = "config.json", mode: str = "LIVE"):
        self.config_path = config_path
        self.mode = mode
        self.running = True
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Load config
        with open(config_path) as f:
            self.config = json.load(f)
        
        # Crypto symbols (24/7 trading)
        self.active_symbols = ["BTCUSD", "ETHUSD"]
        
        # Trading parameters
        self.thresholds = {
            "buy": 0.512,
            "sell": 0.488,
            "hysteresis": 0.012
        }
        
        # Position limits
        self.max_per_symbol = 2
        self.max_total = 4
        self.current_positions = {}
        
        # Cooldown
        self.cooldown_seconds = 300
        self.last_trade_time = {}
        
        # Spread caps (in points)
        self.spread_caps = {
            "BTCUSD": 50,  # 50 points
            "ETHUSD": 5    # 5 points
        }
        
        # Setup logging
        self.setup_logging()
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
        # Write PID file
        self.pid_file = Path(f"/workspace/logs/live/orchestrator_crypto_{self.timestamp}.pid")
        self.pid_file.write_text(str(os.getpid()))
        
        self.logger.info(f"Crypto Runner initialized in {mode} mode")
        self.logger.info(f"Active symbols: {self.active_symbols}")
        self.logger.info(f"24/7 Trading: enabled")
        self.logger.info(f"PID: {os.getpid()}")
    
    def setup_logging(self):
        """Setup comprehensive logging"""
        log_dir = Path("/workspace/logs/live")
        log_dir.mkdir(parents=True, exist_ok=True)
        
        log_file = log_dir / f"orchestrator_crypto_{self.timestamp}.log"
        
        self.logger = logging.getLogger("CryptoRunner")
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
            return False
        
        return True
    
    def process_symbol(self, symbol: str):
        """Process one crypto symbol"""
        try:
            # Check position limits
            if not self.check_position_limits(symbol):
                return
            
            # Check cooldown
            if not self.check_cooldown(symbol):
                return
            
            # Placeholder: would generate signals and execute trades
            self.logger.debug(f"{symbol}: Monitoring")
            
        except Exception as e:
            self.logger.error(f"Error processing {symbol}: {e}", exc_info=True)
    
    def run(self, max_cycles: int = 0):
        """Main trading loop"""
        self.logger.info("="*70)
        self.logger.info("CRYPTO LIVE MODE: RUNNING")
        self.logger.info("="*70)
        self.logger.info(f"Symbols: {', '.join(self.active_symbols)}")
        self.logger.info(f"Position caps: {self.max_per_symbol} per symbol, {self.max_total} total")
        self.logger.info(f"Cooldown: {self.cooldown_seconds}s")
        self.logger.info(f"24/7 Trading: YES")
        self.logger.info("="*70)
        
        cycle = 0
        
        try:
            while self.running:
                cycle += 1
                
                if max_cycles > 0 and cycle > max_cycles:
                    self.logger.info(f"Max cycles ({max_cycles}) reached")
                    break
                
                for symbol in self.active_symbols:
                    self.process_symbol(symbol)
                
                time.sleep(15)
                
                if cycle % 20 == 0:
                    self.logger.info(f"[HEARTBEAT] Cycle {cycle}, Positions: {sum(self.current_positions.values())}/{self.max_total}")
        
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user")
        except Exception as e:
            self.logger.error(f"Fatal error: {e}", exc_info=True)
        finally:
            self.shutdown()
    
    def shutdown(self):
        """Clean shutdown"""
        self.logger.info("Shutting down Crypto Runner...")
        
        if self.pid_file.exists():
            self.pid_file.unlink()
        
        self.logger.info("Shutdown complete")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Multi-Symbol Crypto Live Trading Runner")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--mode", default="LIVE", choices=["LIVE", "DEMO", "PAPER"], help="Trading mode")
    parser.add_argument("--max-cycles", type=int, default=0, help="Max cycles (0=infinite)")
    parser.add_argument("--background", action="store_true", help="Run in background")
    
    args = parser.parse_args()
    
    if args.background:
        print(f"Starting Crypto Runner in background mode...")
        print(f"Logs: /workspace/logs/live/orchestrator_crypto_*.log")
    
    runner = MultiSymbolCryptoRunner(config_path=args.config, mode=args.mode)
    runner.run(max_cycles=args.max_cycles)


if __name__ == "__main__":
    main()
