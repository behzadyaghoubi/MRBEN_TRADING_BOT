#!/usr/bin/env python3
"""
MRBEN_FX Live Multi-Symbol Orchestrator (FX + XAU)
Handles EURUSD, XAUUSD (active) + GBPUSD, USDJPY, USDCAD (observe-only)
"""

import asyncio
import json
import logging
import os
import sys
import time
from datetime import datetime
from typing import Dict, List, Optional

import yaml

# Add workspace to path for imports
sys.path.append('/workspace')

try:
    import numpy as np
    import pandas as pd
    MT5_AVAILABLE = True
    try:
        import MetaTrader5 as mt5
    except ImportError:
        MT5_AVAILABLE = False
        print("⚠️ MetaTrader5 not available - running in simulation mode")
        # Create mock MT5 module for simulation
        class MockMT5:
            TIMEFRAME_H1 = 16385
            ORDER_TYPE_BUY = 0
            ORDER_TYPE_SELL = 1
            TRADE_ACTION_DEAL = 1
            ORDER_TIME_GTC = 0
            ORDER_FILLING_IOC = 1
            TRADE_RETCODE_DONE = 10009
            
            @staticmethod
            def initialize(): return False
            @staticmethod
            def login(*args, **kwargs): return False
            @staticmethod
            def shutdown(): pass
            @staticmethod
            def symbol_info(symbol): return None
            @staticmethod
            def symbol_info_tick(symbol): return None
            @staticmethod
            def copy_rates_from_pos(*args): return None
            @staticmethod
            def positions_get(*args, **kwargs): return None
            @staticmethod
            def order_send(*args): 
                class MockResult:
                    retcode = 10001
                    comment = "Simulation mode"
                return MockResult()
            @staticmethod
            def account_info(): return None
        
        mt5 = MockMT5()
except ImportError as e:
    print(f"Required dependencies not available: {e}")
    sys.exit(1)

class LiveMultiSymbolOrchestrator:
    """Live orchestrator for FX and Gold symbols"""
    
    def __init__(self, config_path: str):
        self.config_path = config_path
        self.config = self._load_config()
        self.setup_logging()
        self.active_symbols = self.config['trading']['symbols']['active']
        self.observe_symbols = self.config['trading']['symbols']['observe_only']
        self.all_symbols = self.active_symbols + self.observe_symbols
        self.positions = {}
        self.last_signals = {}
        self.cooldown_until = {}
        self.running = False
        
    def _load_config(self) -> Dict:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            
            # Expand environment variables
            for key, value in os.environ.items():
                if isinstance(config.get('mt5', {}), dict):
                    for mt5_key in config['mt5']:
                        if isinstance(config['mt5'][mt5_key], str):
                            config['mt5'][mt5_key] = config['mt5'][mt5_key].replace(f'${{{key}}}', value)
            
            return config
        except Exception as e:
            logging.error(f"Failed to load config: {e}")
            raise
    
    def setup_logging(self):
        """Setup logging configuration"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = self.config['logging']['file'].format(timestamp=timestamp)
        
        # Ensure log directory exists
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logging.basicConfig(
            level=getattr(logging, self.config['logging']['level']),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def connect_mt5(self) -> bool:
        """Connect to MetaTrader 5"""
        try:
            if not mt5.initialize():
                self.logger.error("MT5 initialization failed")
                return False
            
            # Login if credentials provided
            mt5_config = self.config.get('mt5', {})
            if mt5_config.get('login'):
                login_result = mt5.login(
                    login=int(mt5_config['login']),
                    password=mt5_config['password'],
                    server=mt5_config['server']
                )
                if not login_result:
                    self.logger.error("MT5 login failed")
                    return False
            
            self.logger.info("MT5 connected successfully")
            return True
        except Exception as e:
            self.logger.error(f"MT5 connection error: {e}")
            return False
    
    def check_symbol_info(self, symbol: str) -> Dict:
        """Check symbol information and trading permissions"""
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return {"status": "ERROR", "message": f"Symbol {symbol} not found"}
            
            if not symbol_info.trade_allowed:
                return {"status": "WARNING", "message": f"Trading not allowed for {symbol}"}
            
            return {
                "status": "OK",
                "symbol": symbol,
                "digits": symbol_info.digits,
                "point": symbol_info.point,
                "stops_level": symbol_info.stops_level,
                "spread": symbol_info.spread
            }
        except Exception as e:
            return {"status": "ERROR", "message": f"Error checking {symbol}: {e}"}
    
    def get_market_data(self, symbol: str, timeframe=mt5.TIMEFRAME_H1, count: int = 500) -> Optional[pd.DataFrame]:
        """Get market data for symbol"""
        try:
            rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, count)
            if rates is None or len(rates) == 0:
                self.logger.warning(f"No data received for {symbol}")
                return None
            
            df = pd.DataFrame(rates)
            df['time'] = pd.to_datetime(df['time'], unit='s')
            return df
        except Exception as e:
            self.logger.error(f"Error getting data for {symbol}: {e}")
            return None
    
    def generate_signal(self, symbol: str, data: pd.DataFrame) -> Dict:
        """Generate trading signal for symbol"""
        try:
            if data is None or len(data) < 50:
                return {"signal": "HOLD", "confidence": 0.0, "reason": "Insufficient data"}
            
            # Simple signal generation (placeholder for actual ML model)
            # This should be replaced with actual ensemble model inference
            close_prices = data['close'].values
            
            # Simple moving averages
            sma_20 = np.mean(close_prices[-20:])
            sma_50 = np.mean(close_prices[-50:])
            current_price = close_prices[-1]
            
            # Basic signal logic
            if current_price > sma_20 > sma_50:
                signal = "BUY"
                confidence = 0.6  # Placeholder
            elif current_price < sma_20 < sma_50:
                signal = "SELL"
                confidence = 0.6  # Placeholder
            else:
                signal = "HOLD"
                confidence = 0.3
            
            return {
                "signal": signal,
                "confidence": confidence,
                "current_price": current_price,
                "sma_20": sma_20,
                "sma_50": sma_50,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            self.logger.error(f"Signal generation error for {symbol}: {e}")
            return {"signal": "HOLD", "confidence": 0.0, "reason": f"Error: {e}"}
    
    def check_position_limits(self, symbol: str) -> bool:
        """Check if position limits allow new trades"""
        # Count current positions
        positions = mt5.positions_get(symbol=symbol)
        symbol_positions = len(positions) if positions else 0
        
        total_positions = len(mt5.positions_get()) if mt5.positions_get() else 0
        
        max_per_symbol = self.config['trading']['position_limits']['max_per_symbol']
        max_total = self.config['trading']['position_limits']['max_total']
        
        if symbol_positions >= max_per_symbol:
            self.logger.warning(f"Symbol position limit reached for {symbol}: {symbol_positions}/{max_per_symbol}")
            return False
        
        if total_positions >= max_total:
            self.logger.warning(f"Total position limit reached: {total_positions}/{max_total}")
            return False
        
        return True
    
    def check_spread_cap(self, symbol: str) -> bool:
        """Check if current spread is within acceptable limits"""
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return False
            
            current_spread = symbol_info.spread * symbol_info.point
            spread_caps = self.config['trading']['spread_caps']
            
            if symbol in spread_caps:
                max_spread = spread_caps[symbol]
                if current_spread > max_spread:
                    self.logger.warning(f"Spread too wide for {symbol}: {current_spread} > {max_spread}")
                    return False
            
            return True
        except Exception as e:
            self.logger.error(f"Spread check error for {symbol}: {e}")
            return False
    
    def check_cooldown(self, symbol: str) -> bool:
        """Check if symbol is in cooldown period"""
        if symbol in self.cooldown_until:
            if time.time() < self.cooldown_until[symbol]:
                return False
        return True
    
    def execute_trade(self, symbol: str, signal: Dict) -> bool:
        """Execute trade based on signal"""
        try:
            if symbol not in self.active_symbols:
                self.logger.info(f"Symbol {symbol} is observe-only, skipping trade")
                return False
            
            if not self.check_position_limits(symbol):
                return False
            
            if not self.check_spread_cap(symbol):
                return False
            
            if not self.check_cooldown(symbol):
                return False
            
            # Get symbol info
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return False
            
            # Determine trade parameters
            lot_size = 0.01  # Fixed for now, should be dynamic based on risk management
            
            if signal['signal'] == 'BUY':
                order_type = mt5.ORDER_TYPE_BUY
                price = mt5.symbol_info_tick(symbol).ask
            elif signal['signal'] == 'SELL':
                order_type = mt5.ORDER_TYPE_SELL
                price = mt5.symbol_info_tick(symbol).bid
            else:
                return False
            
            # Calculate SL/TP (simplified)
            pip_value = symbol_info.point * 10 if symbol_info.digits == 5 else symbol_info.point
            sl_distance = 50 * pip_value  # 50 pips
            tp_distance = 100 * pip_value  # 100 pips
            
            if signal['signal'] == 'BUY':
                sl = price - sl_distance
                tp = price + tp_distance
            else:
                sl = price + sl_distance
                tp = price - tp_distance
            
            # Create order request
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": lot_size,
                "type": order_type,
                "price": price,
                "sl": sl,
                "tp": tp,
                "deviation": 20,
                "magic": 12345,
                "comment": f"MRBEN_FX_{signal['signal']}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            
            # Send order
            result = mt5.order_send(request)
            
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                self.logger.error(f"Order failed for {symbol}: {result.retcode} - {result.comment}")
                return False
            
            self.logger.info(f"[EXEC] Trade executed for {symbol}: {signal['signal']} at {price}")
            
            # Set cooldown
            self.cooldown_until[symbol] = time.time() + self.config['trading']['cooldown_seconds']
            
            return True
            
        except Exception as e:
            self.logger.error(f"Trade execution error for {symbol}: {e}")
            return False
    
    def update_heartbeat(self):
        """Update heartbeat file"""
        try:
            heartbeat_file = "/workspace/data/live/heartbeat.txt"
            os.makedirs(os.path.dirname(heartbeat_file), exist_ok=True)
            
            with open(heartbeat_file, 'w') as f:
                f.write(f"{datetime.now().isoformat()}\n")
                f.write(f"PID: {os.getpid()}\n")
                f.write(f"Status: RUNNING\n")
                f.write(f"Active Symbols: {', '.join(self.active_symbols)}\n")
        except Exception as e:
            self.logger.error(f"Heartbeat update error: {e}")
    
    async def run_cycle(self):
        """Run one trading cycle for all symbols"""
        try:
            self.update_heartbeat()
            
            for symbol in self.all_symbols:
                try:
                    # Get market data
                    data = self.get_market_data(symbol)
                    if data is None:
                        continue
                    
                    # Generate signal
                    signal = self.generate_signal(symbol, data)
                    self.last_signals[symbol] = signal
                    
                    # Log signal
                    self.logger.info(f"[SIGNAL] {symbol}: {signal['signal']} (conf: {signal['confidence']:.3f})")
                    
                    # Execute trade if conditions met
                    if signal['signal'] in ['BUY', 'SELL'] and signal['confidence'] > 0.5:
                        if symbol in self.active_symbols:
                            success = self.execute_trade(symbol, signal)
                            if success:
                                self.logger.info(f"[ALERT] Trade executed for {symbol}")
                    
                except Exception as e:
                    self.logger.error(f"Cycle error for {symbol}: {e}")
                    continue
            
        except Exception as e:
            self.logger.error(f"Cycle error: {e}")
    
    async def run(self, max_cycles: int = 0):
        """Main trading loop"""
        self.logger.info("Starting MRBEN_FX Live Multi-Symbol Orchestrator (FX+XAU)")
        self.logger.info(f"Active symbols: {self.active_symbols}")
        self.logger.info(f"Observe-only symbols: {self.observe_symbols}")
        
        if not self.connect_mt5():
            self.logger.error("Failed to connect to MT5")
            return False
        
        self.running = True
        cycle_count = 0
        
        try:
            while self.running:
                await self.run_cycle()
                
                cycle_count += 1
                if max_cycles > 0 and cycle_count >= max_cycles:
                    break
                
                # Wait before next cycle
                await asyncio.sleep(60)  # 1 minute cycle
                
        except KeyboardInterrupt:
            self.logger.info("Received interrupt signal")
        except Exception as e:
            self.logger.error(f"Main loop error: {e}")
        finally:
            self.running = False
            mt5.shutdown()
            self.logger.info("MRBEN_FX orchestrator stopped")
        
        return True

def main():
    """Entry point for live multi-symbol trading"""
    import argparse
    
    parser = argparse.ArgumentParser(description='MRBEN_FX Live Multi-Symbol Orchestrator')
    parser.add_argument('--config', required=True, help='Configuration file path')
    parser.add_argument('--max-cycles', type=int, default=0, help='Maximum cycles (0 = infinite)')
    parser.add_argument('--background', action='store_true', help='Run in background')
    
    args = parser.parse_args()
    
    orchestrator = LiveMultiSymbolOrchestrator(args.config)
    
    if args.background:
        # Run in background
        import daemon
        with daemon.DaemonContext():
            asyncio.run(orchestrator.run(args.max_cycles))
    else:
        asyncio.run(orchestrator.run(args.max_cycles))

if __name__ == "__main__":
    main()