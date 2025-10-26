#!/usr/bin/env python3
"""
Background starter for Crypto orchestrator
"""

import asyncio
import os
import sys
from datetime import datetime

# Add paths
sys.path.append('/workspace/src')
sys.path.append('/workspace')

# Set environment
os.environ['PYTHONPATH'] = '/workspace/src:/workspace'

from src.mrben_fx.live.multi_symbol_crypto import LiveCryptoOrchestrator

async def main():
    """Start Crypto orchestrator"""
    print("Starting Crypto Live Orchestrator...")
    
    # Log PID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pid_file = f"/workspace/logs/live/orchestrator_crypto_{timestamp}.pid"
    os.makedirs(os.path.dirname(pid_file), exist_ok=True)
    
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))
    
    print(f"Crypto Orchestrator PID {os.getpid()} logged to: {pid_file}")
    
    # Create and run orchestrator
    orchestrator = LiveCryptoOrchestrator('/workspace/configs/live_multi_crypto.yaml')
    await orchestrator.run(max_cycles=0)  # Run indefinitely

if __name__ == "__main__":
    asyncio.run(main())