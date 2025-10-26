#!/usr/bin/env python3
"""
Background starter for FX orchestrator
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

from src.mrben_fx.live.multi_symbol import LiveMultiSymbolOrchestrator

async def main():
    """Start FX orchestrator"""
    print("Starting FX+XAU Live Orchestrator...")
    
    # Log PID
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    pid_file = f"/workspace/logs/live/orchestrator_fx_{timestamp}.pid"
    os.makedirs(os.path.dirname(pid_file), exist_ok=True)
    
    with open(pid_file, 'w') as f:
        f.write(str(os.getpid()))
    
    print(f"FX Orchestrator PID {os.getpid()} logged to: {pid_file}")
    
    # Create and run orchestrator
    orchestrator = LiveMultiSymbolOrchestrator('/workspace/configs/live_multi.yaml')
    await orchestrator.run(max_cycles=0)  # Run indefinitely

if __name__ == "__main__":
    asyncio.run(main())