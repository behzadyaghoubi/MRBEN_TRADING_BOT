"""
MRBEN_FX - Professional Trading System
Live Multi-Symbol Trading Module
"""

__version__ = "1.0.0"
__author__ = "MRBEN_FX Team"

from .live import multi_symbol, multi_symbol_crypto
from .cli import cli

__all__ = ["multi_symbol", "multi_symbol_crypto", "cli"]