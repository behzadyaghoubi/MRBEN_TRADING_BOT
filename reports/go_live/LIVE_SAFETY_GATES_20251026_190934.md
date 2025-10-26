# LIVE SAFETY GATES 20251026_190934

- Gate Summary: **RED**

## MT5_CONNECTION
- Status: **RED**
- Reason: MetaTrader5 module not available in environment

## DATA_FRESHNESS
- Status: **RED**
- Reason: No data bridge; CLI mrben_fx not present to verify H1 bars

## ENSEMBLE_SANITY
- Status: **RED**
- Reason: mrben_fx package not found; ensemble and calibrator unavailable

## GUARDRAILS
- Status: **RED**
- Reason: Guardrail verification unavailable without CLI; fail-closed

## PPO_POLICY
- Status: **AMBER**
- Reason: Optional; policy file not located in this workspace

## RISK_LIMITS
- Status: **RED**
- Reason: Cannot confirm caps/cooldown/drawdown without runtime; fail-closed

## Prerequisites
- mrben_fx present: `False`
- mrben_fx error: `ModuleNotFoundError: No module named 'mrben_fx'`
- MetaTrader5 present: `False`
- MT5 import error: `ModuleNotFoundError: No module named 'MetaTrader5'`
- Configs:
  - configs/live_multi.yaml: `False`
  - configs/live_multi_crypto.yaml: `False`
  - config/live_multi.yaml: `False`
  - config/live_multi_crypto.yaml: `False`