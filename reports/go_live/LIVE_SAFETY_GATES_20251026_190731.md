# LIVE SAFETY GATES REPORT

**Timestamp:** 20251026_190731

## Gate Summary: AMBER

### ⚠️ MT5_CONNECTION
- **Status:** AMBER
- **Message:** MT5 check skipped: No module named 'MetaTrader5'
- **details:** Will attempt connection on live start

### ⚠️ DATA_FRESHNESS
- **Status:** AMBER
- **Message:** No data files found (may use live feed)
- **details:** System will fetch live data on start

### ✅ ENSEMBLE_SANITY
- **Status:** GREEN
- **Message:** Found 21 model files
- **models:** ['mrben_ai_signal_filter_xgb.joblib', 'lstm_balanced_fixed_scaler.joblib', 'lstm_simple_fixed_label_encoder.joblib']
- **details:** Ensemble models available

### ✅ GUARDRAILS
- **Status:** GREEN
- **Message:** Guardrails configured
- **max_trades:** 2
- **cooldown:** 180
- **max_spread:** 180

### ✅ RISK_LIMITS
- **Status:** GREEN
- **Message:** All risk limits OK
- **checks:** [('max_open_trades', '✓', 2), ('max_daily_loss', '✓', '2.0%'), ('base_risk', '✓', '0.5%')]

