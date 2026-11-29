"""Phase 4 MoE placeholder. Not used in MVP.

Policy: each Expert's OOF predictions + market state (HMM / volatility /
trend strength) feed a small MLP Gate that outputs Softmax weights.
Final prediction is the weighted average. Load-balancing regularization
is required to prevent Gate collapse.
"""
