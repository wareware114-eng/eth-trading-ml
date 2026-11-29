import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, brier_score_loss

def regression_metrics(y, p):
    return {"mae": float(mean_absolute_error(y,p)), "rmse": float(np.sqrt(mean_squared_error(y,p)))}
def classification_metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": float(accuracy_score(y,pred)), "brier": float(brier_score_loss(y,prob))}
def simple_backtest(returns, signals, fee=0.001, slippage=0.0005):
    """signals: 1=long, 0=flat. 取引コストはポジション変化時に課すMVP版。"""
    pos = np.asarray(signals, dtype=float)
    turnover = np.abs(np.diff(np.r_[0, pos]))
    pnl = pos*np.asarray(returns) - turnover*(fee+slippage)
    equity = np.cumprod(1+pnl)
    sharpe = float(np.mean(pnl)/np.std(pnl)*np.sqrt(24*365)) if np.std(pnl)>0 else 0.0
    maxdd = float(np.min(equity/np.maximum.accumulate(equity)-1)) if len(equity) else 0.0
    return {"net_pnl_total": float(equity[-1]-1) if len(equity) else 0.0, "sharpe": sharpe, "max_dd": maxdd, "trades": int(turnover.sum())}
