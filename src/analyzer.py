"""
성과 분석 모듈
- 백테스트 결과 분석
- 성과 지표 계산
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
from .backtester import BacktestResult


def calculate_performance_metrics(result: BacktestResult) -> Dict[str, Any]:
    """
    백테스트 결과에서 성과 지표를 계산합니다.
    
    Args:
        result: 백테스트 결과
    
    Returns:
        성과 지표 딕셔너리
    """
    metrics = {
        # 기본 정보
        "initial_capital": result.initial_capital,
        "final_capital": result.final_capital,
        "total_return": result.total_return,
        "total_return_pct": result.total_return_pct,
        
        # 거래 통계
        "num_trades": result.num_trades,
        "win_rate": result.win_rate,
        
        # 리스크 지표
        "max_drawdown": result.max_drawdown,
        "max_drawdown_pct": result.max_drawdown_pct,
    }
    
    # CAGR (연평균 수익률) 계산
    if result.equity_curve is not None and len(result.equity_curve) > 0:
        start_date = result.equity_curve.index[0]
        end_date = result.equity_curve.index[-1]
        years = (end_date - start_date).days / 365.25
        
        if years > 0:
            cagr = (result.final_capital / result.initial_capital) ** (1 / years) - 1
            metrics["cagr"] = cagr * 100
        else:
            metrics["cagr"] = 0
    else:
        metrics["cagr"] = 0
    
    # 평균 수익/손실 계산
    if result.trades:
        profits = [t.profit for t in result.trades]
        winning_profits = [p for p in profits if p > 0]
        losing_profits = [p for p in profits if p < 0]
        
        metrics["avg_profit"] = np.mean(winning_profits) if winning_profits else 0
        metrics["avg_loss"] = np.mean(losing_profits) if losing_profits else 0
        
        # 손익비 (Profit Factor)
        total_profit = sum(winning_profits) if winning_profits else 0
        total_loss = abs(sum(losing_profits)) if losing_profits else 1
        metrics["profit_factor"] = total_profit / total_loss if total_loss > 0 else float('inf')
        
        # 평균 보유 기간
        holding_days = []
        for t in result.trades:
            if t.exit_date and t.entry_date:
                days = (t.exit_date - t.entry_date).days
                holding_days.append(days)
        metrics["avg_holding_days"] = np.mean(holding_days) if holding_days else 0
    else:
        metrics["avg_profit"] = 0
        metrics["avg_loss"] = 0
        metrics["profit_factor"] = 0
        metrics["avg_holding_days"] = 0
    
    return metrics


def format_metrics_report(metrics: Dict[str, Any]) -> str:
    """
    성과 지표를 보기 좋은 형식으로 출력합니다.
    
    Args:
        metrics: 성과 지표 딕셔너리
    
    Returns:
        포맷된 보고서 문자열
    """
    report = """
╔══════════════════════════════════════════════════╗
║           📊 백테스트 성과 보고서                ║
╠══════════════════════════════════════════════════╣
║  💰 수익률                                       ║
║  ├─ 초기 자본금: {initial_capital:>15,.0f}원           ║
║  ├─ 최종 자본금: {final_capital:>15,.0f}원           ║
║  ├─ 총 수익금:   {total_return:>+15,.0f}원           ║
║  ├─ 총 수익률:   {total_return_pct:>+14.2f}%            ║
║  └─ 연평균(CAGR): {cagr:>+13.2f}%            ║
╠══════════════════════════════════════════════════╣
║  📈 거래 통계                                    ║
║  ├─ 총 거래 횟수: {num_trades:>14}회            ║
║  ├─ 승률:        {win_rate:>14.1f}%            ║
║  ├─ 평균 수익:   {avg_profit:>+15,.0f}원           ║
║  ├─ 평균 손실:   {avg_loss:>+15,.0f}원           ║
║  └─ 손익비:      {profit_factor:>14.2f}            ║
╠══════════════════════════════════════════════════╣
║  ⚠️ 리스크 지표                                  ║
║  ├─ 최대 낙폭(MDD): {max_drawdown_pct:>+12.2f}%            ║
║  └─ 평균 보유 기간: {avg_holding_days:>12.0f}일           ║
╚══════════════════════════════════════════════════╝
""".format(**metrics)
    
    return report


def get_trade_history(result: BacktestResult) -> pd.DataFrame:
    """
    거래 내역을 DataFrame으로 반환합니다.
    
    Args:
        result: 백테스트 결과
    
    Returns:
        거래 내역 DataFrame
    """
    if not result.trades:
        return pd.DataFrame()
    
    data = []
    for t in result.trades:
        data.append({
            '매수일': t.entry_date.strftime('%Y-%m-%d') if t.entry_date else '',
            '매수가': t.entry_price,
            '매도일': t.exit_date.strftime('%Y-%m-%d') if t.exit_date else '',
            '매도가': t.exit_price,
            '수량': t.quantity,
            '수익금': t.profit,
            '수익률(%)': t.profit_pct,
            '거래유형': t.trade_type
        })
    
    return pd.DataFrame(data)


if __name__ == "__main__":
    # 테스트
    import sys
    sys.path.append('..')
    from data_fetcher import fetch_weekly_data
    from indicators import calculate_bollinger_bands
    from strategy import BollingerBandStrategy
    from backtester import Backtester
    
    print("=== 삼성전자 성과 분석 ===")
    df = fetch_weekly_data('005930')
    df_bb = calculate_bollinger_bands(df)
    
    strategy = BollingerBandStrategy()
    backtester = Backtester()
    result = backtester.run(df_bb, strategy)
    
    metrics = calculate_performance_metrics(result)
    print(format_metrics_report(metrics))
    
    print("\n=== 거래 내역 ===")
    trades_df = get_trade_history(result)
    print(trades_df.to_string())
