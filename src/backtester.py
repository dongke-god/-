"""
백테스팅 엔진 모듈
- 매매 전략 시뮬레이션
- 수익률 및 성과 계산
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from .strategy import Signal, BollingerBandStrategy


@dataclass
class Trade:
    """개별 거래 기록"""
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    quantity: float = 0
    profit: float = 0
    profit_pct: float = 0
    trade_type: str = ""  # "FULL" or "HALF"


@dataclass
class BacktestResult:
    """백테스트 결과"""
    initial_capital: float
    final_capital: float
    total_return: float
    total_return_pct: float
    num_trades: int
    win_rate: float
    max_drawdown: float
    max_drawdown_pct: float
    trades: List[Trade] = field(default_factory=list)
    equity_curve: pd.Series = None
    had_buy_signal: bool = False  # 매수 신호 발생 여부
    status_message: str = ""  # 상태 메시지
    

class Backtester:
    """백테스팅 엔진"""
    
    def __init__(
        self,
        initial_capital: float = 10_000_000,
        commission_rate: float = 0.003,  # 0.3% 수수료
        tax_rate: float = 0.0023,         # 0.23% 세금 (매도 시)
    ):
        """
        Args:
            initial_capital: 초기 자본금 (기본값: 1000만원)
            commission_rate: 매매 수수료율 (기본값: 0.3%)
            tax_rate: 세금율 (기본값: 0.23%, 매도 시만)
        """
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.tax_rate = tax_rate
    
    def run(self, df: pd.DataFrame, strategy: BollingerBandStrategy) -> BacktestResult:
        """
        백테스트를 실행합니다.
        
        Args:
            df: 볼린저 밴드가 계산된 DataFrame
            strategy: 매매 전략 객체
        
        Returns:
            백테스트 결과
        """
        # 신호 생성
        signals = strategy.generate_signals(df)
        
        # 초기화
        cash = self.initial_capital
        shares = 0
        shares_half = 0  # 절반 매도 후 남은 수량
        entry_price = 0
        trades: List[Trade] = []
        equity_history = []
        current_trade: Optional[Trade] = None
        
        # 유효한 데이터만 사용
        required_cols = ['Close', 'BB_Upper', 'BB_Middle', 'BB_Lower']
        df_valid = df.dropna(subset=required_cols)
        
        # 신호를 딕셔너리로 변환 (빠른 조회)
        signal_dict = {sig.date: sig for sig in signals}
        
        for date, row in df_valid.iterrows():
            close = row['Close']
            
            # 해당 날짜의 신호 확인
            sig = signal_dict.get(date)
            
            if sig:
                if sig.signal == Signal.BUY:
                    # 매수: 전체 자금으로 매수
                    buy_cost = cash * (1 - self.commission_rate)
                    shares = int(buy_cost / close)
                    actual_cost = shares * close * (1 + self.commission_rate)
                    cash -= actual_cost
                    entry_price = close
                    
                    current_trade = Trade(
                        entry_date=date,
                        entry_price=close,
                        quantity=shares,
                        trade_type="FULL"
                    )
                    
                elif sig.signal == Signal.SELL_HALF:
                    # 50% 매도
                    sell_shares = shares // 2
                    shares_half = shares - sell_shares
                    
                    sell_value = sell_shares * close
                    sell_cost = sell_value * (self.commission_rate + self.tax_rate)
                    cash += sell_value - sell_cost
                    
                    # 첫 번째 매도 기록
                    if current_trade:
                        half_trade = Trade(
                            entry_date=current_trade.entry_date,
                            entry_price=entry_price,
                            exit_date=date,
                            exit_price=close,
                            quantity=sell_shares,
                            profit=(close - entry_price) * sell_shares - sell_cost,
                            profit_pct=(close / entry_price - 1) * 100,
                            trade_type="HALF"
                        )
                        trades.append(half_trade)
                    
                    shares = shares_half
                    
                elif sig.signal == Signal.SELL_ALL:
                    # 전량 매도
                    sell_value = shares * close
                    sell_cost = sell_value * (self.commission_rate + self.tax_rate)
                    cash += sell_value - sell_cost
                    
                    # 두 번째 매도 기록
                    if current_trade:
                        full_trade = Trade(
                            entry_date=current_trade.entry_date,
                            entry_price=entry_price,
                            exit_date=date,
                            exit_price=close,
                            quantity=shares,
                            profit=(close - entry_price) * shares - sell_cost,
                            profit_pct=(close / entry_price - 1) * 100,
                            trade_type="REMAINING"
                        )
                        trades.append(full_trade)
                    
                    shares = 0
                    current_trade = None
            
            # 평가 자산 기록
            equity = cash + shares * close
            equity_history.append({'date': date, 'equity': equity})
        
        # ===== 백테스트 종료 시점에 미매도 포지션 강제 청산 =====
        if shares > 0 and len(df_valid) > 0:
            last_date = df_valid.index[-1]
            last_close = df_valid.iloc[-1]['Close']
            
            # 남은 주식 전량 매도
            sell_value = shares * last_close
            sell_cost = sell_value * (self.commission_rate + self.tax_rate)
            cash += sell_value - sell_cost
            
            # 강제 청산 거래 기록
            if current_trade:
                forced_trade = Trade(
                    entry_date=current_trade.entry_date,
                    entry_price=entry_price,
                    exit_date=last_date,
                    exit_price=last_close,
                    quantity=shares,
                    profit=(last_close - entry_price) * shares - sell_cost,
                    profit_pct=(last_close / entry_price - 1) * 100,
                    trade_type="FORCED_EXIT"  # 강제 청산 표시
                )
                trades.append(forced_trade)
            
            shares = 0
            current_trade = None
            
            # 마지막 자산 업데이트
            if equity_history:
                equity_history[-1]['equity'] = cash
        
        # 결과 계산
        if equity_history:
            equity_df = pd.DataFrame(equity_history)
            if 'date' in equity_df.columns:
                equity_df = equity_df.set_index('date')
                equity_series = equity_df['equity']
            else:
                equity_series = pd.Series(dtype=float)
        else:
            equity_series = pd.Series(dtype=float)
        
        final_capital = equity_series.iloc[-1] if len(equity_series) > 0 else self.initial_capital
        total_return = final_capital - self.initial_capital
        total_return_pct = (total_return / self.initial_capital) * 100
        
        # 승률 계산
        winning_trades = [t for t in trades if t.profit > 0]
        win_rate = len(winning_trades) / len(trades) * 100 if trades else 0
        
        # MDD 계산
        if len(equity_series) > 0:
            rolling_max = equity_series.expanding().max()
            drawdown = equity_series - rolling_max
            max_drawdown = drawdown.min()
            max_drawdown_pct = (max_drawdown / rolling_max[drawdown.idxmin()]) * 100
        else:
            max_drawdown = 0
            max_drawdown_pct = 0
        
        # 매수 신호 발생 여부 및 상태 메시지
        had_buy_signal = len(trades) > 0
        if not had_buy_signal:
            if len(df_valid) < 20:  # 볼린저 밴드 계산에 필요한 최소 데이터
                status_message = "데이터 부족 (최소 20주 필요)"
            else:
                status_message = "분석 기간 내 매수 신호 없음"
        else:
            status_message = "정상 분석 완료"
        
        return BacktestResult(
            initial_capital=self.initial_capital,
            final_capital=final_capital,
            total_return=total_return,
            total_return_pct=total_return_pct,
            num_trades=len(trades),
            win_rate=win_rate,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            trades=trades,
            equity_curve=equity_series,
            had_buy_signal=had_buy_signal,
            status_message=status_message
        )


if __name__ == "__main__":
    # 테스트
    import sys
    sys.path.append('..')
    from data_fetcher import fetch_weekly_data
    from indicators import calculate_bollinger_bands
    
    print("=== 삼성전자 백테스트 ===")
    df = fetch_weekly_data('005930')
    df_bb = calculate_bollinger_bands(df)
    
    strategy = BollingerBandStrategy()
    backtester = Backtester(initial_capital=10_000_000)
    result = backtester.run(df_bb, strategy)
    
    print(f"\n초기 자본: {result.initial_capital:,.0f}원")
    print(f"최종 자본: {result.final_capital:,.0f}원")
    print(f"총 수익: {result.total_return:,.0f}원 ({result.total_return_pct:.2f}%)")
    print(f"거래 횟수: {result.num_trades}회")
    print(f"승률: {result.win_rate:.1f}%")
    print(f"최대 낙폭(MDD): {result.max_drawdown_pct:.2f}%")
