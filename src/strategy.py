"""
볼린저 밴드 매매 전략 모듈
- 하단 터치 시 매수
- 중단 도달 시 50% 매도
- 상단 도달 시 전량 매도
"""

import pandas as pd
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import List, Optional


class Signal(Enum):
    """매매 신호"""
    HOLD = 0       # 관망
    BUY = 1        # 매수
    SELL_HALF = 2  # 50% 매도
    SELL_ALL = 3   # 전량 매도


class PositionState(Enum):
    """포지션 상태"""
    EMPTY = 0      # 미보유
    FULL = 1       # 전량 보유
    HALF = 2       # 50% 보유


@dataclass
class TradeSignal:
    """매매 신호 정보"""
    date: pd.Timestamp
    signal: Signal
    price: float
    reason: str


class BollingerBandStrategy:
    """
    볼린저 밴드 기반 매매 전략
    
    매수 조건: 종가가 하단밴드 이하
    1차 매도: 종가가 중심선 이상 (50% 매도)
    2차 매도: 종가가 상단밴드 이상 (전량 매도)
    """
    
    def __init__(self, bb_period: int = 20, bb_std: float = 2.0):
        """
        Args:
            bb_period: 볼린저 밴드 기간 (기본값: 20주)
            bb_std: 표준편차 배수 (기본값: 2.0)
        """
        self.bb_period = bb_period
        self.bb_std = bb_std
    
    def generate_signals(self, df: pd.DataFrame) -> List[TradeSignal]:
        """
        매매 신호를 생성합니다.
        
        Args:
            df: 볼린저 밴드가 계산된 DataFrame
        
        Returns:
            매매 신호 리스트
        """
        signals = []
        position = PositionState.EMPTY
        
        # 볼린저 밴드 데이터 유효성 확인
        required_cols = ['Close', 'BB_Upper', 'BB_Middle', 'BB_Lower']
        for col in required_cols:
            if col not in df.columns:
                raise ValueError(f"필수 컬럼이 없습니다: {col}")
        
        # NaN 제거 (볼린저 밴드 계산 초기 기간)
        df_valid = df.dropna(subset=required_cols)
        
        for date, row in df_valid.iterrows():
            close = row['Close']
            upper = row['BB_Upper']
            middle = row['BB_Middle']
            lower = row['BB_Lower']
            
            signal = None
            
            if position == PositionState.EMPTY:
                # 미보유 상태: 하단 터치 시 매수
                if close <= lower:
                    signal = TradeSignal(
                        date=date,
                        signal=Signal.BUY,
                        price=close,
                        reason=f"하단밴드 터치 (종가: {close:,.0f} ≤ 하단: {lower:,.0f})"
                    )
                    position = PositionState.FULL
                    
            elif position == PositionState.FULL:
                # 전량 보유 상태: 중심선 도달 시 50% 매도
                if close >= middle:
                    signal = TradeSignal(
                        date=date,
                        signal=Signal.SELL_HALF,
                        price=close,
                        reason=f"중심선 도달 (종가: {close:,.0f} ≥ 중심: {middle:,.0f})"
                    )
                    position = PositionState.HALF
                    
            elif position == PositionState.HALF:
                # 50% 보유 상태
                if close >= upper:
                    # 상단 도달 시 전량 매도
                    signal = TradeSignal(
                        date=date,
                        signal=Signal.SELL_ALL,
                        price=close,
                        reason=f"상단밴드 도달 (종가: {close:,.0f} ≥ 상단: {upper:,.0f})"
                    )
                    position = PositionState.EMPTY
                elif close <= lower:
                    # 다시 하단 터치 시 추가 매수 (선택적)
                    # 현재는 무시하고 상단 도달까지 대기
                    pass
            
            if signal:
                signals.append(signal)
        
        return signals
    
    def add_signals_to_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        DataFrame에 매매 신호 컬럼을 추가합니다.
        
        Returns:
            Signal 컬럼이 추가된 DataFrame
        """
        result = df.copy()
        result['Signal'] = Signal.HOLD.value
        result['SignalName'] = ''
        
        signals = self.generate_signals(df)
        
        for sig in signals:
            if sig.date in result.index:
                result.loc[sig.date, 'Signal'] = sig.signal.value
                result.loc[sig.date, 'SignalName'] = sig.signal.name
        
        return result


if __name__ == "__main__":
    # 테스트
    import sys
    sys.path.append('..')
    from data_fetcher import fetch_weekly_data
    from indicators import calculate_bollinger_bands
    
    print("=== 삼성전자 매매 신호 테스트 ===")
    df = fetch_weekly_data('005930')
    df_bb = calculate_bollinger_bands(df)
    
    strategy = BollingerBandStrategy()
    signals = strategy.generate_signals(df_bb)
    
    print(f"\n총 {len(signals)}개 매매 신호 발생")
    for sig in signals[-10:]:
        print(f"  {sig.date.strftime('%Y-%m-%d')} | {sig.signal.name:10} | {sig.price:>10,.0f}원 | {sig.reason}")
