"""
기술적 지표 계산 모듈
- 볼린저 밴드 계산
"""

import pandas as pd
import numpy as np


def calculate_bollinger_bands(
    df: pd.DataFrame,
    period: int = 20,
    std_dev: float = 2.0,
    column: str = 'Close'
) -> pd.DataFrame:
    """
    볼린저 밴드를 계산합니다.
    
    Args:
        df: OHLCV 데이터프레임
        period: 이동평균 기간 (기본값: 20)
        std_dev: 표준편차 배수 (기본값: 2.0)
        column: 계산에 사용할 컬럼 (기본값: 'Close')
    
    Returns:
        볼린저 밴드가 추가된 DataFrame
        - BB_Middle: 중심선 (이동평균)
        - BB_Upper: 상단 밴드
        - BB_Lower: 하단 밴드
        - BB_Width: 밴드 폭
        - BB_PercentB: %B 지표 (0~1 범위, 밴드 내 위치)
    """
    result = df.copy()
    
    # 중심선 (단순이동평균)
    result['BB_Middle'] = result[column].rolling(window=period).mean()
    
    # 표준편차
    rolling_std = result[column].rolling(window=period).std()
    
    # 상단/하단 밴드
    result['BB_Upper'] = result['BB_Middle'] + (rolling_std * std_dev)
    result['BB_Lower'] = result['BB_Middle'] - (rolling_std * std_dev)
    
    # 밴드 폭 (상단-하단)
    result['BB_Width'] = result['BB_Upper'] - result['BB_Lower']
    
    # %B 지표: (종가 - 하단) / (상단 - 하단)
    # 0 = 하단 터치, 0.5 = 중심선, 1 = 상단 터치
    result['BB_PercentB'] = (result[column] - result['BB_Lower']) / result['BB_Width']
    
    return result


def detect_band_touch(df: pd.DataFrame, threshold: float = 0.02) -> pd.DataFrame:
    """
    볼린저 밴드 터치 여부를 감지합니다.
    
    Args:
        df: 볼린저 밴드가 계산된 DataFrame
        threshold: 터치 판정 임계값 (기본값: 2%)
    
    Returns:
        터치 신호가 추가된 DataFrame
        - Touch_Lower: 하단 터치 여부
        - Touch_Middle: 중심선 터치 여부
        - Touch_Upper: 상단 터치 여부
    """
    result = df.copy()
    
    # 하단 터치: 종가가 하단밴드 이하 또는 매우 근접
    result['Touch_Lower'] = result['Close'] <= result['BB_Lower'] * (1 + threshold)
    
    # 중심선 터치: 종가가 중심선 근처
    middle_range = result['BB_Width'] * threshold
    result['Touch_Middle'] = abs(result['Close'] - result['BB_Middle']) <= middle_range
    
    # 상단 터치: 종가가 상단밴드 이상 또는 매우 근접
    result['Touch_Upper'] = result['Close'] >= result['BB_Upper'] * (1 - threshold)
    
    return result


if __name__ == "__main__":
    # 테스트
    import sys
    sys.path.append('..')
    from data_fetcher import fetch_weekly_data
    
    print("=== 삼성전자 볼린저 밴드 테스트 ===")
    df = fetch_weekly_data('005930')
    df_bb = calculate_bollinger_bands(df)
    df_bb = detect_band_touch(df_bb)
    
    print(df_bb[['Close', 'BB_Upper', 'BB_Middle', 'BB_Lower', 'BB_PercentB']].tail(10))
