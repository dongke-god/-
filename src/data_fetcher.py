"""
한국 주식 데이터 수집 모듈
- yfinance를 사용하여 주식 데이터 수집
- 시가총액 1조 이상 우량주 필터링
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


# 시가총액 1조 이상 대표 우량주 목록 (하드코딩)
# yfinance는 한국 주식 전체 목록 조회가 어려워 대표 종목 사전 정의
BLUECHIP_STOCKS = {
    # KOSPI 대형주
    "005930": {"name": "삼성전자", "market": "KS"},
    "000660": {"name": "SK하이닉스", "market": "KS"},
    "373220": {"name": "LG에너지솔루션", "market": "KS"},
    "207940": {"name": "삼성바이오로직스", "market": "KS"},
    "005935": {"name": "삼성전자우", "market": "KS"},
    "005380": {"name": "현대차", "market": "KS"},
    "000270": {"name": "기아", "market": "KS"},
    "068270": {"name": "셀트리온", "market": "KS"},
    "035420": {"name": "NAVER", "market": "KS"},
    "035720": {"name": "카카오", "market": "KS"},
    "051910": {"name": "LG화학", "market": "KS"},
    "006400": {"name": "삼성SDI", "market": "KS"},
    "105560": {"name": "KB금융", "market": "KS"},
    "055550": {"name": "신한지주", "market": "KS"},
    "096770": {"name": "SK이노베이션", "market": "KS"},
    "003670": {"name": "포스코홀딩스", "market": "KS"},
    "028260": {"name": "삼성물산", "market": "KS"},
    "012330": {"name": "현대모비스", "market": "KS"},
    "066570": {"name": "LG전자", "market": "KS"},
    "003550": {"name": "LG", "market": "KS"},
    "034730": {"name": "SK", "market": "KS"},
    "015760": {"name": "한국전력", "market": "KS"},
    "017670": {"name": "SK텔레콤", "market": "KS"},
    "030200": {"name": "KT", "market": "KS"},
    "086790": {"name": "하나금융지주", "market": "KS"},
    "032830": {"name": "삼성생명", "market": "KS"},
    "018260": {"name": "삼성에스디에스", "market": "KS"},
    "033780": {"name": "KT&G", "market": "KS"},
    "011200": {"name": "HMM", "market": "KS"},
    "009150": {"name": "삼성전기", "market": "KS"},
    "034220": {"name": "LG디스플레이", "market": "KS"},
    "010130": {"name": "고려아연", "market": "KS"},
    "000810": {"name": "삼성화재", "market": "KS"},
    "036570": {"name": "엔씨소프트", "market": "KS"},
    "090430": {"name": "아모레퍼시픽", "market": "KS"},
    "251270": {"name": "넷마블", "market": "KS"},
    "011170": {"name": "롯데케미칼", "market": "KS"},
    "000720": {"name": "현대건설", "market": "KS"},
    "010950": {"name": "S-Oil", "market": "KS"},
    "004020": {"name": "현대제철", "market": "KS"},
    "097950": {"name": "CJ제일제당", "market": "KS"},
    "005490": {"name": "POSCO", "market": "KS"},
    "047810": {"name": "한국항공우주", "market": "KS"},
    "326030": {"name": "SK바이오팜", "market": "KS"},
    # KOSDAQ 대형주
    "247540": {"name": "에코프로비엠", "market": "KQ"},
    "086520": {"name": "에코프로", "market": "KQ"},
    "041510": {"name": "에스엠", "market": "KQ"},
    "293490": {"name": "카카오게임즈", "market": "KQ"},
    "035900": {"name": "JYP Ent.", "market": "KQ"},
    "263750": {"name": "펄어비스", "market": "KQ"},
}


def get_bluechip_stocks(min_market_cap: float = 1_000_000_000_000) -> pd.DataFrame:
    """
    시가총액 1조원 이상의 우량주 목록을 반환합니다.
    
    Args:
        min_market_cap: 최소 시가총액 (현재 미사용, 하드코딩된 목록 반환)
    
    Returns:
        우량주 목록 DataFrame (Code, Name, Market)
    """
    data = []
    for code, info in BLUECHIP_STOCKS.items():
        data.append({
            'Code': code,
            'Name': info['name'],
            'Market': info['market']
        })
    
    return pd.DataFrame(data)


def get_yf_ticker(code: str) -> str:
    """
    종목 코드를 yfinance 티커로 변환합니다.
    
    Args:
        code: 한국 종목 코드 (예: '005930')
    
    Returns:
        yfinance 티커 (예: '005930.KS')
    """
    # 종목 정보에서 마켓 확인
    if code in BLUECHIP_STOCKS:
        market = BLUECHIP_STOCKS[code]['market']
        return f"{code}.{market}"
    
    # 기본값은 KOSPI
    return f"{code}.KS"


def fetch_weekly_data(ticker: str, start_date: str = None, end_date: str = None) -> pd.DataFrame:
    """
    특정 종목의 주봉 데이터를 수집합니다.
    
    Args:
        ticker: 종목 코드 (예: '005930')
        start_date: 시작일 (예: '2019-01-01'), 기본값 5년 전
        end_date: 종료일 (예: '2024-01-01'), 기본값 오늘
    
    Returns:
        주봉 데이터 DataFrame (날짜, 시가, 고가, 저가, 종가, 거래량)
    """
    try:
        # 기본 날짜 설정
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=5*365)).strftime('%Y-%m-%d')
        
        # yfinance 티커 변환
        yf_ticker = get_yf_ticker(ticker)
        
        # 주봉 데이터 수집
        stock = yf.Ticker(yf_ticker)
        df = stock.history(start=start_date, end=end_date, interval='1wk')
        
        if df.empty:
            # KOSDAQ으로 재시도
            if '.KS' in yf_ticker:
                yf_ticker = yf_ticker.replace('.KS', '.KQ')
                stock = yf.Ticker(yf_ticker)
                df = stock.history(start=start_date, end=end_date, interval='1wk')
            
            if df.empty:
                print(f"⚠️ {ticker}: 데이터가 없습니다.")
                return pd.DataFrame()
        
        # 필요한 컬럼만 선택 및 이름 통일
        df = df[['Open', 'High', 'Low', 'Close', 'Volume']].copy()
        
        return df
        
    except Exception as e:
        print(f"❌ {ticker} 데이터 수집 실패: {e}")
        return pd.DataFrame()


def get_stock_name(ticker: str) -> str:
    """종목 코드로 종목명을 조회합니다."""
    if ticker in BLUECHIP_STOCKS:
        return BLUECHIP_STOCKS[ticker]['name']
    return ticker


if __name__ == "__main__":
    # 테스트
    print("=== 시가총액 1조 이상 우량주 ===")
    bluechips = get_bluechip_stocks()
    print(f"총 {len(bluechips)}개 종목")
    print(bluechips.head(10))
    
    print("\n=== 삼성전자 주봉 데이터 ===")
    samsung = fetch_weekly_data('005930')
    print(samsung.tail())
