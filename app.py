"""
볼린저 밴드 트레이딩 시뮬레이터 - Streamlit 웹 UI
다중 종목 포트폴리오 백테스트 지원
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import sys
import os

# 현재 디렉토리를 path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_fetcher import get_bluechip_stocks, fetch_weekly_data, get_stock_name
from src.indicators import calculate_bollinger_bands
from src.strategy import BollingerBandStrategy, Signal
from src.backtester import Backtester
from src.analyzer import calculate_performance_metrics, get_trade_history


# 페이지 설정
st.set_page_config(
    page_title="볼린저 밴드 트레이딩 시뮬레이터",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 커스텀 CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 1rem;
        color: white;
    }
    .stMetric {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .stock-result {
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def create_bollinger_chart(df: pd.DataFrame, ticker: str, stock_name: str) -> go.Figure:
    """볼린저 밴드 차트 생성"""
    
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.7, 0.3],
        subplot_titles=('', '거래량')
    )
    
    # 캔들스틱 차트
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='주가',
            increasing_line_color='#ef5350',
            decreasing_line_color='#26a69a'
        ),
        row=1, col=1
    )
    
    # 볼린저 밴드
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df['BB_Upper'],
            name='상단밴드',
            line=dict(color='rgba(255, 165, 0, 0.7)', width=1),
            mode='lines'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df['BB_Middle'],
            name='중심선(20MA)',
            line=dict(color='rgba(100, 100, 255, 0.8)', width=1.5),
            mode='lines'
        ),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Scatter(
            x=df.index, y=df['BB_Lower'],
            name='하단밴드',
            line=dict(color='rgba(255, 165, 0, 0.7)', width=1),
            mode='lines',
            fill='tonexty',
            fillcolor='rgba(255, 165, 0, 0.1)'
        ),
        row=1, col=1
    )
    
    # 매매 신호 표시
    if 'Signal' in df.columns:
        # 매수 신호
        buy_signals = df[df['Signal'] == Signal.BUY.value]
        fig.add_trace(
            go.Scatter(
                x=buy_signals.index,
                y=buy_signals['Low'] * 0.98,
                mode='markers',
                marker=dict(symbol='triangle-up', size=15, color='#26a69a'),
                name='매수'
            ),
            row=1, col=1
        )
        
        # 50% 매도 신호
        sell_half = df[df['Signal'] == Signal.SELL_HALF.value]
        fig.add_trace(
            go.Scatter(
                x=sell_half.index,
                y=sell_half['High'] * 1.02,
                mode='markers',
                marker=dict(symbol='triangle-down', size=12, color='#ff9800'),
                name='50% 매도'
            ),
            row=1, col=1
        )
        
        # 전량 매도 신호
        sell_all = df[df['Signal'] == Signal.SELL_ALL.value]
        fig.add_trace(
            go.Scatter(
                x=sell_all.index,
                y=sell_all['High'] * 1.02,
                mode='markers',
                marker=dict(symbol='triangle-down', size=15, color='#ef5350'),
                name='전량 매도'
            ),
            row=1, col=1
        )
    
    # 거래량
    colors = ['#ef5350' if df['Close'].iloc[i] >= df['Open'].iloc[i] else '#26a69a' 
              for i in range(len(df))]
    
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df['Volume'],
            name='거래량',
            marker_color=colors,
            opacity=0.7
        ),
        row=2, col=1
    )
    
    # 레이아웃 설정
    fig.update_layout(
        title=f'{stock_name} ({ticker}) - 주봉 볼린저 밴드',
        height=700,
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_rangeslider_visible=False,
        template='plotly_white',
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="날짜", row=2, col=1)
    fig.update_yaxes(title_text="주가 (원)", row=1, col=1)
    fig.update_yaxes(title_text="거래량", row=2, col=1)
    
    return fig


def create_equity_chart(equity_curve: pd.Series, initial_capital: float) -> go.Figure:
    """자산 추이 차트 생성"""
    
    fig = go.Figure()
    
    fig.add_trace(
        go.Scatter(
            x=equity_curve.index,
            y=equity_curve.values,
            mode='lines',
            name='자산 가치',
            line=dict(color='#667eea', width=2),
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)'
        )
    )
    
    # 초기 자본 기준선
    fig.add_hline(
        y=initial_capital,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"초기 자본: {initial_capital:,.0f}원"
    )
    
    fig.update_layout(
        title='자산 추이 (Equity Curve)',
        xaxis_title='날짜',
        yaxis_title='자산 가치 (원)',
        height=400,
        template='plotly_white'
    )
    
    return fig


def create_multi_equity_chart(results_dict: dict, initial_capital_per_stock: float) -> go.Figure:
    """다중 종목 자산 추이 차트 생성"""
    
    fig = go.Figure()
    
    colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#00f2fe', '#43e97b', '#fa709a']
    
    for i, (ticker, data) in enumerate(results_dict.items()):
        if data['result'].equity_curve is not None and len(data['result'].equity_curve) > 0:
            fig.add_trace(
                go.Scatter(
                    x=data['result'].equity_curve.index,
                    y=data['result'].equity_curve.values,
                    mode='lines',
                    name=f"{data['name']} ({ticker})",
                    line=dict(color=colors[i % len(colors)], width=2)
                )
            )
    
    fig.add_hline(
        y=initial_capital_per_stock,
        line_dash="dash",
        line_color="gray",
        annotation_text=f"종목당 초기 자본: {initial_capital_per_stock:,.0f}원"
    )
    
    fig.update_layout(
        title='종목별 자산 추이 비교',
        xaxis_title='날짜',
        yaxis_title='자산 가치 (원)',
        height=500,
        template='plotly_white',
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    
    return fig


def create_performance_comparison_chart(results_dict: dict) -> go.Figure:
    """종목별 성과 비교 바 차트"""
    
    stocks = []
    returns = []
    colors = []
    
    for ticker, data in results_dict.items():
        stocks.append(f"{data['name']}")
        returns.append(data['metrics']['total_return_pct'])
        colors.append('#26a69a' if data['metrics']['total_return_pct'] >= 0 else '#ef5350')
    
    fig = go.Figure(data=[
        go.Bar(
            x=stocks,
            y=returns,
            marker_color=colors,
            text=[f"{r:.1f}%" for r in returns],
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title='종목별 수익률 비교',
        xaxis_title='종목',
        yaxis_title='수익률 (%)',
        height=400,
        template='plotly_white'
    )
    
    fig.add_hline(y=0, line_dash="solid", line_color="gray", line_width=1)
    
    return fig


def main():
    # 헤더
    st.markdown('<h1 class="main-header">📈 볼린저 밴드 트레이딩 시뮬레이터</h1>', unsafe_allow_html=True)
    st.markdown('---')
    
    # 사이드바 설정
    with st.sidebar:
        st.header("⚙️ 설정")
        
        # 모드 선택
        st.subheader("🔄 분석 모드")
        analysis_mode = st.radio(
            "분석 모드 선택",
            ["단일 종목", "다중 종목 (포트폴리오)"],
            index=0
        )
        
        st.markdown("---")
        
        # 종목 선택
        st.subheader("📊 종목 선택")
        
        # 우량주 목록 로드
        with st.spinner("종목 목록 로딩 중..."):
            try:
                bluechips = get_bluechip_stocks()
                stock_options = {f"{row['Name']} ({row['Code']})": row['Code'] 
                                for _, row in bluechips.head(100).iterrows()}
            except Exception as e:
                st.error(f"종목 목록 로드 실패: {e}")
                stock_options = {"삼성전자 (005930)": "005930"}
        
        if analysis_mode == "단일 종목":
            selected_stock = st.selectbox(
                "종목 선택 (시가총액 1조 이상)",
                options=list(stock_options.keys()),
                index=0
            )
            selected_tickers = [stock_options[selected_stock]]
            
            # 직접 입력
            custom_ticker = st.text_input("또는 종목코드 직접 입력", placeholder="005930")
            if custom_ticker:
                selected_tickers = [custom_ticker]
        else:
            # 다중 종목 선택
            selected_stocks = st.multiselect(
                "종목 선택 (여러 개 선택 가능)",
                options=list(stock_options.keys()),
                default=list(stock_options.keys())[:5]  # 기본 5개 선택
            )
            selected_tickers = [stock_options[s] for s in selected_stocks]
            
            if len(selected_tickers) == 0:
                st.warning("최소 1개 이상의 종목을 선택해주세요.")
            else:
                st.info(f"📌 {len(selected_tickers)}개 종목 선택됨")
        
        st.markdown("---")
        
        # 볼린저 밴드 설정
        st.subheader("📉 볼린저 밴드 설정")
        bb_period = st.slider("이동평균 기간 (주)", 5, 50, 20)
        bb_std = st.slider("표준편차 배수", 1.0, 3.0, 2.0, 0.1)
        
        st.markdown("---")
        
        # 백테스트 설정
        st.subheader("💰 백테스트 설정")
        initial_capital = st.number_input(
            "총 초기 자본금 (원)",
            min_value=1000000,
            max_value=1000000000,
            value=10000000,
            step=1000000
        )
        
        if analysis_mode == "다중 종목 (포트폴리오)" and len(selected_tickers) > 0:
            capital_per_stock = initial_capital // len(selected_tickers)
            st.caption(f"💡 종목당 배분: {capital_per_stock:,.0f}원")
        
        commission_rate = st.slider("매매 수수료 (%)", 0.0, 1.0, 0.3, 0.01) / 100
        
        st.markdown("---")
        
        # 기간 설정
        st.subheader("📅 백테스트 기간")
        end_date_input = st.date_input("종료일", datetime.now())
        
        # 기간 단위 선택
        period_unit = st.radio("기간 단위", ["월", "년"], horizontal=True)
        
        if period_unit == "월":
            months = st.slider("분석 기간 (개월)", 1, 120, 60)  # 1개월 ~ 10년
            start_date_calc = datetime.combine(end_date_input, datetime.min.time()) - timedelta(days=months*30)
            st.caption(f"📅 분석 기간: {start_date_calc.strftime('%Y-%m-%d')} ~ {end_date_input.strftime('%Y-%m-%d')} ({months}개월)")
        else:
            years = st.slider("분석 기간 (년)", 1, 10, 5)
            start_date_calc = datetime.combine(end_date_input, datetime.min.time()) - timedelta(days=years*365)
            st.caption(f"📅 분석 기간: {start_date_calc.strftime('%Y-%m-%d')} ~ {end_date_input.strftime('%Y-%m-%d')} ({years}년)")
        
        # 문자열로 변환
        start_date = start_date_calc.strftime('%Y-%m-%d')
        end_date = end_date_input.strftime('%Y-%m-%d')
        
        st.markdown("---")
        
        # 실행 버튼
        run_backtest = st.button("🚀 백테스트 실행", type="primary", use_container_width=True)
    
    # 메인 콘텐츠
    if run_backtest and len(selected_tickers) > 0:
        
        if analysis_mode == "단일 종목":
            # ===== 단일 종목 분석 =====
            ticker = selected_tickers[0]
            
            with st.spinner("데이터 수집 및 백테스트 실행 중..."):
                try:
                    df = fetch_weekly_data(ticker, start_date, end_date)
                    
                    if df.empty:
                        st.error("❌ 데이터를 가져올 수 없습니다. 종목 코드를 확인해주세요.")
                        return
                    
                    stock_name = get_stock_name(ticker)
                    df_bb = calculate_bollinger_bands(df, period=bb_period, std_dev=bb_std)
                    strategy = BollingerBandStrategy(bb_period=bb_period, bb_std=bb_std)
                    df_signals = strategy.add_signals_to_df(df_bb)
                    
                    backtester = Backtester(initial_capital=initial_capital, commission_rate=commission_rate)
                    result = backtester.run(df_bb, strategy)
                    metrics = calculate_performance_metrics(result)
                    
                    st.success(f"✅ {stock_name} ({ticker}) 백테스트 완료!")
                    
                    # 핵심 지표
                    st.markdown("### 📊 핵심 성과 지표")
                    cols = st.columns(4)
                    
                    with cols[0]:
                        st.metric(label="총 수익률", value=f"{metrics['total_return_pct']:.2f}%",
                                  delta=f"{metrics['total_return']:,.0f}원")
                    with cols[1]:
                        st.metric(label="연평균 수익률 (CAGR)", value=f"{metrics['cagr']:.2f}%")
                    with cols[2]:
                        st.metric(label="승률", value=f"{metrics['win_rate']:.1f}%",
                                  delta=f"{metrics['num_trades']}회 거래")
                    with cols[3]:
                        st.metric(label="최대 낙폭 (MDD)", value=f"{metrics['max_drawdown_pct']:.2f}%")
                    
                    st.markdown("---")
                    
                    tab1, tab2, tab3 = st.tabs(["📈 차트", "📊 자산 추이", "📋 거래 내역"])
                    
                    with tab1:
                        fig = create_bollinger_chart(df_signals, ticker, stock_name)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with tab2:
                        if result.equity_curve is not None and len(result.equity_curve) > 0:
                            fig_equity = create_equity_chart(result.equity_curve, initial_capital)
                            st.plotly_chart(fig_equity, use_container_width=True)
                        else:
                            st.info("거래가 발생하지 않아 자산 추이를 표시할 수 없습니다.")
                    
                    with tab3:
                        trades_df = get_trade_history(result)
                        if not trades_df.empty:
                            st.dataframe(trades_df, use_container_width=True)
                        else:
                            st.info("거래 내역이 없습니다.")
                
                except Exception as e:
                    st.error(f"❌ 오류 발생: {str(e)}")
                    import traceback
                    st.code(traceback.format_exc())
        
        else:
            # ===== 다중 종목 포트폴리오 분석 =====
            capital_per_stock = initial_capital // len(selected_tickers)
            results_dict = {}
            
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, ticker in enumerate(selected_tickers):
                status_text.text(f"🔄 {ticker} 분석 중... ({i+1}/{len(selected_tickers)})")
                progress_bar.progress((i + 1) / len(selected_tickers))
                
                try:
                    df = fetch_weekly_data(ticker, start_date, end_date)
                    
                    if df.empty:
                        continue
                    
                    stock_name = get_stock_name(ticker)
                    df_bb = calculate_bollinger_bands(df, period=bb_period, std_dev=bb_std)
                    strategy = BollingerBandStrategy(bb_period=bb_period, bb_std=bb_std)
                    df_signals = strategy.add_signals_to_df(df_bb)
                    
                    backtester = Backtester(initial_capital=capital_per_stock, commission_rate=commission_rate)
                    result = backtester.run(df_bb, strategy)
                    metrics = calculate_performance_metrics(result)
                    
                    results_dict[ticker] = {
                        'name': stock_name,
                        'df': df_signals,
                        'result': result,
                        'metrics': metrics
                    }
                    
                except Exception as e:
                    st.warning(f"⚠️ {ticker} 분석 실패: {e}")
                    continue
            
            progress_bar.empty()
            status_text.empty()
            
            if not results_dict:
                st.error("❌ 분석할 수 있는 종목이 없습니다.")
                return
            
            st.success(f"✅ {len(results_dict)}개 종목 백테스트 완료!")
            
            # ===== 포트폴리오 통합 성과 =====
            st.markdown("### 📊 포트폴리오 통합 성과")
            
            total_initial = capital_per_stock * len(results_dict)
            total_final = sum(d['metrics']['final_capital'] for d in results_dict.values())
            total_return = total_final - total_initial
            total_return_pct = (total_return / total_initial) * 100
            
            avg_win_rate = np.mean([d['metrics']['win_rate'] for d in results_dict.values()])
            total_trades = sum(d['metrics']['num_trades'] for d in results_dict.values())
            avg_mdd = np.mean([d['metrics']['max_drawdown_pct'] for d in results_dict.values()])
            
            cols = st.columns(5)
            
            with cols[0]:
                st.metric(label="총 투자금", value=f"{total_initial:,.0f}원")
            with cols[1]:
                st.metric(label="최종 자산", value=f"{total_final:,.0f}원",
                          delta=f"{total_return:+,.0f}원")
            with cols[2]:
                st.metric(label="포트폴리오 수익률", value=f"{total_return_pct:+.2f}%")
            with cols[3]:
                st.metric(label="평균 승률", value=f"{avg_win_rate:.1f}%",
                          delta=f"총 {total_trades}회 거래")
            with cols[4]:
                st.metric(label="평균 MDD", value=f"{avg_mdd:.2f}%")
            
            st.markdown("---")
            
            # ===== 탭 구성 =====
            tab1, tab2, tab3, tab4 = st.tabs(["📊 종목별 비교", "📈 자산 추이", "📋 상세 결과", "🏆 순위"])
            
            with tab1:
                fig_compare = create_performance_comparison_chart(results_dict)
                st.plotly_chart(fig_compare, use_container_width=True)
            
            with tab2:
                fig_multi = create_multi_equity_chart(results_dict, capital_per_stock)
                st.plotly_chart(fig_multi, use_container_width=True)
            
            with tab3:
                # 종목별 상세 결과 테이블
                summary_data = []
                for ticker, data in results_dict.items():
                    m = data['metrics']
                    r = data['result']
                    
                    # 상태에 따른 이모지
                    if r.had_buy_signal:
                        status_emoji = "✅"
                    else:
                        status_emoji = "⚠️"
                    
                    summary_data.append({
                        '상태': f"{status_emoji} {r.status_message}",
                        '종목코드': ticker,
                        '종목명': data['name'],
                        '초기자본': f"{m['initial_capital']:,.0f}원",
                        '최종자본': f"{m['final_capital']:,.0f}원",
                        '수익률': f"{m['total_return_pct']:+.2f}%",
                        'CAGR': f"{m['cagr']:.2f}%",
                        '거래횟수': m['num_trades'],
                        '승률': f"{m['win_rate']:.1f}%",
                        'MDD': f"{m['max_drawdown_pct']:.2f}%"
                    })
                
                summary_df = pd.DataFrame(summary_data)
                st.dataframe(summary_df, use_container_width=True, hide_index=True)
                
                # 매수 신호 없는 종목 안내
                no_signal_count = sum(1 for d in results_dict.values() if not d['result'].had_buy_signal)
                if no_signal_count > 0:
                    st.warning(f"⚠️ {no_signal_count}개 종목에서 분석 기간 내 매수 신호가 발생하지 않았습니다. 분석 기간을 늘려보세요.")
            
            with tab4:
                # 수익률 순위
                sorted_results = sorted(results_dict.items(), 
                                        key=lambda x: x[1]['metrics']['total_return_pct'], 
                                        reverse=True)
                
                st.markdown("#### 🥇 수익률 TOP 종목")
                for i, (ticker, data) in enumerate(sorted_results[:5]):
                    m = data['metrics']
                    color = "🟢" if m['total_return_pct'] >= 0 else "🔴"
                    st.markdown(f"**{i+1}. {data['name']}** ({ticker}): {color} {m['total_return_pct']:+.2f}%")
                
                st.markdown("---")
                
                st.markdown("#### 📉 수익률 BOTTOM 종목")
                for i, (ticker, data) in enumerate(sorted_results[-5:]):
                    m = data['metrics']
                    color = "🟢" if m['total_return_pct'] >= 0 else "🔴"
                    st.markdown(f"**{len(sorted_results)-4+i}. {data['name']}** ({ticker}): {color} {m['total_return_pct']:+.2f}%")
    
    elif not run_backtest:
        # 초기 화면
        st.markdown("""
        ## 🎯 사용 방법
        
        ### 단일 종목 분석
        1. 분석 모드에서 **"단일 종목"** 선택
        2. 분석할 종목 선택
        3. **"백테스트 실행"** 버튼 클릭
        
        ### 다중 종목 포트폴리오 분석
        1. 분석 모드에서 **"다중 종목 (포트폴리오)"** 선택
        2. 분석할 종목들을 **여러 개 선택**
        3. 자본금은 선택한 종목 수로 **균등 배분**됩니다
        4. **"백테스트 실행"** 버튼 클릭
        
        ---
        
        ## 📊 전략 설명
        
        | 조건 | 행동 |
        |------|------|
        | 주가 ≤ 볼린저 밴드 하단 | **매수** (배분 자금 전액) |
        | 주가 ≥ 볼린저 밴드 중단 | **50% 매도** |
        | 주가 ≥ 볼린저 밴드 상단 | **전량 매도** |
        
        ---
        
        ## ⚠️ 주의사항
        
        - 이 시뮬레이터는 **교육 및 연구 목적**으로만 사용하세요.
        - 과거 성과가 미래 수익을 보장하지 않습니다.
        - 실제 투자 전 충분한 검토가 필요합니다.
        """)


if __name__ == "__main__":
    main()
