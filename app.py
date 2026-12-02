from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title='DeFi Stress Lab', page_icon='📈', layout='wide')
COLORS = dict(fixed='#64748B', displacement='#E69F00', volatility='#2563EB', liquidity='#9333EA', hybrid='#059669')
@st.cache_data
def load(folder, name):
    return pd.read_csv(ROOT / 'results' / folder / (name + '.csv'))

def chart(fig):
    fig.update_layout(template='plotly_white', margin=dict(l=25,r=25,t=55,b=30))
    st.plotly_chart(fig, use_container_width=True)

def pct(df, cols):
    d=df.copy()
    for c in cols: d[c]=100*d[c]
    return d

def table(df):
    st.dataframe(df, hide_index=True, use_container_width=True)

st.title('DeFi Stress Lab')
st.caption('AMM liquidity risk • Agent-based simulation • Constrained fee design')
page=st.sidebar.radio('Research workspace', ['Overview','Live simulator','Monte Carlo','Liquidity & demand','Fee optimization','Methodology'])
st.sidebar.caption('Synthetic research model · ETH / USDC · 7-day horizon')
try:
    core=load('core','paired_comparisons'); risk=load('core','risk_summary')
    evaluation=load('optimization','evaluation_summary').iloc[0]
except FileNotFoundError:
    st.error('Place app.py in the repository root alongside the results/ directory.'); st.stop()

if page=='Overview':
    cols=st.columns(4)
    cols[0].metric('Core strategy runs',f"{int(risk.n_paths.sum()):,}")
    cols[1].metric('Market regimes',core.scenario.nunique())
    cols[2].metric('Held-out LP improvement',f"{evaluation.mean_improvement*100:.2f} pp")
    cols[3].metric('Held-out volume retained',f"{evaluation.volume_retention:.2%}")
    st.subheader('Adaptive fees across market regimes')
    d=core[core.strategy.isin(['volatility','displacement'])]
    chart(px.bar(d,x='scenario',y='mean_improvement_usd',color='strategy',barmode='group',color_discrete_map=COLORS,labels={'mean_improvement_usd':'Mean improvement vs fixed (USD)','scenario':'Market regime'}))
    st.info('Adaptive fees trade LP protection against trading participation and price accuracy. The selected hybrid meets average constraints, not every regime-specific constraint.')
    st.subheader('Flash crash trade-off')
    d=pct(core[core.scenario.eq('flash_crash') & core.strategy.isin(['volatility','displacement'])],['mean_volume_retention'])
    chart(px.scatter(d,x='mean_volume_retention',y='mean_improvement_usd',color='strategy',text='strategy',color_discrete_map=COLORS,labels={'mean_volume_retention':'Volume retained (%)','mean_improvement_usd':'LP improvement (USD)'}))

elif page=='Live simulator':
    from market import MarketConfig, SCENARIOS
    from traders import TraderConfig
    from fee_strategies import FeeConfig
    from simulation import SimulationConfig, compare_strategies
    with st.form('simulation'):
        a,b,c=st.columns(3)
        scenario=a.selectbox('Market regime',SCENARIOS,index=2)
        depth=b.slider('Initial pool depth',.25,1.,1.,.05)
        eta=c.slider('Trader fee sensitivity',0,500,100,10)
        a,b,c=st.columns(3)
        alpha=a.slider('Volatility sensitivity',0.,.5,.1,.05)
        beta=b.slider('Liquidity sensitivity',0.,.02,.005,.001)
        seed=c.number_input('Random seed',min_value=0,max_value=2**32-1,value=42)
        run=st.form_submit_button('Run paired simulation',type='primary')
    if run or 'live' not in st.session_state:
        with st.spinner('Simulating market and traders...'):
            states,trades=compare_strategies(scenario=scenario,market_config=MarketConfig(seed=int(seed)),trader_config=TraderConfig(seed=(int(seed)+1)%(2**32),fee_sensitivity=eta),fee_config=replace(FeeConfig(),volatility_sensitivity=alpha,liquidity_sensitivity=beta),sim_config=SimulationConfig(liquidity_scale=depth))
            st.session_state.live=(states,trades,(scenario,depth,eta,alpha,beta,seed))
    states,trades,config=st.session_state.live
    st.caption(f'Displayed run: {config[0]} | depth {config[1]:.0%} | η {config[2]} | α {config[3]} | β {config[4]} | seed {config[5]}')
    chart(px.line(states[states.strategy.eq('fixed')],x='hour',y='market_price',title='External ETH price (USD)'))
    for col,title in [('lp_vs_hodl_usd','LP performance vs HODL (USD)'),('fee','Transaction fee (%)'),('cumulative_ordinary_volume','Ordinary volume (USD)'),('cumulative_arbitrage_profit','Arbitrage extraction (USD)'),('price_tracking_error','Price tracking error (%)')]:
        d=pct(states,[col]) if col in ['fee','price_tracking_error'] else states
        chart(px.line(d,x='hour',y=col,color='strategy',color_discrete_map=COLORS,title=title))
    final=states.groupby('strategy',sort=False).tail(1)
    table(final[['strategy','lp_value','lp_vs_hodl_usd','cumulative_ordinary_volume','cumulative_fee_revenue']].round(2))
    st.download_button('Download state data',states.to_csv(index=False),'live_states.csv','text/csv')
    st.download_button('Download trade data',trades.to_csv(index=False),'live_trades.csv','text/csv')

elif page=='Monte Carlo':
    scenario=st.selectbox('Market regime',core.scenario.unique())
    paths=load('core','path_results').query('scenario == @scenario')
    d=pct(paths,['relative_return','lp_loss'])
    chart(px.box(d,x='strategy',y='relative_return',color='strategy',color_discrete_map=COLORS,title='Terminal LP return relative to HODL (%)'))
    chart(px.histogram(d,x='lp_loss',color='strategy',barmode='overlay',opacity=.45,color_discrete_map=COLORS,title='Terminal absolute loss distribution (%)'))
    p=pct(core.query('scenario == @scenario'),['mean_improvement','ci_lower','ci_upper'])
    p['upper']=p.ci_upper-p.mean_improvement; p['lower']=p.mean_improvement-p.ci_lower
    fig=px.scatter(p,x='mean_improvement',y='strategy',error_x='upper',error_x_minus='lower',color='strategy',color_discrete_map=COLORS,title='Paired improvement vs fixed (percentage points)'); fig.add_vline(x=0,line_dash='dash'); chart(fig)
    cols=['mean_lp_return','mean_relative_return','var_95','cvar_95','relative_cvar_95','mean_max_drawdown','mean_tracking_rmse','mean_weighted_slippage']
    table(pct(risk.query('scenario == @scenario')[['strategy','n_paths']+cols],cols).round(3))
    st.caption('Risk columns in %. VaR and CVaR use terminal losses across paths. Confidence intervals are pointwise.')

elif page=='Liquidity & demand':
    folder=st.radio('Stress dimension',['liquidity','sensitivity'],horizontal=True)
    data=load(folder,'paired_comparisons'); scenario=st.selectbox('Market regime',data.scenario.unique())
    d=pct(data.query('scenario == @scenario'),['mean_improvement','mean_volume_retention']); x='liquidity_scale' if folder=='liquidity' else 'fee_sensitivity'
    if folder=='liquidity': d[x]*=100
    d=d.sort_values(x)
    chart(px.line(d,x=x,y='mean_improvement',color='strategy',markers=True,color_discrete_map=COLORS,title='Mean improvement over fixed (pp)'))
    fig=px.line(d,x=x,y='mean_volume_retention',color='strategy',markers=True,color_discrete_map=COLORS,title='Ordinary volume retained (%)'); fig.add_hline(y=80,line_dash='dash'); chart(fig)
    st.caption('Initial pool depth changes capital, not order demand. Fee sensitivity is synthetic, not empirically calibrated.')

elif page=='Fee optimization':
    grid=load('optimization','optimization_grid'); selected=load('optimization','selected_parameters').iloc[0]
    a,b,c=st.columns(3); a.metric('Selected α',f'{selected.alpha:.3f}'); b.metric('Selected β',f'{selected.beta:.3f}'); c.metric('Feasible grid points',f'{grid.feasible.sum()}/{len(grid)}')
    grid=grid.copy(); grid['status']=np.where(grid.feasible,'Feasible','Infeasible'); grid['objective_pct']=grid.objective*100
    fig=px.scatter(grid,x='alpha',y='beta',color='objective_pct',symbol='status',size=[12]*len(grid),hover_data=['volume_retention','tracking_rmse'],title='Calibration objective by parameter pair'); chart(fig)
    st.subheader('Held-out evaluation by regime')
    e=load('optimization','evaluation_paths'); g=e.groupby(['scenario','liquidity_scale'],as_index=False)[['improvement','volume_retention','tracking_rmse']].mean(); g['volume_pass']=g.volume_retention>=.8; g['tracking_pass']=g.tracking_rmse<=.006
    table(pct(g,['improvement','volume_retention','tracking_rmse']).round(3))
    st.warning('Aggregate constraints pass, but individual shallow-pool regimes do not. This is a mixture-average optimum, not a worst-case guarantee.')
    st.download_button('Download calibration grid',grid.to_csv(index=False),'optimization_grid.csv','text/csv')

else:
    st.subheader('Model and experimental assumptions')
    st.latex(r'xy=k,\quad P_{AMM}=y/x,\quad V_t=x_t S_t+y_t')
    st.latex(r'f_t=\mathrm{clip}(0.003+\alpha\hat\sigma_t+\beta D_t,0.003,0.01)')
    st.latex(r'q(f)=\exp[-\eta\max(f-0.003,0)]')
    st.markdown('''**Research design:** synthetic hourly price paths, Poisson potential arrivals, capped lognormal trade sizes, common random numbers within comparisons. Seven-day terminal VaR and CVaR are conditional on each simulated regime.\n\n**Limitations:** immediate external price observation, no gas costs, fixed potential order flow across pool depths, no endogenous liquidity withdrawals, uncalibrated trader sensitivity. Arbitrage extraction is not formal LVR. Shared seeds across regimes mean pooled environments are not mutually independent. The optimization uses a designed equally weighted stress mixture and average constraints.''')
