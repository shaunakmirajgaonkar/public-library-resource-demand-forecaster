from pathlib import Path
import pandas as pd, numpy as np, plotly.express as px
import streamlit as st

BASE=Path(__file__).parent; DEFAULT=BASE/'data'/'synthetic_library_demand_registry.csv'
REQ=['record_id','library_branch','observation_date','study_space_demand','study_space_capacity','internet_session_demand','internet_capacity','book_checkout_demand','digital_device_demand','digital_device_capacity','community_program_demand','program_capacity','visitor_count','new_member_count','event_attendance','staff_availability_score','opening_hours_score','collection_relevance_score','network_quality_score','review_status']

st.set_page_config(page_title='LibraryPulse Local',page_icon='📚',layout='wide')
st.markdown('''<style>
.stApp{background:#f6f8fb;color:#172033}.block-container{max-width:1450px;padding-top:1.4rem}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid #e2e8f0}[data-testid="stSidebar"] *{color:#172033!important}
.hero{background:linear-gradient(135deg,#fff,#eef6ff,#edf9f4);border:1px solid #dbe5ef;border-radius:22px;padding:28px 32px;margin-bottom:22px;box-shadow:0 8px 28px #1c2d460f}.hero h1{color:#172033;margin:.2rem 0}.hero p{color:#526174;max-width:1050px}.eyebrow{color:#3178c6;font-size:.75rem;font-weight:800;letter-spacing:.12em}.kpi{background:#fff;border:1px solid #e1e7ee;border-radius:16px;padding:16px;min-height:105px;box-shadow:0 5px 18px #1c2d460a}.kl{color:#68778a;font-size:.75rem;font-weight:700;text-transform:uppercase}.kv{color:#172033;font-size:1.75rem;font-weight:800;margin-top:5px}.kn{color:#718096;font-size:.76rem}.section{background:#fff;border:1px solid #e1e7ee;border-radius:18px;padding:20px;margin:16px 0}.small{color:#64748b;font-size:.84rem}.badge{display:inline-block;background:#eef4ff;color:#2868aa;border-radius:999px;padding:5px 10px;margin-right:5px;font-size:.75rem;font-weight:700}
</style>''',unsafe_allow_html=True)

def score(df):
    miss=[c for c in REQ if c not in df.columns]
    if miss: raise ValueError('Missing columns: '+', '.join(miss))
    d=df.copy(); nums=[c for c in REQ if c not in ['record_id','library_branch','observation_date','review_status']]
    d['observation_date']=pd.to_datetime(d.observation_date,errors='coerce')
    for c in nums:d[c]=pd.to_numeric(d[c],errors='coerce')
    if d[nums].isna().any().any() or d.observation_date.isna().any(): raise ValueError('Invalid numeric or date values found.')
    d['space_pressure']=(d.study_space_demand/d.study_space_capacity.clip(lower=1)).clip(0,2)/2*100
    d['internet_pressure']=(d.internet_session_demand/d.internet_capacity.clip(lower=1)).clip(0,2)/2*100
    d['device_pressure']=(d.digital_device_demand/d.digital_device_capacity.clip(lower=1)).clip(0,2)/2*100
    d['program_pressure']=(d.community_program_demand/d.program_capacity.clip(lower=1)).clip(0,2)/2*100
    d['resource_pressure']=d[['space_pressure','internet_pressure','device_pressure','program_pressure']].mean(axis=1)
    visitor_signal=d.visitor_count.rank(pct=True)*100
    d['demand_score']=(d.resource_pressure*.7+(d.collection_relevance_score*.1+d.network_quality_score*.07+d.staff_availability_score*.06+d.opening_hours_score*.04+visitor_signal*.03)).clip(0,100).round(1)
    trend=d.groupby('library_branch').demand_score.transform(lambda s:s.diff().fillna(0).clip(-15,15)*.8)
    d['forecast_index']=(d.demand_score+trend).clip(0,100).round(1)
    d['priority']=pd.cut(d.forecast_index,[-1,30,55,75,101],labels=['Lower Priority','Watch','High Demand','Critical Planning'])
    d['explanation']=d.apply(lambda r:f"Resource pressure {r.resource_pressure:.0f}/100; study {r.space_pressure:.0f}/100; internet {r.internet_pressure:.0f}/100; devices {r.device_pressure:.0f}/100; programs {r.program_pressure:.0f}/100.",axis=1)
    return d

with st.sidebar:
    st.markdown('## 📚 LibraryPulse'); st.caption('LOCAL-FIRST RESOURCE PLANNING'); st.divider()
    up=st.file_uploader('Upload authorized library CSV',type='csv'); st.caption('200MB per file • processed locally')
    view=st.radio('Workspace',['Overview','Demand Signals','Branch Planner','Data Lab'])
    st.divider(); st.caption('Synthetic or authorized records only. Forecasts are planning estimates.')
try:
    raw=pd.read_csv(up) if up else pd.read_csv(DEFAULT); df=score(raw)
except Exception as e: st.error(f'CSV validation failed: {e}'); st.stop()

st.markdown('''<div class="hero"><div class="eyebrow">100% LOCAL • NO EXTERNAL APIS • EXPLAINABLE • HUMAN REVIEW</div><h1>📚 LibraryPulse Local</h1><p><b>Public Library Resource-Demand Forecaster</b> — assess planning pressure for study spaces, internet access, books, digital devices and community programs using locally supplied records.</p><span class="badge">Planning intelligence</span><span class="badge">Local CSV analytics</span><span class="badge">Explainable rules</span></div>''',unsafe_allow_html=True)

branches=sorted(df.library_branch.unique()); selected=st.sidebar.selectbox('Branch filter',['All branches']+branches); w=df if selected=='All branches' else df[df.library_branch==selected]
c1,c2,c3,c4,c5=st.columns(5)
vals=[('Records',f'{len(w):,}','local observations'),('Avg demand',f'{w.demand_score.mean():.1f}','0–100'),('High/Critical',f'{(w.forecast_index>=75).sum():,}','planning priority'),('Branches',f'{w.library_branch.nunique():,}','covered'),('Avg visitors',f'{w.visitor_count.mean():.0f}','per record')]
for c,(a,b,n) in zip([c1,c2,c3,c4,c5],vals): c.markdown(f'<div class="kpi"><div class="kl">{a}</div><div class="kv">{b}</div><div class="kn">{n}</div></div>',unsafe_allow_html=True)

if view=='Overview':
    a,b=st.columns([1.4,1]); summary=w.groupby('library_branch',as_index=False).agg(demand_score=('demand_score','mean'),forecast_index=('forecast_index','mean'),visitors=('visitor_count','mean')).sort_values('forecast_index',ascending=False)
    with a:
        fig=px.bar(summary,x='library_branch',y='forecast_index',title='Average planning-demand index by branch',range_y=[0,100]); fig.update_layout(template='plotly_white',height=380); st.plotly_chart(fig,use_container_width=True)
    with b:
        q=w.priority.value_counts().reindex(['Lower Priority','Watch','High Demand','Critical Planning']).fillna(0).reset_index(); q.columns=['priority','count']; fig=px.pie(q,names='priority',values='count',hole=.58,title='Planning priority mix'); fig.update_layout(template='plotly_white',height=380); st.plotly_chart(fig,use_container_width=True)
    r=pd.DataFrame({'Resource':['Study spaces','Internet','Digital devices','Community programs'],'Pressure':[w.space_pressure.mean(),w.internet_pressure.mean(),w.device_pressure.mean(),w.program_pressure.mean()]})
    fig=px.bar(r,x='Resource',y='Pressure',text='Pressure',range_y=[0,100],title='Resource pressure comparison'); fig.update_traces(texttemplate='%{text:.0f}',textposition='outside'); fig.update_layout(template='plotly_white'); st.plotly_chart(fig,use_container_width=True)
elif view=='Demand Signals':
    ts=w.groupby('observation_date',as_index=False).forecast_index.mean(); fig=px.line(ts,x='observation_date',y='forecast_index',markers=True,title='Planning-demand trend'); fig.update_layout(template='plotly_white',height=390,yaxis_range=[0,100]); st.plotly_chart(fig,use_container_width=True)
    a,b=st.columns(2)
    with a:
        fig=px.scatter(w,x='visitor_count',y='demand_score',size='study_space_demand',color='library_branch',hover_data=['record_id','priority'],title='Visitors vs demand score'); fig.update_layout(template='plotly_white'); st.plotly_chart(fig,use_container_width=True)
    with b:
        cols=['study_space_demand','internet_session_demand','book_checkout_demand','digital_device_demand','community_program_demand','visitor_count','demand_score']; fig=px.imshow(w[cols].corr(),text_auto='.2f',aspect='auto',title='Local demand-signal correlation'); fig.update_layout(template='plotly_white'); st.plotly_chart(fig,use_container_width=True)
elif view=='Branch Planner':
    s=w.groupby('library_branch',as_index=False).agg(records=('record_id','count'),demand_score=('demand_score','mean'),forecast_index=('forecast_index','mean'),study_pressure=('space_pressure','mean'),internet_pressure=('internet_pressure','mean'),device_pressure=('device_pressure','mean'),program_pressure=('program_pressure','mean')).sort_values('forecast_index',ascending=False)
    st.dataframe(s,use_container_width=True,hide_index=True); st.download_button('Download branch planning CSV',s.to_csv(index=False).encode(),'library_branch_planning.csv','text/csv')
    for _,r in s.head(5).iterrows(): st.info(f"**{r.library_branch}** — index {r.forecast_index:.1f}/100 • study {r.study_pressure:.0f} • internet {r.internet_pressure:.0f} • devices {r.device_pressure:.0f} • programs {r.program_pressure:.0f}")
else:
    st.success(f'Registry ready: {len(df)} records • {df.library_branch.nunique()} branches'); st.dataframe(df[['record_id','library_branch','observation_date','demand_score','forecast_index','priority','explanation']].sort_values('forecast_index',ascending=False),use_container_width=True,hide_index=True); st.download_button('Download scored registry CSV',df.to_csv(index=False).encode(),'librarypulse_scored_registry.csv','text/csv')

st.markdown('<div class="section"><b>Responsible use:</b><div class="small">LibraryPulse Local is planning decision support. It does not guarantee demand forecasts, determine staffing automatically, or replace library managers and authorized planning teams.</div></div>',unsafe_allow_html=True)
