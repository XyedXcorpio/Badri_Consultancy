import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# ─── PAGE CONFIG ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="BADRI Motor Analytics",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── BADRI BRAND COLORS ──────────────────────────────────────────────────────
BADRI_BLUE   = "#1B3A6B"
BADRI_LIGHT  = "#2E6DB4"
BADRI_ACCENT = "#F4A300"
BADRI_RED    = "#C0392B"
BADRI_GREEN  = "#27AE60"
BADRI_GRAY   = "#F0F2F6"

# ─── GLOBAL CSS ──────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {BADRI_BLUE} 0%, #142d56 100%);
    }}
    [data-testid="stSidebar"] * {{ color: white !important; }}
    [data-testid="stSidebar"] .stSelectbox label {{ color: #cce0ff !important; }}

    /* Metric cards */
    .metric-card {{
        background: white;
        border-radius: 10px;
        padding: 18px 22px;
        border-left: 5px solid {BADRI_LIGHT};
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        margin-bottom: 10px;
    }}
    .metric-card.red   {{ border-left-color: {BADRI_RED}; }}
    .metric-card.green {{ border-left-color: {BADRI_GREEN}; }}
    .metric-card.gold  {{ border-left-color: {BADRI_ACCENT}; }}
    .metric-label {{ font-size: 12px; color: #666; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
    .metric-value {{ font-size: 28px; font-weight: 700; color: {BADRI_BLUE}; margin-top: 4px; }}
    .metric-delta {{ font-size: 12px; color: #888; margin-top: 2px; }}

    /* Section headers */
    .section-header {{
        background: linear-gradient(90deg, {BADRI_BLUE}, {BADRI_LIGHT});
        color: white;
        padding: 10px 18px;
        border-radius: 6px;
        font-size: 16px;
        font-weight: 700;
        margin: 16px 0 10px 0;
    }}

    /* Top banner */
    .top-banner {{
        background: linear-gradient(90deg, {BADRI_BLUE} 0%, {BADRI_LIGHT} 100%);
        color: white;
        padding: 16px 24px;
        border-radius: 10px;
        margin-bottom: 20px;
    }}
    .top-banner h2 {{ margin: 0; font-size: 22px; }}
    .top-banner p  {{ margin: 4px 0 0 0; font-size: 13px; opacity: 0.85; }}

    /* Alert boxes */
    .alert-red   {{ background:#fdf0ef; border-left:4px solid {BADRI_RED};   padding:10px 14px; border-radius:4px; margin:6px 0; }}
    .alert-green {{ background:#edf9f0; border-left:4px solid {BADRI_GREEN}; padding:10px 14px; border-radius:4px; margin:6px 0; }}
    .alert-gold  {{ background:#fdf8ec; border-left:4px solid {BADRI_ACCENT};padding:10px 14px; border-radius:4px; margin:6px 0; }}

    /* Hide Streamlit branding */
    #MainMenu, footer {{ visibility: hidden; }}
    .stDeployButton {{ display: none; }}
</style>
""", unsafe_allow_html=True)


# ─── DATA LOADING ─────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    premium = pd.read_csv("Premium_Comp_Retail_2024.csv", encoding='latin1')
    claims_raw = pd.read_csv("Claims_Comp_Retail_2024.csv", encoding='latin1')

    # Aggregate claims to policy level
    claims_agg = claims_raw.groupby('UID').agg(
        total_claims_paid=('sum(Gross_Claims_Paid)', 'sum'),
        claim_events=('UID', 'count'),
        avg_claim_severity=('sum(Gross_Claims_Paid)', 'mean')
    ).reset_index()

    df = premium.merge(claims_agg, on='UID', how='left')
    df['total_claims_paid'] = df['total_claims_paid'].fillna(0)
    df['claim_events']      = df['claim_events'].fillna(0).astype(int)
    df['avg_claim_severity']= df['avg_claim_severity'].fillna(0)

    # Derived fields
    df['Loss_Ratio']       = np.where(df['Sum(Gross_Premium)'] > 0,
                                       df['total_claims_paid'] / df['Sum(Gross_Premium)'], 0)
    df['Has_Claim']        = (df['total_claims_paid'] > 0).astype(int)
    df['Pure_Premium']     = df['total_claims_paid']
    df['Severity']         = np.where(df['Has_Claim'] == 1, df['total_claims_paid'], np.nan)

    # Clean NCD
    df['NCD_Numeric'] = df['NCD%_Map'].replace({
        '0': 0, '0%-10%': 5, '10%-15%': 12, '15%-20%': 17,
        '20%-25%': 22, '25%-30%': 27, '30%-35%': 32,
        '35%-40%': 37, '40%-50%': 45, '50%-60%': 55
    })
    df['NCD_Numeric'] = pd.to_numeric(df['NCD_Numeric'], errors='coerce').fillna(0)

    # Clean vehicle age (clamp outliers)
    df['Vehicle_Age_Clean'] = df['Vehicle_Age'].clip(0, 20)

    # Age bands
    df['Age_Band'] = pd.cut(df['Age'], bins=[0,25,35,45,55,100],
                             labels=['<25','25-34','35-44','45-54','55+'], right=False)

    # SUM_INSURED bands
    df['SI_Band'] = pd.cut(df['SUM_INSURED'], bins=[0,30000,60000,100000,200000,float('inf')],
                            labels=['<30K','30-60K','60-100K','100-200K','200K+'])

    return df, claims_raw


df, claims_raw = load_data()

# ─── SIDEBAR NAVIGATION ──────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 10px 0 20px 0;'>
        <div style='font-size:28px;'>🚗</div>
        <div style='font-size:18px; font-weight:800; letter-spacing:1px;'>BADRI</div>
        <div style='font-size:11px; opacity:0.75; margin-top:2px;'>Motor Analytics Suite</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("📌 Navigation", [
        "🏠 Executive Dashboard",
        "📊 Portfolio Analysis",
        "📉 Claims Analytics",
        "💰 Pricing Insights",
        "🤖 Predictive Models",
        "⚠️ Risk Segmentation",
    ])

    st.markdown("---")
    st.markdown("<div style='font-size:12px;opacity:0.7;'>KSA Motor Comprehensive<br>Retail Portfolio · 2024</div>", unsafe_allow_html=True)

    # Global filters
    st.markdown("### 🔎 Filters")
    regions     = ["All"] + sorted(df['Region_Map'].dropna().unique().tolist())
    sel_region  = st.selectbox("Region", regions)
    body_types  = ["All"] + sorted(df['Body_Type_Map'].dropna().unique().tolist())
    sel_body    = st.selectbox("Vehicle Type", body_types)
    repair_opts = ["All"] + sorted(df['Repair_Map'].dropna().unique().tolist())
    sel_repair  = st.selectbox("Repair Type", repair_opts)

# ─── APPLY FILTERS ────────────────────────────────────────────────────────────
fdf = df.copy()
if sel_region != "All": fdf = fdf[fdf['Region_Map'] == sel_region]
if sel_body   != "All": fdf = fdf[fdf['Body_Type_Map'] == sel_body]
if sel_repair != "All": fdf = fdf[fdf['Repair_Map'] == sel_repair]


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – EXECUTIVE DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════
if "Executive" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>🏠 Executive Dashboard</h2>
        <p>Motor Comprehensive (Retail) — KSA Portfolio Overview</p>
    </div>""", unsafe_allow_html=True)

    # KPI ROW
    total_policies = len(fdf)
    total_premium  = fdf['Sum(Gross_Premium)'].sum()
    total_claims   = fdf['total_claims_paid'].sum()
    loss_ratio     = total_claims / total_premium * 100 if total_premium > 0 else 0
    claim_freq     = fdf['Has_Claim'].mean() * 100
    avg_premium    = fdf['Sum(Gross_Premium)'].mean()
    avg_severity   = fdf.loc[fdf['Has_Claim']==1, 'total_claims_paid'].mean()
    combined_ratio = loss_ratio + 25  # assumed 25% expense ratio

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Total Policies</div>
            <div class='metric-value'>{total_policies:,}</div>
            <div class='metric-delta'>Motor Comprehensive Retail</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card gold'>
            <div class='metric-label'>Gross Written Premium</div>
            <div class='metric-value'>SAR {total_premium/1e6:.2f}M</div>
            <div class='metric-delta'>Avg SAR {avg_premium:,.0f} / policy</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        lr_color = "red" if loss_ratio > 80 else ("gold" if loss_ratio > 60 else "green")
        st.markdown(f"""<div class='metric-card {lr_color}'>
            <div class='metric-label'>Loss Ratio</div>
            <div class='metric-value'>{loss_ratio:.1f}%</div>
            <div class='metric-delta'>Total Claims SAR {total_claims/1e6:.2f}M</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        cr_color = "red" if combined_ratio > 100 else "green"
        st.markdown(f"""<div class='metric-card {cr_color}'>
            <div class='metric-label'>Combined Ratio (Est.)</div>
            <div class='metric-value'>{combined_ratio:.1f}%</div>
            <div class='metric-delta'>+25% expense loading assumed</div>
        </div>""", unsafe_allow_html=True)

    c5, c6, c7, c8 = st.columns(4)
    with c5:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Claim Frequency</div>
            <div class='metric-value'>{claim_freq:.1f}%</div>
            <div class='metric-delta'>Policies with ≥1 claim</div>
        </div>""", unsafe_allow_html=True)
    with c6:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Avg Claim Severity</div>
            <div class='metric-value'>SAR {avg_severity:,.0f}</div>
            <div class='metric-delta'>Per claim event</div>
        </div>""", unsafe_allow_html=True)
    with c7:
        agency_pct = (fdf['Repair_Map'] == 'Agency').mean() * 100
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Agency Repair %</div>
            <div class='metric-value'>{agency_pct:.1f}%</div>
            <div class='metric-delta'>vs Non-Agency repair</div>
        </div>""", unsafe_allow_html=True)
    with c8:
        renewal_pct = (fdf['NEW_OR_RENEW'] == 'Renew').mean() * 100
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Renewal Rate</div>
            <div class='metric-value'>{renewal_pct:.1f}%</div>
            <div class='metric-delta'>Renew vs New business</div>
        </div>""", unsafe_allow_html=True)

    # CHARTS
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        st.markdown("<div class='section-header'>📍 Portfolio Split by Region</div>", unsafe_allow_html=True)
        reg = fdf.groupby('Region_Map').agg(
            Premium=('Sum(Gross_Premium)', 'sum'),
            Claims=('total_claims_paid', 'sum'),
            Policies=('UID', 'count')
        ).reset_index()
        reg['LR'] = reg['Claims'] / reg['Premium'] * 100
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(name='Premium', x=reg['Region_Map'], y=reg['Premium'],
                              marker_color=BADRI_LIGHT, opacity=0.9))
        fig.add_trace(go.Bar(name='Claims', x=reg['Region_Map'], y=reg['Claims'],
                              marker_color=BADRI_ACCENT, opacity=0.9))
        fig.add_trace(go.Scatter(name='Loss Ratio %', x=reg['Region_Map'], y=reg['LR'],
                                  mode='markers+lines', marker=dict(color=BADRI_RED, size=10),
                                  line=dict(color=BADRI_RED, dash='dot')), secondary_y=True)
        fig.update_layout(barmode='group', height=320, margin=dict(t=20,b=20),
                           legend=dict(orientation='h', y=-0.2),
                           plot_bgcolor='white', paper_bgcolor='white')
        fig.update_yaxes(title_text="SAR", secondary_y=False)
        fig.update_yaxes(title_text="Loss Ratio %", secondary_y=True)
        st.plotly_chart(fig, width='stretch')

    with col_right:
        st.markdown("<div class='section-header'>🚙 Premium by Vehicle Type</div>", unsafe_allow_html=True)
        body = fdf.groupby('Body_Type_Map')['Sum(Gross_Premium)'].sum().reset_index()
        body.columns = ['Vehicle Type', 'Premium']
        body = body.sort_values('Premium', ascending=False)
        fig2 = px.pie(body, names='Vehicle Type', values='Premium',
                       color_discrete_sequence=[BADRI_BLUE, BADRI_LIGHT, BADRI_ACCENT,
                                                '#5DA8E0','#A8CFF0','#F7C97A','#E07B7B'])
        fig2.update_traces(textinfo='percent+label', hole=0.4)
        fig2.update_layout(height=320, margin=dict(t=20,b=20,l=0,r=0),
                            showlegend=False, plot_bgcolor='white', paper_bgcolor='white')
        st.plotly_chart(fig2, width='stretch')

    # Bottom row
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.markdown("<div class='section-header'>🏭 Top 10 Makes — Premium vs Loss Ratio</div>", unsafe_allow_html=True)
        makes = fdf.groupby('Adjusted Make').agg(
            Premium=('Sum(Gross_Premium)', 'sum'),
            Claims=('total_claims_paid', 'sum'),
            Count=('UID', 'count')
        ).reset_index()
        makes['LR'] = makes['Claims'] / makes['Premium'] * 100
        top10 = makes.nlargest(10, 'Premium')
        fig3 = go.Figure()
        fig3.add_trace(go.Bar(name='Premium', x=top10['Adjusted Make'], y=top10['Premium'],
                               marker_color=BADRI_BLUE, opacity=0.85))
        fig3.add_trace(go.Scatter(name='Loss Ratio %', x=top10['Adjusted Make'], y=top10['LR'],
                                   mode='markers+lines', marker=dict(color=BADRI_RED, size=8),
                                   yaxis='y2'))
        fig3.update_layout(yaxis2=dict(overlaying='y', side='right', title='LR %'),
                            yaxis=dict(title='Premium SAR'),
                            height=300, margin=dict(t=20,b=60),
                            xaxis_tickangle=-30, barmode='group',
                            plot_bgcolor='white', paper_bgcolor='white',
                            legend=dict(orientation='h', y=-0.35))
        st.plotly_chart(fig3, width='stretch')

    with col_b2:
        st.markdown("<div class='section-header'>📅 Monthly New Business Trend</div>", unsafe_allow_html=True)
        fdf2 = fdf.copy()
        fdf2['Policy_Effective_Date'] = pd.to_datetime(fdf2['Policy_Effective_Date'], errors='coerce', dayfirst=True)
        monthly = fdf2.dropna(subset=['Policy_Effective_Date'])
        monthly = monthly.groupby(monthly['Policy_Effective_Date'].dt.to_period('M')).agg(
            Policies=('UID','count'), Premium=('Sum(Gross_Premium)','sum')
        ).reset_index()
        monthly['Month'] = monthly['Policy_Effective_Date'].astype(str)
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=monthly['Month'], y=monthly['Policies'],
                                   mode='lines+markers', name='Policies',
                                   line=dict(color=BADRI_LIGHT, width=2),
                                   marker=dict(size=5)))
        fig4.update_layout(height=300, margin=dict(t=20,b=60),
                            xaxis_tickangle=-30,
                            plot_bgcolor='white', paper_bgcolor='white',
                            yaxis_title='Policy Count')
        st.plotly_chart(fig4, width='stretch')

    # Alerts
    st.markdown("<div class='section-header'>🔔 Portfolio Alerts</div>", unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    high_lr_segs = fdf.groupby('Body_Type_Map').apply(
        lambda x: x['total_claims_paid'].sum() / x['Sum(Gross_Premium)'].sum() * 100 if x['Sum(Gross_Premium)'].sum() > 0 else 0
    )
    worst_seg = high_lr_segs.idxmax()
    worst_lr  = high_lr_segs.max()
    with a1:
        color = "red" if worst_lr > 80 else "gold"
        st.markdown(f"""<div class='alert-{color}'>
        ⚠️ <b>Highest Loss Ratio Segment:</b> {worst_seg} at <b>{worst_lr:.0f}%</b> — review pricing
        </div>""", unsafe_allow_html=True)
    with a2:
        high_age_lr = fdf[fdf['Vehicle_Age_Clean'] >= 10]['total_claims_paid'].sum() / \
                      fdf[fdf['Vehicle_Age_Clean'] >= 10]['Sum(Gross_Premium)'].sum() * 100
        color = "red" if high_age_lr > 90 else "gold"
        st.markdown(f"""<div class='alert-{color}'>
        🚗 <b>Vehicles ≥10 Years Old:</b> Loss ratio <b>{high_age_lr:.0f}%</b> — consider age loading
        </div>""", unsafe_allow_html=True)
    with a3:
        agency_lr = fdf[fdf['Repair_Map']=='Agency']['total_claims_paid'].sum() / \
                    fdf[fdf['Repair_Map']=='Agency']['Sum(Gross_Premium)'].sum() * 100
        nonag_lr  = fdf[fdf['Repair_Map']=='Non-Agency']['total_claims_paid'].sum() / \
                    fdf[fdf['Repair_Map']=='Non-Agency']['Sum(Gross_Premium)'].sum() * 100
        diff = agency_lr - nonag_lr
        st.markdown(f"""<div class='alert-gold'>
        🔧 <b>Agency vs Non-Agency:</b> LR spread of <b>{diff:.0f}pp</b> ({agency_lr:.0f}% vs {nonag_lr:.0f}%)
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – PORTFOLIO ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Portfolio" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>📊 Portfolio Analysis</h2>
        <p>Deep-dive into premium distribution, NCD, vehicle profile, and policyholder demographics</p>
    </div>""", unsafe_allow_html=True)

    t1, t2, t3 = st.tabs(["👤 Demographics", "🚗 Vehicle Profile", "📋 Policy Characteristics"])

    with t1:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='section-header'>Age Distribution of Policyholders</div>", unsafe_allow_html=True)
            age_data = fdf[fdf['Age'] > 0]
            fig = px.histogram(age_data, x='Age', nbins=30, color_discrete_sequence=[BADRI_LIGHT])
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), xaxis_title='Driver Age', yaxis_title='Count')
            st.plotly_chart(fig, width='stretch')

        with c2:
            st.markdown("<div class='section-header'>Gender Split</div>", unsafe_allow_html=True)
            gender = fdf['GENDER'].value_counts().reset_index()
            gender.columns = ['Gender', 'Count']
            fig = px.pie(gender, names='Gender', values='Count',
                          color_discrete_sequence=[BADRI_BLUE, BADRI_ACCENT, BADRI_LIGHT])
            fig.update_traces(textinfo='percent+label', hole=0.35)
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), showlegend=False)
            st.plotly_chart(fig, width='stretch')

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("<div class='section-header'>Nationality Distribution</div>", unsafe_allow_html=True)
            nat = fdf['Nationality_Map'].value_counts().head(8).reset_index()
            nat.columns = ['Nationality', 'Count']
            fig = px.bar(nat, x='Count', y='Nationality', orientation='h',
                          color='Count', color_continuous_scale=['#2E6DB4','#1B3A6B'])
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

        with c4:
            st.markdown("<div class='section-header'>Loss Ratio by Age Band</div>", unsafe_allow_html=True)
            ab = fdf[fdf['Age'] > 0].groupby('Age_Band', observed=True).apply(
                lambda x: x['total_claims_paid'].sum() / x['Sum(Gross_Premium)'].sum() * 100
                if x['Sum(Gross_Premium)'].sum() > 0 else 0
            ).reset_index()
            ab.columns = ['Age Band', 'LR']
            fig = px.bar(ab, x='Age Band', y='LR',
                          color='LR', color_continuous_scale=['#27AE60','#F4A300','#C0392B'],
                          text=ab['LR'].apply(lambda x: f'{x:.0f}%'))
            fig.update_traces(textposition='outside')
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), showlegend=False, coloraxis_showscale=False,
                               yaxis_title='Loss Ratio %')
            st.plotly_chart(fig, width='stretch')

    with t2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='section-header'>Vehicle Age Distribution</div>", unsafe_allow_html=True)
            va = fdf[fdf['Vehicle_Age_Clean'] <= 20]['Vehicle_Age_Clean'].value_counts().sort_index().reset_index()
            va.columns = ['Vehicle Age (Yrs)', 'Count']
            fig = px.bar(va, x='Vehicle Age (Yrs)', y='Count',
                          color='Count', color_continuous_scale=['#5DA8E0','#1B3A6B'])
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

        with c2:
            st.markdown("<div class='section-header'>Sum Insured Distribution</div>", unsafe_allow_html=True)
            fig = px.histogram(fdf[fdf['SUM_INSURED']<300000], x='SUM_INSURED', nbins=40,
                                color_discrete_sequence=[BADRI_ACCENT])
            fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), xaxis_title='Sum Insured (SAR)', yaxis_title='Count')
            st.plotly_chart(fig, width='stretch')

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("<div class='section-header'>Loss Ratio by Vehicle Age</div>", unsafe_allow_html=True)
            fdf_va = fdf.copy()
            fdf_va['VA_Group'] = pd.cut(fdf_va['Vehicle_Age_Clean'],
                                          bins=[0,1,3,5,8,12,21],
                                          labels=['0-1yr','1-3yr','3-5yr','5-8yr','8-12yr','12+yr'])
            lr_va = fdf_va.groupby('VA_Group', observed=True).apply(
                lambda x: x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100
                if x['Sum(Gross_Premium)'].sum()>0 else 0
            ).reset_index()
            lr_va.columns = ['Vehicle Age Group', 'LR']
            fig = px.line(lr_va, x='Vehicle Age Group', y='LR', markers=True,
                           color_discrete_sequence=[BADRI_RED])
            fig.add_hline(y=100, line_dash='dash', line_color='gray')
            fig.update_layout(height=280, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=20), yaxis_title='Loss Ratio %')
            st.plotly_chart(fig, width='stretch')

        with c4:
            st.markdown("<div class='section-header'>Manufacturer Heatmap (Top 10 × Region)</div>", unsafe_allow_html=True)
            top_makes = fdf['Adjusted Make'].value_counts().head(10).index
            heat = fdf[fdf['Adjusted Make'].isin(top_makes)].groupby(
                ['Adjusted Make', 'Region_Map']
            )['Sum(Gross_Premium)'].sum().unstack(fill_value=0)
            fig = px.imshow(heat, color_continuous_scale='Blues', text_auto=True,
                             aspect='auto')
            fig.update_layout(height=300, margin=dict(t=10,b=20),
                               coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

    with t3:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='section-header'>NCD Distribution</div>", unsafe_allow_html=True)
            ncd = fdf['NCD%_Map'].value_counts().reset_index()
            ncd.columns = ['NCD Level', 'Count']
            fig = px.bar(ncd, x='NCD Level', y='Count',
                          color='Count', color_continuous_scale=['#A8CFF0','#1B3A6B'])
            fig.update_layout(height=280, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=60), xaxis_tickangle=-30,
                               showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')

        with c2:
            st.markdown("<div class='section-header'>Loss Ratio by NCD Level</div>", unsafe_allow_html=True)
            lr_ncd = fdf.groupby('NCD%_Map').apply(
                lambda x: x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100
                if x['Sum(Gross_Premium)'].sum()>0 else 0
            ).reset_index()
            lr_ncd.columns = ['NCD Level', 'LR']
            fig = px.bar(lr_ncd, x='NCD Level', y='LR',
                          color='LR', color_continuous_scale=['#27AE60','#F4A300','#C0392B'],
                          text=lr_ncd['LR'].apply(lambda x: f'{x:.0f}%'))
            fig.update_traces(textposition='outside')
            fig.update_layout(height=280, plot_bgcolor='white', paper_bgcolor='white',
                               margin=dict(t=10,b=60), xaxis_tickangle=-30,
                               showlegend=False, coloraxis_showscale=False,
                               yaxis_title='Loss Ratio %')
            st.plotly_chart(fig, width='stretch')

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("<div class='section-header'>Agency vs Non-Agency Split</div>", unsafe_allow_html=True)
            repair = fdf.groupby('Repair_Map').agg(
                Policies=('UID','count'),
                Premium=('Sum(Gross_Premium)','sum'),
                Claims=('total_claims_paid','sum')
            ).reset_index()
            repair['LR'] = repair['Claims']/repair['Premium']*100
            fig = go.Figure()
            fig.add_trace(go.Bar(x=repair['Repair_Map'], y=repair['Premium'],
                                  name='Premium', marker_color=BADRI_LIGHT))
            fig.add_trace(go.Bar(x=repair['Repair_Map'], y=repair['Claims'],
                                  name='Claims', marker_color=BADRI_ACCENT))
            fig.update_layout(barmode='group', height=280, plot_bgcolor='white',
                               paper_bgcolor='white', margin=dict(t=10,b=20),
                               legend=dict(orientation='h', y=-0.3))
            st.plotly_chart(fig, width='stretch')

        with c4:
            st.markdown("<div class='section-header'>New vs Renewal Business</div>", unsafe_allow_html=True)
            nr = fdf.groupby('NEW_OR_RENEW').agg(
                Policies=('UID','count'),
                Premium=('Sum(Gross_Premium)','sum'),
                Claims=('total_claims_paid','sum')
            ).reset_index()
            nr['LR'] = nr['Claims']/nr['Premium']*100
            fig = go.Figure()
            for i, row in nr.iterrows():
                fig.add_trace(go.Bar(x=[row['NEW_OR_RENEW']], y=[row['LR']],
                                      name=row['NEW_OR_RENEW'],
                                      text=[f"{row['LR']:.0f}%"],
                                      textposition='outside'))
            fig.update_layout(showlegend=False, height=280, plot_bgcolor='white',
                               paper_bgcolor='white', margin=dict(t=10,b=20),
                               yaxis_title='Loss Ratio %')
            st.plotly_chart(fig, width='stretch')


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – CLAIMS ANALYTICS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Claims" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>📉 Claims Analytics</h2>
        <p>Frequency, severity, loss triangles, and claim pattern analysis</p>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    claimed = fdf[fdf['Has_Claim']==1]
    with c1:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Total Claimed Policies</div>
            <div class='metric-value'>{len(claimed):,}</div>
            <div class='metric-delta'>out of {len(fdf):,}</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card red'>
            <div class='metric-label'>Total Claims Paid</div>
            <div class='metric-value'>SAR {claimed['total_claims_paid'].sum()/1e6:.2f}M</div>
            <div class='metric-delta'>Across all events</div></div>""", unsafe_allow_html=True)
    with c3:
        sev = claimed['total_claims_paid'].mean()
        st.markdown(f"""<div class='metric-card gold'>
            <div class='metric-label'>Mean Severity</div>
            <div class='metric-value'>SAR {sev:,.0f}</div>
            <div class='metric-delta'>Median: SAR {claimed['total_claims_paid'].median():,.0f}</div></div>""", unsafe_allow_html=True)
    with c4:
        large_claims = (claimed['total_claims_paid'] > 30000).sum()
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Large Claims (>30K)</div>
            <div class='metric-value'>{large_claims}</div>
            <div class='metric-delta'>{large_claims/len(claimed)*100:.1f}% of all claims</div></div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Claim Severity Distribution</div>", unsafe_allow_html=True)
        sev_data = claimed[claimed['total_claims_paid'] < 100000]
        fig = px.histogram(sev_data, x='total_claims_paid', nbins=40,
                            color_discrete_sequence=[BADRI_RED], opacity=0.8)
        fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=10,b=20), xaxis_title='Claim Amount (SAR)', yaxis_title='Count')
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.markdown("<div class='section-header'>Monthly Claims Trend</div>", unsafe_allow_html=True)
        claims_raw2 = claims_raw.copy()
        claims_raw2['Loss_Date'] = pd.to_datetime(claims_raw2['Loss_Date'], errors='coerce', dayfirst=True)
        monthly_claims = claims_raw2.dropna(subset=['Loss_Date']).groupby(
            claims_raw2.dropna(subset=['Loss_Date'])['Loss_Date'].dt.to_period('M')
        ).agg(Count=('UID','count'), Amount=('sum(Gross_Claims_Paid)','sum')).reset_index()
        monthly_claims['Month'] = monthly_claims['Loss_Date'].astype(str)
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Bar(name='Claim Count', x=monthly_claims['Month'],
                              y=monthly_claims['Count'], marker_color=BADRI_ACCENT, opacity=0.8))
        fig.add_trace(go.Scatter(name='Amount (SAR)', x=monthly_claims['Month'],
                                  y=monthly_claims['Amount'], mode='lines+markers',
                                  line=dict(color=BADRI_RED)), secondary_y=True)
        fig.update_layout(height=300, margin=dict(t=10,b=60), xaxis_tickangle=-30,
                           plot_bgcolor='white', paper_bgcolor='white',
                           legend=dict(orientation='h', y=-0.4))
        st.plotly_chart(fig, width='stretch')

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("<div class='section-header'>Claim Frequency by Vehicle Type</div>", unsafe_allow_html=True)
        freq_bt = fdf.groupby('Body_Type_Map').agg(
            Total=('UID','count'), Claimed=('Has_Claim','sum')
        ).reset_index()
        freq_bt['Frequency'] = freq_bt['Claimed'] / freq_bt['Total'] * 100
        fig = px.bar(freq_bt.sort_values('Frequency', ascending=True),
                      x='Frequency', y='Body_Type_Map', orientation='h',
                      color='Frequency', color_continuous_scale=['#A8CFF0','#C0392B'],
                      text=freq_bt.sort_values('Frequency', ascending=True)['Frequency'].apply(lambda x: f'{x:.1f}%'))
        fig.update_traces(textposition='outside')
        fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=10,b=20,r=60), showlegend=False,
                           coloraxis_showscale=False, xaxis_title='Claim Frequency %')
        st.plotly_chart(fig, width='stretch')

    with col4:
        st.markdown("<div class='section-header'>Average Severity by Manufacturer (Top 10)</div>", unsafe_allow_html=True)
        top_makes = fdf['Adjusted Make'].value_counts().head(10).index
        sev_make = fdf[fdf['Adjusted Make'].isin(top_makes) & (fdf['Has_Claim']==1)].groupby(
            'Adjusted Make'
        )['total_claims_paid'].mean().reset_index()
        sev_make.columns = ['Make', 'Avg Severity']
        sev_make = sev_make.sort_values('Avg Severity', ascending=True)
        fig = px.bar(sev_make, x='Avg Severity', y='Make', orientation='h',
                      color='Avg Severity', color_continuous_scale=['#A8CFF0','#1B3A6B'],
                      text=sev_make['Avg Severity'].apply(lambda x: f'SAR {x:,.0f}'))
        fig.update_traces(textposition='outside')
        fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=10,b=20,r=100), showlegend=False,
                           coloraxis_showscale=False, xaxis_title='Avg Claim (SAR)')
        st.plotly_chart(fig, width='stretch')

    # Loss triangle (development pattern)
    st.markdown("<div class='section-header'>📐 Claims Development Pattern (Incurred by Year × Month Lag)</div>", unsafe_allow_html=True)
    claims_raw2['Year'] = claims_raw2['Loss_Date'].dt.year
    claims_raw2['Month_of_Year'] = claims_raw2['Loss_Date'].dt.month
    triangle = claims_raw2.dropna(subset=['Loss_Date']).groupby(['Year','Month_of_Year'])[
        'sum(Gross_Claims_Paid)'
    ].sum().unstack(fill_value=0)
    triangle = triangle.loc[triangle.index.isin([2019,2020,2021,2022,2023])]
    if not triangle.empty:
        cumulative = triangle.cumsum(axis=1)
        fig = px.imshow(cumulative.round(0), text_auto=True, aspect='auto',
                         color_continuous_scale='Blues',
                         labels=dict(x='Month', y='Loss Year', color='Cumulative Claims'))
        fig.update_layout(height=300, margin=dict(t=10,b=20), coloraxis_showscale=True)
        st.plotly_chart(fig, width='stretch')


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – PRICING INSIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Pricing" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>💰 Pricing Insights</h2>
        <p>Rate adequacy analysis, relativities, premium benchmarks, and pricing recommendations</p>
    </div>""", unsafe_allow_html=True)

    # Rate adequacy
    overall_lr = fdf['total_claims_paid'].sum() / fdf['Sum(Gross_Premium)'].sum() * 100
    target_lr = st.slider("Set Target Loss Ratio (%)", 50, 90, 65)
    adequacy = (overall_lr / target_lr - 1) * 100

    col1, col2, col3 = st.columns(3)
    with col1:
        color = "red" if adequacy > 10 else ("green" if adequacy < -5 else "gold")
        st.markdown(f"""<div class='metric-card {color}'>
            <div class='metric-label'>Overall Rate Adequacy</div>
            <div class='metric-value'>{adequacy:+.1f}%</div>
            <div class='metric-delta'>{"Under-priced" if adequacy>0 else "Adequate/Over-priced"}</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        required_increase = max(0, (overall_lr - target_lr) / target_lr * 100)
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Required Rate Change</div>
            <div class='metric-value'>{required_increase:+.1f}%</div>
            <div class='metric-delta'>To achieve {target_lr}% target LR</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        pure_prem = fdf['total_claims_paid'].sum() / len(fdf)
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Indicated Pure Premium</div>
            <div class='metric-value'>SAR {pure_prem:,.0f}</div>
            <div class='metric-delta'>Avg across all segments</div>
        </div>""", unsafe_allow_html=True)

    col4, col5 = st.columns(2)
    with col4:
        st.markdown("<div class='section-header'>Rate Adequacy by Region</div>", unsafe_allow_html=True)
        reg_adeq = fdf.groupby('Region_Map').apply(
            lambda x: {
                'Current LR': x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100 if x['Sum(Gross_Premium)'].sum()>0 else 0,
                'Required Change %': max(0,(x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100 - target_lr) / target_lr * 100) if x['Sum(Gross_Premium)'].sum()>0 else 0
            }
        ).apply(pd.Series).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Current LR %', x=reg_adeq['Region_Map'], y=reg_adeq['Current LR'],
                              marker_color=BADRI_LIGHT))
        fig.add_hline(y=target_lr, line_dash='dash', line_color=BADRI_RED,
                       annotation_text=f'Target {target_lr}%')
        fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=20,b=20), yaxis_title='Loss Ratio %')
        st.plotly_chart(fig, width='stretch')

    with col5:
        st.markdown("<div class='section-header'>Indicated Rate Change by Vehicle Type</div>", unsafe_allow_html=True)
        bt_adeq = fdf.groupby('Body_Type_Map').apply(
            lambda x: (x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100 - target_lr)/target_lr*100
            if x['Sum(Gross_Premium)'].sum()>0 else 0
        ).reset_index()
        bt_adeq.columns = ['Vehicle Type', 'Rate Change %']
        colors = [BADRI_RED if v>0 else BADRI_GREEN for v in bt_adeq['Rate Change %']]
        fig = go.Figure(go.Bar(x=bt_adeq['Vehicle Type'], y=bt_adeq['Rate Change %'],
                                marker_color=colors,
                                text=[f'{v:+.0f}%' for v in bt_adeq['Rate Change %']],
                                textposition='outside'))
        fig.add_hline(y=0, line_color='gray')
        fig.update_layout(height=300, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=20,b=60), xaxis_tickangle=-30,
                           yaxis_title='Required Rate Change %')
        st.plotly_chart(fig, width='stretch')

    # Relativities
    st.markdown("<div class='section-header'>📊 Risk Relativities by Rating Factor</div>", unsafe_allow_html=True)

    def calc_relativities(df, col, base_val=None):
        seg = df.groupby(col).apply(
            lambda x: x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()
            if x['Sum(Gross_Premium)'].sum()>0 else 0
        ).reset_index()
        seg.columns = [col, 'Pure_Loss_Rate']
        baseline = seg['Pure_Loss_Rate'].mean() if base_val is None else \
                   seg[seg[col]==base_val]['Pure_Loss_Rate'].values[0]
        seg['Relativity'] = seg['Pure_Loss_Rate'] / baseline if baseline > 0 else 1
        return seg

    r1, r2, r3 = st.columns(3)
    with r1:
        rel = calc_relativities(fdf, 'Repair_Map')
        fig = px.bar(rel, x='Repair_Map', y='Relativity',
                      color='Relativity', color_continuous_scale=['#27AE60','#C0392B'],
                      text=rel['Relativity'].apply(lambda x: f'{x:.2f}'),
                      title='Repair Type Relativity')
        fig.add_hline(y=1.0, line_dash='dot', line_color='gray')
        fig.update_traces(textposition='outside')
        fig.update_layout(height=250, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=30,b=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with r2:
        rel = calc_relativities(fdf, 'Region_Map')
        fig = px.bar(rel, x='Region_Map', y='Relativity',
                      color='Relativity', color_continuous_scale=['#27AE60','#C0392B'],
                      text=rel['Relativity'].apply(lambda x: f'{x:.2f}'),
                      title='Region Relativity')
        fig.add_hline(y=1.0, line_dash='dot', line_color='gray')
        fig.update_traces(textposition='outside')
        fig.update_layout(height=250, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=30,b=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with r3:
        rel = calc_relativities(fdf, 'NEW_OR_RENEW')
        fig = px.bar(rel, x='NEW_OR_RENEW', y='Relativity',
                      color='Relativity', color_continuous_scale=['#27AE60','#C0392B'],
                      text=rel['Relativity'].apply(lambda x: f'{x:.2f}'),
                      title='New vs Renew Relativity')
        fig.add_hline(y=1.0, line_dash='dot', line_color='gray')
        fig.update_traces(textposition='outside')
        fig.update_layout(height=250, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=30,b=10), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    # Premium Adequacy Table
    st.markdown("<div class='section-header'>🔍 Pricing Matrix: Loss Ratio by Make × Region (Top 8 Makes)</div>", unsafe_allow_html=True)
    top8 = fdf['Adjusted Make'].value_counts().head(8).index
    matrix = fdf[fdf['Adjusted Make'].isin(top8)].groupby(['Adjusted Make','Region_Map']).apply(
        lambda x: x['total_claims_paid'].sum()/x['Sum(Gross_Premium)'].sum()*100
        if x['Sum(Gross_Premium)'].sum()>0 else np.nan
    ).unstack()
    fig = px.imshow(matrix.round(1), text_auto=True, aspect='auto',
                     color_continuous_scale=['#27AE60','#F4A300','#C0392B'],
                     zmin=0, zmax=120,
                     labels=dict(color='Loss Ratio %'))
    fig.update_layout(height=350, margin=dict(t=10,b=20))
    st.plotly_chart(fig, width='stretch')


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – PREDICTIVE MODELS
# ═══════════════════════════════════════════════════════════════════════════════
elif "Predictive" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>🤖 Predictive Models</h2>
        <p>ML-powered claim frequency, severity prediction, and pure premium calculator</p>
    </div>""", unsafe_allow_html=True)

    @st.cache_data
    def train_models(df):
        feat_cols = ['Age','Vehicle_Age_Clean','NCD_Numeric','SUM_INSURED','EXCESS_AMT',
                     'Body_Type_Map','Region_Map','Repair_Map','NEW_OR_RENEW',
                     'Adjusted Make','Nationality_Map','GENDER']
        df_model = df[feat_cols + ['Has_Claim','total_claims_paid']].dropna()

        # Encode categoricals
        le_dict = {}
        for col in ['Body_Type_Map','Region_Map','Repair_Map','NEW_OR_RENEW',
                    'Adjusted Make','Nationality_Map','GENDER']:
            le = LabelEncoder()
            df_model[col] = le.fit_transform(df_model[col].astype(str))
            le_dict[col] = le

        X = df_model[feat_cols]
        y_freq  = df_model['Has_Claim']
        y_sev   = df_model.loc[df_model['Has_Claim']==1, 'total_claims_paid']
        X_sev   = X.loc[df_model['Has_Claim']==1]

        X_tr, X_te, yf_tr, yf_te = train_test_split(X, y_freq, test_size=0.2, random_state=42)
        clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=-1)
        clf.fit(X_tr, yf_tr)
        freq_auc = roc_auc_score(yf_te, clf.predict_proba(X_te)[:,1])

        Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(X_sev, y_sev, test_size=0.2, random_state=42)
        reg = GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42)
        reg.fit(Xs_tr, ys_tr)
        sev_mae = mean_absolute_error(ys_te, reg.predict(Xs_te))

        importances = pd.DataFrame({'Feature': feat_cols, 'Importance': clf.feature_importances_})
        importances = importances.sort_values('Importance', ascending=False)

        return clf, reg, le_dict, freq_auc, sev_mae, importances, feat_cols

    with st.spinner("Training ML models on portfolio data..."):
        clf, reg, le_dict, freq_auc, sev_mae, importances, feat_cols = train_models(df)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""<div class='metric-card green'>
            <div class='metric-label'>Frequency Model AUC</div>
            <div class='metric-value'>{freq_auc:.3f}</div>
            <div class='metric-delta'>Random Forest Classifier</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='metric-card'>
            <div class='metric-label'>Severity Model MAE</div>
            <div class='metric-value'>SAR {sev_mae:,.0f}</div>
            <div class='metric-delta'>Gradient Boosting Regressor</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class='metric-card gold'>
            <div class='metric-label'>Model Type</div>
            <div class='metric-value'>GLM-Style</div>
            <div class='metric-delta'>Frequency × Severity approach</div></div>""", unsafe_allow_html=True)

    col1, col2 = st.columns([1.2, 1])

    with col1:
        st.markdown("<div class='section-header'>Feature Importance — Claim Frequency Model</div>", unsafe_allow_html=True)
        fig = px.bar(importances, x='Importance', y='Feature', orientation='h',
                      color='Importance', color_continuous_scale=['#A8CFF0','#1B3A6B'])
        fig.update_layout(height=350, plot_bgcolor='white', paper_bgcolor='white',
                           margin=dict(t=10,b=20), showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, width='stretch')

    with col2:
        st.markdown("<div class='section-header'>🎯 Pure Premium Calculator</div>", unsafe_allow_html=True)
        st.markdown("*Estimate expected claims cost for a new policy*")

        pp_age     = st.slider("Driver Age", 18, 70, 35)
        pp_vage    = st.slider("Vehicle Age (years)", 0, 15, 3)
        pp_si      = st.number_input("Sum Insured (SAR)", 10000, 500000, 80000, step=5000)
        pp_ncd     = st.selectbox("NCD Level", [0, 5, 12, 17, 22, 27, 32, 37, 45, 55])
        pp_repair  = st.selectbox("Repair Type", ['Agency','Non-Agency'])
        pp_region  = st.selectbox("Region", ['Eastern','Western','Central','NF'])
        pp_body    = st.selectbox("Vehicle Type", ['1. Sedans','2. 4x4','3. Pickups',
                                                    '7. Light Commercial','8. Heavy Commercial'])

        if st.button("📊 Calculate Pure Premium", width='stretch'):
            row = {
                'Age': pp_age, 'Vehicle_Age_Clean': pp_vage, 'NCD_Numeric': pp_ncd,
                'SUM_INSURED': pp_si, 'EXCESS_AMT': 1000,
                'Body_Type_Map': pp_body, 'Region_Map': pp_region,
                'Repair_Map': pp_repair, 'NEW_OR_RENEW': 'Renew',
                'Adjusted Make': 'Toyota', 'Nationality_Map': 'Arab',
                'GENDER': 'Male'
            }
            row_df = pd.DataFrame([row])
            for col_name in ['Body_Type_Map','Region_Map','Repair_Map','NEW_OR_RENEW',
                              'Adjusted Make','Nationality_Map','GENDER']:
                if col_name in le_dict:
                    le = le_dict[col_name]
                    val = str(row_df[col_name].iloc[0])
                    if val in le.classes_:
                        row_df[col_name] = le.transform([val])[0]
                    else:
                        row_df[col_name] = 0
            freq_prob = clf.predict_proba(row_df[feat_cols])[0][1]
            sev_pred  = reg.predict(row_df[feat_cols])[0]
            pure_prem = freq_prob * sev_pred
            st.markdown(f"""
            <div style='background:#edf9f0;padding:14px;border-radius:8px;border-left:4px solid #27AE60;margin-top:10px;'>
                <b>Predicted Claim Probability:</b> {freq_prob*100:.1f}%<br>
                <b>Expected Severity (if claim):</b> SAR {sev_pred:,.0f}<br>
                <hr style='margin:8px 0;'>
                <b style='font-size:18px;color:#1B3A6B;'>Pure Premium: SAR {pure_prem:,.0f}</b><br>
                <small>Add ~35% expense loading → <b>Indicated Premium: SAR {pure_prem*1.35:,.0f}</b></small>
            </div>""", unsafe_allow_html=True)

    # Partial dependence insights
    st.markdown("<div class='section-header'>📈 Predicted Risk by Vehicle Age (Partial View)</div>", unsafe_allow_html=True)
    va_range = np.arange(0, 16)
    base_row = {
        'Age': 35, 'NCD_Numeric': 22, 'SUM_INSURED': 80000, 'EXCESS_AMT': 1000,
        'Body_Type_Map': 0, 'Region_Map': 1, 'Repair_Map': 0,
        'NEW_OR_RENEW': 1, 'Adjusted Make': 5, 'Nationality_Map': 1, 'GENDER': 1
    }
    pdp_rows = []
    for va in va_range:
        r = base_row.copy(); r['Vehicle_Age_Clean'] = va
        pdp_rows.append(r)
    pdp_df = pd.DataFrame(pdp_rows)
    probs = clf.predict_proba(pdp_df[feat_cols])[:,1]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=va_range, y=probs*100, mode='lines+markers',
                              line=dict(color=BADRI_RED, width=2),
                              marker=dict(size=6),
                              name='Claim Probability %'))
    fig.update_layout(height=250, plot_bgcolor='white', paper_bgcolor='white',
                       margin=dict(t=10,b=20), xaxis_title='Vehicle Age (Years)',
                       yaxis_title='Predicted Claim Probability (%)')
    st.plotly_chart(fig, width='stretch')


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 – RISK SEGMENTATION
# ═══════════════════════════════════════════════════════════════════════════════
elif "Risk" in page:
    st.markdown("""
    <div class='top-banner'>
        <h2>⚠️ Risk Segmentation</h2>
        <p>Identify high-risk segments, problem portfolios, and underwriting action areas</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("<div class='section-header'>🔴 High-Risk Segment Identification</div>", unsafe_allow_html=True)
    lr_threshold = st.slider("Flag segments with Loss Ratio above:", 60, 120, 80)

    def segment_summary(df, dims):
        grp = df.groupby(dims).agg(
            Policies=('UID','count'),
            Premium=('Sum(Gross_Premium)','sum'),
            Claims=('total_claims_paid','sum'),
            Frequency=('Has_Claim','mean'),
            Avg_Severity=('Severity','mean')
        ).reset_index()
        grp['Loss_Ratio'] = grp['Claims'] / grp['Premium'] * 100
        grp['Avg_Severity'] = grp['Avg_Severity'].fillna(0)
        grp = grp[grp['Policies'] >= 30]  # min credibility
        return grp.sort_values('Loss_Ratio', ascending=False)

    tab1, tab2, tab3 = st.tabs(["By Vehicle + Region", "By Make + Repair", "By NCD + Vehicle Age"])

    with tab1:
        segs = segment_summary(fdf, ['Body_Type_Map','Region_Map'])
        segs['Risk_Flag'] = segs['Loss_Ratio'].apply(
            lambda x: '🔴 HIGH RISK' if x > lr_threshold else ('🟡 MONITOR' if x > lr_threshold*0.8 else '🟢 OK')
        )
        st.dataframe(
            segs[['Body_Type_Map','Region_Map','Policies','Premium','Claims',
                   'Loss_Ratio','Frequency','Risk_Flag']].rename(columns={
                'Body_Type_Map':'Vehicle Type','Region_Map':'Region',
                'Loss_Ratio':'LR %','Frequency':'Claim Freq'
            }).style.format({
                'Premium':'SAR {:,.0f}','Claims':'SAR {:,.0f}',
                'LR %':'{:.1f}%','Claim Freq':'{:.1%}'
            }).background_gradient(subset=['LR %'], cmap='RdYlGn_r'),
            width='stretch', height=350
        )

    with tab2:
        top_makes = fdf['Adjusted Make'].value_counts().head(8).index
        segs2 = segment_summary(fdf[fdf['Adjusted Make'].isin(top_makes)], ['Adjusted Make','Repair_Map'])
        segs2['Risk_Flag'] = segs2['Loss_Ratio'].apply(
            lambda x: '🔴 HIGH RISK' if x > lr_threshold else ('🟡 MONITOR' if x > lr_threshold*0.8 else '🟢 OK')
        )
        st.dataframe(
            segs2[['Adjusted Make','Repair_Map','Policies','Premium','Claims',
                    'Loss_Ratio','Frequency','Risk_Flag']].rename(columns={
                'Loss_Ratio':'LR %','Frequency':'Claim Freq','Repair_Map':'Repair'
            }).style.format({
                'Premium':'SAR {:,.0f}','Claims':'SAR {:,.0f}',
                'LR %':'{:.1f}%','Claim Freq':'{:.1%}'
            }).background_gradient(subset=['LR %'], cmap='RdYlGn_r'),
            width='stretch', height=350
        )

    with tab3:
        fdf_seg = fdf.copy()
        fdf_seg['NCD_Group'] = pd.cut(fdf_seg['NCD_Numeric'],
                                       bins=[-1,0,15,30,60],
                                       labels=['No NCD','0-15%','15-30%','30%+'])
        fdf_seg['VA_Group2'] = pd.cut(fdf_seg['Vehicle_Age_Clean'],
                                       bins=[-1,2,5,10,21],
                                       labels=['0-2yr','2-5yr','5-10yr','10+yr'])
        segs3 = segment_summary(fdf_seg, ['NCD_Group','VA_Group2'])
        segs3['Risk_Flag'] = segs3['Loss_Ratio'].apply(
            lambda x: '🔴 HIGH RISK' if x > lr_threshold else ('🟡 MONITOR' if x > lr_threshold*0.8 else '🟢 OK')
        )
        st.dataframe(
            segs3[['NCD_Group','VA_Group2','Policies','Premium','Claims',
                    'Loss_Ratio','Frequency','Risk_Flag']].rename(columns={
                'NCD_Group':'NCD Level','VA_Group2':'Vehicle Age',
                'Loss_Ratio':'LR %','Frequency':'Claim Freq'
            }).style.format({
                'Premium':'SAR {:,.0f}','Claims':'SAR {:,.0f}',
                'LR %':'{:.1f}%','Claim Freq':'{:.1%}'
            }).background_gradient(subset=['LR %'], cmap='RdYlGn_r'),
            width='stretch', height=350
        )

    # Bubble chart
    st.markdown("<div class='section-header'>📊 Risk Map: Frequency vs Severity (Bubble = Premium Volume)</div>", unsafe_allow_html=True)
    top_makes = fdf['Adjusted Make'].value_counts().head(12).index
    bubble = fdf[fdf['Adjusted Make'].isin(top_makes)].groupby('Adjusted Make').agg(
        Premium=('Sum(Gross_Premium)', 'sum'),
        Frequency=('Has_Claim', 'mean'),
        Avg_Severity=('Severity', 'mean')
    ).reset_index().dropna()
    bubble['Avg_Severity'] = bubble['Avg_Severity'].fillna(0)
    fig = px.scatter(bubble, x='Frequency', y='Avg_Severity',
                      size='Premium', color='Premium',
                      text='Adjusted Make',
                      color_continuous_scale=['#A8CFF0','#1B3A6B'],
                      size_max=60,
                      labels={'Frequency':'Claim Frequency','Avg_Severity':'Avg Severity (SAR)'})
    fig.update_traces(textposition='top center')
    # Add quadrant lines
    med_freq = bubble['Frequency'].median()
    med_sev  = bubble['Avg_Severity'].median()
    fig.add_vline(x=med_freq, line_dash='dot', line_color='gray')
    fig.add_hline(y=med_sev,  line_dash='dot', line_color='gray')
    fig.add_annotation(x=bubble['Frequency'].max()*0.9, y=bubble['Avg_Severity'].max()*0.95,
                        text="⚠️ High Risk", showarrow=False, font=dict(color='red', size=12))
    fig.add_annotation(x=bubble['Frequency'].min()*1.2, y=bubble['Avg_Severity'].min()*1.5,
                        text="✅ Low Risk", showarrow=False, font=dict(color='green', size=12))
    fig.update_layout(height=400, plot_bgcolor='white', paper_bgcolor='white',
                       margin=dict(t=10,b=20), coloraxis_showscale=False)
    st.plotly_chart(fig, width='stretch')

    # Underwriting recommendations
    st.markdown("<div class='section-header'>📋 Actuarial Recommendations</div>", unsafe_allow_html=True)
    recs = [
        ("🔴 Rate Increase", "Agency repair segments show significantly higher severity. Recommend 15-20% surcharge on agency repair policies."),
        ("🟡 Monitor", f"Vehicles aged 10+ years have elevated loss ratios. Consider age-based loading above {lr_threshold}%."),
        ("🟢 Opportunity", "New business with NCD > 30% shows strong profitability. Consider competitive pricing to grow this segment."),
        ("🔴 Underwriting", "Review commercial vehicle coverage — light/heavy commercial shows frequency well above private motor average."),
    ]
    for emoji_title, msg in recs:
        color = "red" if "🔴" in emoji_title else ("gold" if "🟡" in emoji_title else "green")
        st.markdown(f"""<div class='alert-{color}'><b>{emoji_title}</b> — {msg}</div>""", unsafe_allow_html=True)