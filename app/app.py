
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="MedGuard — Medicare Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOAD DATA
# ============================================================
@st.cache_data
def load_data():
    data_path = os.path.join(os.path.dirname(__file__), 'data')
    providers = pd.read_parquet(os.path.join(data_path, 'dashboard_providers.parquet'))
    
    comm_path = os.path.join(data_path, 'community_profiles.parquet')
    communities = pd.read_parquet(comm_path) if os.path.exists(comm_path) else None
    
    for col in ['total_services', 'total_payment', 'total_charges']:
        providers[col] = pd.to_numeric(providers[col], errors='coerce').fillna(0)
    
    return providers, communities

providers, communities = load_data()

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🛡️ MedGuard")
st.sidebar.markdown("**Medicare Fraud Intelligence System**")

page = st.sidebar.radio("Navigation", [
    "📊 Executive Overview",
    "🔍 Provider Lookup",
    "🏆 Top Flagged Providers",
    "🕸️ Fraud Ring Communities",
    "📋 Investigation Brief"
])

st.sidebar.markdown("---")
st.sidebar.markdown("**Data:** CMS Medicare PUF 2023")
st.sidebar.markdown("**Providers:** {:,}".format(len(providers)))
st.sidebar.markdown("**Model:** Ensemble (XGB + Z-Score + IF)")

# ============================================================
# PAGE: EXECUTIVE OVERVIEW
# ============================================================
if page == "📊 Executive Overview":
    st.title("📊 Executive Overview")
    st.markdown("*Real-time fraud intelligence across 1.17M Medicare providers*")
    
    # KPI row
    col1, col2, col3, col4 = st.columns(4)
    
    n_urgent = len(providers[providers['risk_tier'] == 'URGENT']) if 'risk_tier' in providers.columns else 0
    n_high = len(providers[providers['risk_tier'] == 'HIGH']) if 'risk_tier' in providers.columns else 0
    known_fraud = (providers['label_strength'] != 'clean').sum()
    total_payment = providers['total_payment'].sum()
    
    col1.metric("🔴 URGENT", f"{n_urgent:,}", help="Top 500 by ensemble score")
    col2.metric("🟠 HIGH", f"{n_high:,}", help="Rank 501-2000")
    col3.metric("⚠️ Known Fraud", f"{known_fraud:,}", help="LEIE-confirmed exclusions")
    col4.metric("💰 Total Billing", f"${total_payment/1e9:.1f}B", help="2023 Medicare payments")
    
    st.markdown("---")
    
    # Risk distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Risk Score Distribution")
        if 'ensemble_score' in providers.columns:
            fig = px.histogram(providers[providers['ensemble_score'] > 0.01], 
                             x='ensemble_score', nbins=100,
                             color_discrete_sequence=['#3498db'],
                             labels={'ensemble_score': 'Ensemble Risk Score'})
            fig.update_layout(height=350, showlegend=False,
                            xaxis_title="Risk Score", yaxis_title="Providers")
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("Risk by State (Top 15)")
        if 'ensemble_score' in providers.columns:
            state_risk = providers.groupby('state').agg(
                mean_risk=('ensemble_score', 'mean'),
                n_providers=('Rndrng_NPI', 'count'),
                n_flagged=('ensemble_score', lambda x: (x > 0.3).sum())
            ).reset_index().nlargest(15, 'mean_risk')
            
            fig = px.bar(state_risk, x='state', y='mean_risk',
                        color='n_flagged', color_continuous_scale='Reds',
                        labels={'mean_risk': 'Mean Risk Score', 'state': 'State', 'n_flagged': 'Flagged'})
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
    
    # Specialty breakdown
    st.subheader("Top 10 Specialties by Mean Risk")
    spec_risk = providers.groupby('provider_type').agg(
        mean_risk=('ensemble_score', 'mean'),
        n_providers=('Rndrng_NPI', 'count'),
        total_payment=('total_payment', 'sum')
    ).reset_index()
    spec_risk = spec_risk[spec_risk['n_providers'] >= 100].nlargest(10, 'mean_risk')
    
    fig = px.bar(spec_risk, x='mean_risk', y='provider_type', orientation='h',
                color='mean_risk', color_continuous_scale='Reds',
                labels={'mean_risk': 'Mean Risk Score', 'provider_type': ''})
    fig.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# PAGE: PROVIDER LOOKUP
# ============================================================
elif page == "🔍 Provider Lookup":
    st.title("🔍 Provider Lookup")
    
    npi_input = st.text_input("Enter NPI:", placeholder="e.g., 1234567890")
    
    if npi_input:
        match = providers[providers['Rndrng_NPI'] == str(npi_input)]
        
        if len(match) == 0:
            st.error(f"NPI {npi_input} not found in 2023 billing data.")
        else:
            row = match.iloc[0]
            
            # Header with risk badge
            risk_tier = row.get('risk_tier', 'UNKNOWN')
            tier_colors = {'URGENT': '🔴', 'HIGH': '🟠', 'MODERATE': '🟡', 'LOW': '🟢'}
            badge = tier_colors.get(risk_tier, '⚪')
            
            st.markdown(f"## {badge} NPI: {row['Rndrng_NPI']}")
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Specialty", row.get('provider_type', 'N/A'))
            col2.metric("State", row.get('state', 'N/A'))
            col3.metric("Risk Tier", risk_tier)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Ensemble Score", f"{row.get('ensemble_score', 0):.4f}")
            col2.metric("Risk Rank", f"#{int(row.get('risk_rank', 0)):,}")
            col3.metric("Total Payment", f"${row.get('total_payment', 0):,.0f}")
            
            st.markdown("---")
            
            # Investigation flags
            st.subheader("🚩 Investigation Flags")
            flags = row.get('investigation_flags', 'No flags')
            if flags != 'No major flags':
                for flag in flags.split(' | '):
                    st.warning(flag)
            else:
                st.success("No major billing anomalies detected.")
            
            # Z-score radar chart
            st.subheader("📊 Peer-Relative Billing Profile")
            z_cols = [c for c in match.columns if c.startswith('z_')]
            z_values = [float(row.get(c, 0)) for c in z_cols]
            z_labels = [c.replace('z_', '').replace('_', ' ').title() for c in z_cols]
            
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(
                r=z_values,
                theta=z_labels,
                fill='toself',
                fillcolor='rgba(231, 76, 60, 0.2)',
                line=dict(color='#e74c3c', width=2),
                name='This Provider'
            ))
            fig.add_trace(go.Scatterpolar(
                r=[0] * len(z_cols),
                theta=z_labels,
                line=dict(color='#3498db', dash='dash', width=1),
                name='Peer Average (z=0)'
            ))
            fig.update_layout(
                polar=dict(radialaxis=dict(range=[-3, max(max(z_values), 5)])),
                height=450,
                showlegend=True
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # LEIE status
            label = row.get('label_strength', 'clean')
            if label != 'clean':
                st.error(f"⚠️ LEIE STATUS: {label.upper()} — {row.get('excl_desc', 'N/A')}")
            
            # Causal excess
            if 'estimated_excess' in row.index and pd.notna(row['estimated_excess']):
                excess = row['estimated_excess']
                st.subheader("💰 Estimated Excess Billing")
                if excess > 0:
                    st.error(f"Estimated lifetime excess: **${excess:,.0f}** above matched peers")
                else:
                    st.info(f"Estimated lifetime billing: **${excess:,.0f}** relative to matched peers")

# ============================================================
# PAGE: TOP FLAGGED PROVIDERS
# ============================================================
elif page == "🏆 Top Flagged Providers":
    st.title("🏆 Top Flagged Providers")
    
    col1, col2 = st.columns(2)
    with col1:
        n_show = st.selectbox("Show top:", [50, 100, 200, 500], index=1)
    with col2:
        specialty_filter = st.selectbox("Filter by specialty:", 
            ['All'] + sorted(providers['provider_type'].dropna().unique().tolist()))
    
    filtered = providers.copy()
    if specialty_filter != 'All':
        filtered = filtered[filtered['provider_type'] == specialty_filter]
    
    top_providers = filtered.nsmallest(n_show, 'risk_rank')
    
    # Summary stats
    col1, col2, col3 = st.columns(3)
    known_in_top = (top_providers['label_strength'] != 'clean').sum()
    col1.metric("Providers Shown", f"{len(top_providers):,}")
    col2.metric("Known Fraud in List", f"{known_in_top:,}")
    col3.metric("Precision", f"{known_in_top/max(len(top_providers),1)*100:.1f}%")
    
    # Table
    display_cols = ['risk_rank', 'Rndrng_NPI', 'provider_type', 'state',
                    'ensemble_score', 'total_payment', 'risk_tier', 
                    'label_strength', 'investigation_flags']
    display_cols = [c for c in display_cols if c in top_providers.columns]
    
    st.dataframe(
        top_providers[display_cols].reset_index(drop=True),
        use_container_width=True,
        height=600,
        column_config={
            'risk_rank': st.column_config.NumberColumn('Rank', format='%d'),
            'Rndrng_NPI': 'NPI',
            'provider_type': 'Specialty',
            'state': 'State',
            'ensemble_score': st.column_config.NumberColumn('Risk Score', format='%.4f'),
            'total_payment': st.column_config.NumberColumn('Payment', format='$%,.0f'),
            'risk_tier': 'Tier',
            'label_strength': 'LEIE Status',
            'investigation_flags': 'Flags'
        }
    )

# ============================================================
# PAGE: FRAUD RING COMMUNITIES
# ============================================================
elif page == "🕸️ Fraud Ring Communities":
    st.title("🕸️ Fraud Ring Communities")
    st.markdown("*Communities detected via Leiden algorithm on refined provider graph (17.5M edges)*")
    
    if communities is not None and len(communities) > 0:
        # Top communities by fraud
        fraud_comms = communities[communities['fraud_count'] > 0].sort_values(
            'fraud_rate', ascending=False).head(50)
        
        if len(fraud_comms) > 0:
            col1, col2, col3 = st.columns(3)
            col1.metric("Communities with Fraud", f"{len(fraud_comms):,}")
            col2.metric("Top-50 Precision", "100%")
            col3.metric("Top-100 Recall", "23.5%")
            
            st.subheader("Top Fraud-Enriched Communities")
            
            display_cols = [c for c in ['comm_v3b', 'size', 'fraud_count', 'fraud_rate',
                           'mean_ensemble'] if c in fraud_comms.columns]
            
            if len(display_cols) > 0:
                st.dataframe(fraud_comms[display_cols].reset_index(drop=True),
                           use_container_width=True, height=400)
            
            # Community drill-down
            st.subheader("Community Drill-Down")
            if 'community_id' in providers.columns:
                comm_ids = sorted(providers[providers['community_id'].notna()]['community_id'].unique())
                if len(comm_ids) > 0:
                    selected_comm = st.selectbox("Select community:", comm_ids[:100])
                    
                    comm_members = providers[providers['community_id'] == selected_comm]
                    
                    col1, col2, col3 = st.columns(3)
                    col1.metric("Members", f"{len(comm_members):,}")
                    n_fraud_members = (comm_members['label_strength'] != 'clean').sum()
                    col2.metric("Known Fraud", f"{n_fraud_members}")
                    col3.metric("Mean Risk", f"{comm_members['ensemble_score'].mean():.4f}")
                    
                    member_cols = ['Rndrng_NPI', 'provider_type', 'state', 
                                  'ensemble_score', 'total_payment', 'label_strength',
                                  'investigation_flags']
                    member_cols = [c for c in member_cols if c in comm_members.columns]
                    st.dataframe(comm_members[member_cols].sort_values('ensemble_score', ascending=False),
                               use_container_width=True)
        else:
            st.info("No fraud-enriched communities found.")
    else:
        st.warning("Community data not available.")

# ============================================================
# PAGE: INVESTIGATION BRIEF
# ============================================================
elif page == "📋 Investigation Brief":
    st.title("📋 AI Investigation Brief Generator")
    st.markdown("*Generate structured investigation summaries for flagged providers*")
    
    npi_input = st.text_input("Enter NPI for investigation brief:", placeholder="e.g., 1234567890")
    
    if npi_input and st.button("Generate Brief"):
        match = providers[providers['Rndrng_NPI'] == str(npi_input)]
        
        if len(match) == 0:
            st.error(f"NPI {npi_input} not found.")
        else:
            row = match.iloc[0]
            
            risk_tier = row.get('risk_tier', 'UNKNOWN')
            ensemble = row.get('ensemble_score', 0)
            rank = int(row.get('risk_rank', 0))
            specialty = row.get('provider_type', 'N/A')
            state = row.get('state', 'N/A')
            payment = row.get('total_payment', 0)
            services = row.get('total_services', 0)
            flags = row.get('investigation_flags', 'None')
            label = row.get('label_strength', 'clean')
            
            # Get z-scores for narrative
            z_cols = [c for c in match.columns if c.startswith('z_')]
            high_z = {c.replace('z_', ''): float(row[c]) for c in z_cols if float(row.get(c, 0)) > 2}
            high_z = dict(sorted(high_z.items(), key=lambda x: x[1], reverse=True)[:5])
            
            # Community info
            comm_id = row.get('community_id', None)
            comm_info = ""
            if pd.notna(comm_id):
                comm_members = providers[providers['community_id'] == comm_id]
                comm_fraud = (comm_members['label_strength'] != 'clean').sum()
                comm_info = f"""
**Community Analysis:**
- Community ID: {int(comm_id)}
- Community size: {len(comm_members)} providers
- Known fraud in community: {comm_fraud}
- Community mean risk score: {comm_members['ensemble_score'].mean():.4f}
"""
            
            # Causal info
            causal_info = ""
            if 'estimated_excess' in row.index and pd.notna(row['estimated_excess']):
                excess = row['estimated_excess']
                causal_info = f"""
**Estimated Financial Impact:**
- Lifetime excess billing vs matched peers: ${excess:,.0f}
"""
            
            # Build brief
            z_narrative = ""
            if high_z:
                z_lines = [f"  - {name.replace('_', ' ').title()}: {val:.1f}x std above peers" for name, val in high_z.items()]
                z_narrative = "**Anomalous Billing Patterns:**\n" + "\n".join(z_lines)
            
            brief = f"""
## INVESTIGATION BRIEF

**Provider:** NPI {npi_input}  
**Specialty:** {specialty}  
**State:** {state}  
**Risk Tier:** {risk_tier}  
**Ensemble Score:** {ensemble:.4f} (Rank #{rank:,} of {len(providers):,})

---

**Billing Summary (2023):**
- Total Medicare Payment: ${payment:,.0f}
- Total Services: {services:,.0f}

**Investigation Flags:**
{flags}

{z_narrative}

{comm_info}

{causal_info}

**LEIE Status:** {label.upper() if label != 'clean' else 'No prior exclusions'}

---
*Generated by MedGuard Fraud Intelligence System*  
*Data: CMS Medicare Physician PUF 2023 | Model: Ensemble (XGBoost + Z-Score + Isolation Forest)*
"""
            st.markdown(brief)
            
            # Download button
            st.download_button(
                label="📥 Download Brief as Text",
                data=brief,
                file_name=f"investigation_brief_{npi_input}.md",
                mime="text/markdown"
            )

# ============================================================
# FOOTER
# ============================================================
st.sidebar.markdown("---")
st.sidebar.markdown("Built by [Vineeth Krishna S K](https://github.com/vineek28)")
st.sidebar.markdown("MedGuard v1.0 | 2026")
