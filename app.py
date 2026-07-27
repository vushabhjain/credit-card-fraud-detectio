import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Credit Card Fraud Engine",
    page_icon="💳",
    layout="wide"
)

# Custom CSS for styling (Light Theme Intact)
st.markdown("""
    <style>
    /* Metric Card Styling */
    .metric-card {
        background-color: #ffffff;
        padding: 16px;
        border-radius: 10px;
        border: 1px solid #e9ecef;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.04);
        text-align: center;
    }
    .metric-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        color: #6c757d;
        font-weight: 700;
        letter-spacing: 0.5px;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        margin-top: 4px;
    }
    /* Reasoning Box */
    .reason-box {
        background-color: #ffffff;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
    }
    </style>
""", unsafe_allow_html=True)

st.title("💳 Real-Time Credit Card Fraud & Risk Engine")
st.caption("AI-Powered Transaction Risk Assessment & Explainability Dashboard")

# --- LOAD ARTIFACTS ---
@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load("fraud_model.pkl")
        scaler = joblib.load("scaler.pkl")
        features = joblib.load("feature_names.pkl")
        explainer = shap.TreeExplainer(model)
        return model, scaler, features, explainer
    except Exception as e:
        st.error(f"Error loading model files: {e}. Please run `train_model.py` first!")
        return None, None, None, None

model, scaler, feature_names, explainer = load_artifacts()

if model is not None:
    # --- SIDEBAR: TRANSACTION INPUT FORM ---
    st.sidebar.header("🕹️ Simulate Transaction")

    # --- QUICK SCENARIO PRESETS ---
    preset = st.sidebar.selectbox(
        "⚡ Quick Scenario Presets",
        ["Custom Settings", "🚨 High Risk (Fraud Attempt)", "⚠️ Suspicious (Needs OTP)", "✅ Normal Purchase"]
    )

    # Set default values based on selected preset
    if preset == "🚨 High Risk (Fraud Attempt)":
        def_home, def_last, def_ratio = 280.0, 120.0, 12.5
        def_repeat, def_chip, def_pin, def_online = 0.0, 0.0, 0.0, 1.0
    elif preset == "⚠️ Suspicious (Needs OTP)":
        def_home, def_last, def_ratio = 65.0, 15.0, 3.8
        def_repeat, def_chip, def_pin, def_online = 1.0, 0.0, 0.0, 1.0
    elif preset == "✅ Normal Purchase":
        def_home, def_last, def_ratio = 8.0, 0.5, 1.1
        def_repeat, def_chip, def_pin, def_online = 1.0, 1.0, 1.0, 0.0
    else:
        def_home, def_last, def_ratio = 15.0, 2.0, 1.2
        def_repeat, def_chip, def_pin, def_online = 1.0, 1.0, 1.0, 0.0

    # Grouped Inputs into Expanders for Clean UI
    with st.sidebar.expander("📍 Location & Distance", expanded=True):
        distance_from_home = st.slider("Distance from Home (miles)", 0.0, 500.0, float(def_home))
        distance_from_last_transaction = st.slider("Distance from Last Order (miles)", 0.0, 500.0, float(def_last))

    with st.sidebar.expander("💰 Spend Multiplier", expanded=True):
        ratio_to_median_purchase_price = st.slider("Ratio to Median Purchase Price", 0.1, 20.0, float(def_ratio))

    with st.sidebar.expander("🔐 Security & Channel", expanded=True):
        repeat_retailer = st.radio("Is Repeat Retailer?", [1.0, 0.0], index=0 if def_repeat == 1.0 else 1, format_func=lambda x: "Yes" if x == 1.0 else "No")
        used_chip = st.radio("Used Chip?", [1.0, 0.0], index=0 if def_chip == 1.0 else 1, format_func=lambda x: "Yes" if x == 1.0 else "No")
        used_pin_number = st.radio("Used PIN Number?", [1.0, 0.0], index=0 if def_pin == 1.0 else 1, format_func=lambda x: "Yes" if x == 1.0 else "No")
        online_order = st.radio("Is Online Order?", [1.0, 0.0], index=0 if def_online == 1.0 else 1, format_func=lambda x: "Yes" if x == 1.0 else "No")

    # Build Feature Vector
    input_dict = {
        'distance_from_home': distance_from_home,
        'distance_from_last_transaction': distance_from_last_transaction,
        'ratio_to_median_purchase_price': ratio_to_median_purchase_price,
        'repeat_retailer': repeat_retailer,
        'used_chip': used_chip,
        'used_pin_number': used_pin_number,
        'online_order': online_order
    }
    
    input_df = pd.DataFrame([input_dict])
    input_scaled = scaler.transform(input_df)

    # Inference
    fraud_prob = model.predict_proba(input_scaled)[0][1]
    risk_score = round(fraud_prob * 100, 1)

    # --- TOP KPI SUMMARY CARDS ---
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid {'#e74c3c' if risk_score > 70 else '#f1c40f' if risk_score > 30 else '#2ecc71'};">
                <div class="metric-title">Fraud Risk Probability</div>
                <div class="metric-value" style="color: {'#e74c3c' if risk_score > 70 else '#f1c40f' if risk_score > 30 else '#2ecc71'};">{risk_score}%</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi2:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid #007bff;">
                <div class="metric-title">Price Ratio Multiplier</div>
                <div class="metric-value" style="color: #007bff;">{ratio_to_median_purchase_price:.1f}x</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi3:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid #6f42c1;">
                <div class="metric-title">Home Distance</div>
                <div class="metric-value" style="color: #6f42c1;">{distance_from_home:.0f} mi</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi4:
        st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid #17a2b8;">
                <div class="metric-title">Order Channel</div>
                <div class="metric-value" style="color: #17a2b8;">{"Online" if online_order == 1.0 else "POS"}</div>
            </div>
        """, unsafe_allow_html=True)

    st.write("")

    # --- DASHBOARD TABS ---
    tab1, tab2 = st.tabs(["🔍 Live Transaction Risk & Reasoning", "📊 Model Intelligence"])

    with tab1:
        col1, col2 = st.columns([1, 1])

        with col1:
            st.subheader("Risk Score Gauge")
            
            # Gauge Chart
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Fraud Probability (%)"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#2b2b2b", 'thickness': 0.25},
                    'steps': [
                        {'range': [0, 30], 'color': "#2ecc71"},
                        {'range': [30, 70], 'color': "#f1c40f"},
                        {'range': [70, 100], 'color': "#e74c3c"}
                    ],
                }
            ))
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Decision & Recommended Action")
            st.write(" ")
            
            if fraud_prob > 0.70:
                st.error("🚨 **HIGH RISK: REJECT TRANSACTION**")
                st.write("**Action:** Block transaction immediately and issue SMS authorization alert to the user.")
            elif fraud_prob > 0.30:
                st.warning("⚠️ **MEDIUM RISK: STEP-UP AUTHENTICATION**")
                st.write("**Action:** Prompt user for 2-Factor Authentication (OTP/Biometric) before proceeding.")
            else:
                st.success("✅ **LOW RISK: APPROVED**")
                st.write("**Action:** Process transaction normally.")

        st.markdown("---")
        
        # --- DYNAMIC RISK REASONING ---
        st.subheader("📋 Dynamic Risk Factor Analysis")
        
        risk_factors, trust_factors = [], []
        
        if ratio_to_median_purchase_price > 3.0:
            risk_factors.append(f"Purchase amount is **{ratio_to_median_purchase_price:.1f}x higher** than normal average spend.")
        else:
            trust_factors.append(f"Purchase amount ({ratio_to_median_purchase_price:.1f}x) is within reasonable spending limits.")

        if distance_from_home > 50.0:
            risk_factors.append(f"Transaction location is **{distance_from_home:.0f} miles away** from home.")
        else:
            trust_factors.append(f"Transaction location is near home ({distance_from_home:.0f} miles).")

        if online_order == 1.0 and used_pin_number == 0.0:
            risk_factors.append("Online transaction processed without PIN verification.")
        
        if repeat_retailer == 1.0:
            trust_factors.append("Purchase made at a trusted repeat merchant.")

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            st.markdown("""
                <div class="reason-box" style="border-left: 5px solid #e74c3c;">
                    <h5 style="color:#e74c3c; margin-top:0;">⚠️ Risk Drivers (+ Risk)</h5>
            """, unsafe_allow_html=True)
            if risk_factors:
                for rf in risk_factors:
                    st.write(f"• {rf}")
            else:
                st.write("• No major anomaly indicators found.")
            st.markdown("</div>", unsafe_allow_html=True)

        with r_col2:
            st.markdown("""
                <div class="reason-box" style="border-left: 5px solid #2ecc71;">
                    <h5 style="color:#2ecc71; margin-top:0;">🛡️ Trust Signals (- Risk)</h5>
            """, unsafe_allow_html=True)
            if trust_factors:
                for tf in trust_factors:
                    st.write(f"• {tf}")
            else:
                st.write("• Few safety signals detected.")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("💡 Explainable AI (SHAP Waterfall Analysis)")
        st.write("Understanding why the model assigned this specific risk score:")

        # SHAP Explanation
        shap_values = explainer(input_scaled)
        
        fig_shap, ax = plt.subplots(figsize=(10, 3.5))
        shap.plots.waterfall(
            shap.Explanation(
                values=shap_values.values[0],
                base_values=shap_values.base_values[0],
                data=input_df.iloc[0].values,
                feature_names=feature_names
            ),
            show=False
        )
        st.pyplot(fig_shap)

    with tab2:
        st.subheader("Global Feature Importance")
        st.write("Overall impact of transaction features across all processed data:")

        # Global SHAP Bar Plot
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': np.abs(explainer.shap_values(scaler.transform(pd.DataFrame([input_dict]*10)))).mean(axis=0)
        }).sort_values(by='Importance', ascending=True)

        fig_imp = px.bar(
            importance_df, 
            x='Importance', 
            y='Feature', 
            orientation='h', 
            title="Global Feature Importance (XGBoost)",
            color='Importance',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_imp, use_container_width=True)