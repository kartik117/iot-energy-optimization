"""
app.py - Streamlit Dashboard for AI-Driven IoT Energy Optimization
-------------------------------------------------------------------
7-tab dashboard mirroring the IEEE paper structure:
  1. Live Telemetry (telemetry, load profile, correlation heatmap)
  2. Feature Engineering (feature importance)
  3. ML Forecasting (metrics, predictions)
  4. Rule-Based Optimization (KPIs, comparison charts)
  5. Reinforcement Learning (training, actions)
  6. RL vs Heuristic (three-way trade-off study)
  7. Security & Architecture

Run with:
    streamlit run dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import pickle

# -----------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
SCREENSHOTS = PROJECT_ROOT / "screenshots"
# -----------------------------------------------------------------------------

st.set_page_config(
    page_title="IoT Energy Optimization Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; color: #7FD1E3; padding-bottom: 0; }
    .sub-header { color: #A8DADC; font-size: 1rem; margin-top: -10px; padding-bottom: 20px; }
    div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .research-note {
        background-color: #1a3a4f;
        color: #E8F0F2;
        border-left: 4px solid #2E86AB;
        padding: 14px 18px;
        border-radius: 4px;
        margin: 10px 0;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    .research-note b {
        color: #7FD1E3;
    }
    .research-note code {
        background-color: #0d2233;
        color: #F4A261;
        padding: 2px 6px;
        border-radius: 3px;
    }
    .research-note ol, .research-note ul {
        margin: 8px 0 8px 20px;
    }
    .research-note li {
        margin: 4px 0;
    }
    </style>
""", unsafe_allow_html=True)


# ============================= DATA LOADERS =============================

@st.cache_data
def load_telemetry():
    path = PROCESSED_DIR / "telemetry_consolidated.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["timestamp"], index_col="timestamp")


@st.cache_data
def load_optimization_summary():
    path = PROCESSED_DIR / "optimization_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="Scenario")


@st.cache_data
def load_metrics():
    path = PROCESSED_DIR / "model_metrics.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_rl_summary():
    path = PROCESSED_DIR / "rl_optimization_summary.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_resource
def load_q_table():
    path = MODELS_DIR / "q_table.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_rf_model():
    path = MODELS_DIR / "random_forest.pkl"
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ============================= HEADER =============================

st.markdown('<p class="main-header">⚡ AI-Driven IoT Energy Optimization</p>',
            unsafe_allow_html=True)
st.markdown('<p class="sub-header">Residential smart-home energy management system '
            '· CIS 600 · Syracuse University</p>', unsafe_allow_html=True)

df = load_telemetry()
if df is None:
    st.error("❌ No data found. Run the pipeline first:")
    st.code(
        "python src/01b_download_sample_from_s3.py\n"
        "python src/02_consolidate_to_dataframe.py\n"
        "python src/03_exploratory_data_analysis.py\n"
        "python src/04_feature_engineering.py\n"
        "python src/05_train_forecasting_models.py\n"
        "python src/06_optimization_engine.py\n"
        "python src/08_rl_optimization_engine.py",
        language="bash")
    st.stop()

# ============================= SIDEBAR =============================

st.sidebar.header("🔧 Controls")
date_range = st.sidebar.date_input(
    "Date range",
    value=(df.index.min().date(), df.index.max().date()),
    min_value=df.index.min().date(),
    max_value=df.index.max().date(),
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    mask = (df.index.date >= date_range[0]) & (df.index.date <= date_range[1])
    df_view = df.loc[mask]
else:
    df_view = df

st.sidebar.markdown("---")
st.sidebar.markdown("### About")
st.sidebar.info(
    "End-to-end AI-driven IoT system integrating ML forecasting, rule-based "
    "optimization, and reinforcement learning for residential energy management."
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Team:**")
st.sidebar.markdown(
    "Kartik Bamble · Aditya Shelke  \n"
    "Parth Sojitra · Yash Jadhav"
)

# ============================= TOP KPIs =============================

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Records", f"{len(df_view):,}")
with col2:
    st.metric("Mean Power", f"{df_view['total_power_kw'].mean():.2f} kW")
with col3:
    st.metric("Peak Power", f"{df_view['total_power_kw'].max():.2f} kW")
with col4:
    interval_hours = 10 / 3600  # 10-second telemetry
    total_cost = (df_view["total_power_kw"] * df_view["tariff_usd_per_kwh"]
                  * interval_hours).sum()
    st.metric("Estimated Cost", f"${total_cost:.2f}")

st.markdown("---")

# ============================= TABS =============================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "📊 Live Telemetry",
    "🧠 Feature Engineering",
    "🔮 ML Forecasting",
    "💡 Rule-Based Optimization",
    "🤖 Reinforcement Learning",
    "⚖️ RL vs. Heuristic",
    "🔒 Architecture & Security",
])

# ========================== TAB 1: LIVE TELEMETRY ==========================
with tab1:
    st.subheader("Live Telemetry Overview")

    fig_power = go.Figure()
    fig_power.add_trace(go.Scatter(
        x=df_view.index, y=df_view["total_power_kw"],
        name="Total Power (kW)", line=dict(color="#2E86AB", width=1.2),
        mode="lines"
    ))
    fig_power.add_hline(y=df_view["peak_threshold_kw"].iloc[0],
                         line_dash="dash", line_color="red",
                         annotation_text="Peak threshold (6.5 kW)")
    fig_power.update_layout(
        title="Total Power Consumption Over Time",
        xaxis_title="Time", yaxis_title="Power (kW)",
        height=350, margin=dict(l=10, r=10, t=40, b=10),
    )
    st.plotly_chart(fig_power, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        fig_temp = go.Figure()
        fig_temp.add_trace(go.Scatter(x=df_view.index, y=df_view["inside_temp_c"],
                                       name="Indoor", line=dict(color="#E63946")))
        fig_temp.add_trace(go.Scatter(x=df_view.index, y=df_view["outside_temp_c"],
                                       name="Outdoor", line=dict(color="#457B9D")))
        fig_temp.update_layout(title="Temperature (Indoor vs Outdoor)",
                                xaxis_title="Time", yaxis_title="°C", height=340,
                                margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_temp, use_container_width=True)

    with col2:
        device_cols = [c for c in df_view.columns if c.endswith("_kw")
                       and c not in ("total_power_kw", "peak_threshold_kw")]
        means = df_view[device_cols].mean()
        means = means[means > 0].sort_values(ascending=False)
        means.index = [c.replace("_kw", "").replace("_", " ").title()
                        for c in means.index]

        total = means.sum()
        threshold = total * 0.01
        large = means[means >= threshold]
        small_sum = means[means < threshold].sum()
        if small_sum > 0:
            large["Other"] = small_sum

        fig_pie = px.pie(
            values=large.values, names=large.index,
            title="Average Power Contribution by Device",
            color_discrete_sequence=px.colors.qualitative.Set2,
            hole=0.4,
        )
        fig_pie.update_traces(
            textposition="inside", textinfo="percent+label",
            insidetextorientation="radial", textfont_size=11,
        )
        fig_pie.update_layout(
            height=340, margin=dict(l=10, r=10, t=40, b=10),
            showlegend=True,
            legend=dict(orientation="v", yanchor="middle", y=0.5,
                         xanchor="left", x=1.02, font=dict(size=10)),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    hourly = df_view.groupby(["hour_of_day", "is_weekend"])["total_power_kw"]\
                    .mean().unstack().fillna(0)
    if hourly.shape[1] == 2:
        hourly.columns = ["Weekday", "Weekend"]

    fig_load = go.Figure()
    for col in hourly.columns:
        fig_load.add_trace(go.Scatter(x=hourly.index, y=hourly[col],
                                       name=str(col), mode="lines+markers"))
    fig_load.update_layout(title="Average Daily Load Profile",
                            xaxis_title="Hour of Day", yaxis_title="Mean Power (kW)",
                            height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_load, use_container_width=True)

    st.markdown("### Feature Correlations")
    numeric_cols = ["total_power_kw", "outside_temp_c", "inside_temp_c",
                    "occupancy", "heater_state", "hour_of_day", "is_weekend",
                    "tariff_usd_per_kwh", "heater_kw", "fridge_kw", "laptops_kw"]
    numeric_cols = [c for c in numeric_cols if c in df_view.columns]
    corr = df_view[numeric_cols].corr()
    fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                          color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                          title="Correlation Matrix of Key Features")
    fig_corr.update_layout(height=500, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig_corr, use_container_width=True)


# ========================== TAB 2: FEATURE ENGINEERING ==========================
with tab2:
    st.subheader("Feature Engineering")
    st.markdown(
        "The raw telemetry was transformed into **44 engineered features** grouped "
        "into four categories: cyclical time encodings, temperature features, "
        "lag features, and rolling statistics. These features enable ML models to "
        "capture temporal patterns and contextual signals beyond single-point "
        "observations."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📅 Time Features")
        st.markdown("""
        - `hour_sin`, `hour_cos` — cyclical hour encoding
        - `dow_sin`, `dow_cos` — cyclical day-of-week
        - `is_weekend` — binary weekend flag
        """)

        st.markdown("#### 🌡️ Temperature Features")
        st.markdown("""
        - `temp_delta` — setpoint − indoor
        - `temp_gradient` — indoor − outdoor
        """)

    with col2:
        st.markdown("#### ⏮️ Lag Features")
        st.markdown("""
        - `power_lag_1`, `lag_2`, `lag_3`, `lag_6`, `lag_12`
          — past power values for autoregressive prediction
        """)

        st.markdown("#### 📈 Rolling Statistics")
        st.markdown("""
        - `power_roll_mean_3`, `roll_mean_12`, `roll_mean_36`
        - `power_roll_std_3`, `roll_std_12`, `roll_std_36`
          — moving averages and volatility
        """)

    rf = load_rf_model()
    if rf is not None:
        importances = pd.Series(rf["model"].feature_importances_, index=rf["features"])
        importances = importances.sort_values(ascending=True).tail(15)

        fig_imp = go.Figure()
        fig_imp.add_trace(go.Bar(
            y=importances.index, x=importances.values, orientation="h",
            marker_color="#2E86AB"
        ))
        fig_imp.update_layout(
            title="Top 15 Features by Random Forest Importance",
            xaxis_title="Importance", yaxis_title="Feature",
            height=500, margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_imp, use_container_width=True)

        st.markdown(
            '<div class="research-note">'
            '<b>Key insight:</b> Lag features (<code>power_lag_*</code>) and '
            'rolling means dominate, confirming that recent history is the strongest '
            'predictor of near-term power consumption. Outdoor temperature and '
            'occupancy are the top contextual features.'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        st.warning("Random Forest model not found. Run: `python src/05_train_forecasting_models.py`")


# ========================== TAB 3: ML FORECASTING ==========================
with tab3:
    st.subheader("ML Forecasting Model Comparison")

    metrics = load_metrics()
    if metrics is None:
        st.warning("Run: `python src/05_train_forecasting_models.py`")
    else:
        col1, col2 = st.columns([2, 3])

        with col1:
            st.markdown("#### Model Performance")
            st.dataframe(metrics.round(4), use_container_width=True, hide_index=True)

            best = metrics.loc[metrics["MAE (kW)"].idxmin(), "Model"]
            best_mae = metrics["MAE (kW)"].min()
            best_r2 = metrics.loc[metrics["MAE (kW)"].idxmin(), "R2"]
            st.success(
                f"🏆 **Best Model: {best}**  \n"
                f"MAE = {best_mae:.3f} kW  |  R² = {best_r2:.3f}"
            )

        with col2:
            fig_cmp = go.Figure()
            fig_cmp.add_trace(go.Bar(
                x=metrics["Model"], y=metrics["MAE (kW)"], name="MAE (kW)",
                marker_color="#2E86AB"
            ))
            fig_cmp.add_trace(go.Bar(
                x=metrics["Model"], y=metrics["RMSE (kW)"], name="RMSE (kW)",
                marker_color="#E63946"
            ))
            fig_cmp.update_layout(
                title="Error Metrics by Model", barmode="group",
                height=380, margin=dict(l=10, r=10, t=40, b=10)
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

        fig_r2 = go.Figure()
        colors = ["#E63946" if v < 0 else "#06A77D" for v in metrics["R2"]]
        fig_r2.add_trace(go.Bar(
            x=metrics["Model"], y=metrics["R2"], marker_color=colors,
            text=metrics["R2"].round(3), textposition="outside"
        ))
        fig_r2.add_hline(y=0, line_dash="dash", line_color="black")
        fig_r2.update_layout(
            title="Coefficient of Determination (R²) by Model",
            yaxis_title="R²",
            height=350, margin=dict(l=10, r=10, t=40, b=10)
        )
        st.plotly_chart(fig_r2, use_container_width=True)

        pred_img = SCREENSHOTS / "fig_model_predictions.png"
        if pred_img.exists():
            st.markdown("#### Predicted vs Actual (First 500 Test Points)")
            st.image(str(pred_img), use_container_width=True)

        st.markdown(
            '<div class="research-note">'
            '<b>Research finding:</b> Linear Regression outperforms non-linear ensembles '
            '(Random Forest, Gradient Boosting) on this dataset, suggesting that with '
            '5,000 irregularly-sampled records, model capacity beyond careful feature '
            'engineering offers diminishing returns. Persistence and ARIMA fail '
            'dramatically (negative R²), confirming the need for multivariate ML.'
            '</div>',
            unsafe_allow_html=True
        )


# ========================== TAB 4: RULE-BASED OPTIMIZATION ==========================
with tab4:
    st.subheader("Rule-Based Optimization Results")

    summary = load_optimization_summary()
    if summary is None:
        st.warning("Run: `python src/06_optimization_engine.py`")
    else:
        col1, col2, col3 = st.columns(3)
        base_cost = summary.loc["Baseline", "Total Cost ($)"]
        opt_cost = summary.loc["Optimized", "Total Cost ($)"]
        base_peak = summary.loc["Baseline", "Peak Power (kW)"]
        opt_peak = summary.loc["Optimized", "Peak Power (kW)"]
        base_energy = summary.loc["Baseline", "Total Energy (kWh)"]
        opt_energy = summary.loc["Optimized", "Total Energy (kWh)"]

        with col1:
            st.metric("💰 Cost Savings",
                       f"${base_cost - opt_cost:.2f}",
                       delta=f"-{(base_cost - opt_cost) / base_cost * 100:.2f}%")
        with col2:
            st.metric("⚡ Peak Reduction",
                       f"{base_peak - opt_peak:.2f} kW",
                       delta=f"-{(base_peak - opt_peak) / base_peak * 100:.2f}%")
        with col3:
            st.metric("🔋 Energy Savings",
                       f"{base_energy - opt_energy:.1f} kWh",
                       delta=f"-{(base_energy - opt_energy) / base_energy * 100:.2f}%")

        st.markdown("#### Baseline vs Optimized — Four Key Metrics")
        opt_img = SCREENSHOTS / "fig_optimization_comparison.png"
        if opt_img.exists():
            st.image(str(opt_img), use_container_width=True)

        st.markdown("#### Average Hourly Load Shape — Peak Flattening Effect")
        load_img = SCREENSHOTS / "fig_load_shape_comparison.png"
        if load_img.exists():
            st.image(str(load_img), use_container_width=True)

        st.markdown("### 💡 Active Optimization Strategies")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.success(
                "**🧺 Shift Laundry**  \n"
                "Defers washer/dryer from 5-9 PM peak window to 2-5 AM off-peak slot"
            )
        with col2:
            st.success(
                "**🌡️ Thermostat Setback**  \n"
                "Reduces heater output by 40% during unoccupied periods "
                "(occupancy = 0)"
            )
        with col3:
            st.success(
                "**🔥 Pre-heat Before Peak**  \n"
                "Redistributes 30% of peak-hour heating to 4 PM shoulder-tariff window"
            )


# ========================== TAB 5: REINFORCEMENT LEARNING ==========================
with tab5:
    st.subheader("🤖 Q-Learning Reinforcement Learning Agent")

    q_pack = load_q_table()
    rl_summary = load_rl_summary()

    if q_pack is None or rl_summary is None:
        st.warning("Run: `python src/08_rl_optimization_engine.py`")
    else:
        hp = q_pack["hyperparameters"]

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Episodes Trained", f"{hp['episodes']}")
        with col2:
            st.metric("States Visited", f"{q_pack['n_states']}")
        with col3:
            st.metric("Learning Rate (α)", f"{hp['alpha']}")
        with col4:
            st.metric("Discount (γ)", f"{hp['gamma']}")

        st.markdown("---")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### 🎯 State Space (discretized)")
            st.markdown(f"""
            - **Hour bucket**: peak / shoulder / off-peak
            - **Occupancy**: 0 / 1 / 2 / 3+
            - **Temp delta**: below / at / above setpoint
            - **Laundry queued**: 0 / 1
            - **Demand bucket**: low / medium / high

            *Total possible: 216 states*  \n*Visited: {q_pack["n_states"]} states*
            """)

        with col2:
            st.markdown("#### 🎬 Action Space")
            st.markdown("""
            - **0. do_nothing** — baseline passive policy
            - **1. shift_laundry** — defer to off-peak
            - **2. thermostat_setback** — reduce heater
            - **3. preheat** — heat before peak window
            - **4. aggressive_combined** — all of 1+2+3
            """)

        st.markdown("---")

        st.markdown("### 📉 Training Dynamics")
        st.markdown(
            "Three plots showing the agent's learning progress across 500 episodes: "
            "(left) total reward per episode with 20-ep moving average, "
            "(centre) cost reduction % vs. rule-based benchmark, "
            "(right) epsilon decay from exploration to exploitation."
        )
        train_img = SCREENSHOTS / "fig_rl_training_curves.png"
        if train_img.exists():
            st.image(str(train_img), use_container_width=True)

        st.markdown("### 🎲 Learned Action Policy")
        st.markdown(
            "After training, the agent's learned policy selects these actions "
            "with the following frequencies:"
        )
        action_img = SCREENSHOTS / "fig_rl_action_distribution.png"
        if action_img.exists():
            st.image(str(action_img), use_container_width=True)

        rl_cost_red = rl_summary.loc[
            rl_summary["Strategy"] == "RL Agent (Q-Learning)",
            "Cost Reduction (%)"
        ].values[0]
        rl_peak_viol = int(rl_summary.loc[
            rl_summary["Strategy"] == "RL Agent (Q-Learning)",
            "Peak Violations"
        ].values[0])

        st.markdown("### 📊 RL Agent Results (Pure Exploitation)")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Cost Reduction", f"{rl_cost_red:.2f}%")
        with col2:
            st.metric("Peak Violations", f"{rl_peak_viol}",
                       delta=f"{rl_peak_viol - 416}",
                       delta_color="inverse")

        st.markdown(
            '<div class="research-note">'
            '<b>What the agent learned:</b> The Q-learning agent successfully '
            'discovered that load shifting, thermostat setback, and pre-heating '
            'are all useful strategies — without any of these being hard-coded. '
            'Its preferred action is <code>preheat</code> (37%), followed by '
            'laundry shifting and combined strategies. This is legitimate '
            'autonomous policy discovery.'
            '</div>',
            unsafe_allow_html=True
        )


# ========================== TAB 6: RL vs. HEURISTIC ==========================
with tab6:
    st.subheader("⚖️ Three-Way Trade-off Study: Baseline vs. Rule-Based vs. RL")

    rl_summary = load_rl_summary()
    opt_summary = load_optimization_summary()
    q_pack = load_q_table()

    if rl_summary is None or opt_summary is None:
        st.warning(
            "Run both optimization scripts:  \n"
            "`python src/06_optimization_engine.py`  \n"
            "`python src/08_rl_optimization_engine.py`"
        )
    else:
        base_cost = opt_summary.loc["Baseline", "Total Cost ($)"]
        opt_cost = opt_summary.loc["Optimized", "Total Cost ($)"]
        rule_cost_red = (base_cost - opt_cost) / base_cost * 100

        rl_cost_red = rl_summary.loc[
            rl_summary["Strategy"] == "RL Agent (Q-Learning)",
            "Cost Reduction (%)"
        ].values[0]

        base_peak_viol = int(opt_summary.loc["Baseline", "Peak Violations"])
        opt_peak_viol = int(opt_summary.loc["Optimized", "Peak Violations"])
        rl_peak_viol = int(rl_summary.loc[
            rl_summary["Strategy"] == "RL Agent (Q-Learning)",
            "Peak Violations"
        ].values[0])

        st.markdown("### Head-to-Head Comparison")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("####  Passive Baseline")
            st.metric("Cost Reduction", "0.00%")
            st.metric("Peak Violations", f"{base_peak_viol}")
            st.caption("No optimization — reference point")

        with col2:
            st.markdown("####  Rule-Based Optimizer")
            st.metric("Cost Reduction", f"{rule_cost_red:.2f}%", "Best")
            st.metric("Peak Violations", f"{opt_peak_viol}",
                       delta=f"{opt_peak_viol - base_peak_viol}",
                       delta_color="inverse")
            st.caption("Expert heuristics: shift, setback, pre-heat")

        with col3:
            st.markdown("####  RL Agent")
            st.metric("Cost Reduction", f"{rl_cost_red:.2f}%")
            st.metric("Peak Violations", f"{rl_peak_viol}",
                       delta=f"{rl_peak_viol - base_peak_viol}",
                       delta_color="inverse")
            st.caption("Q-learning, 500 episodes, autonomous")

        st.markdown("---")

        strategies = ["Passive<br>Baseline", "Rule-Based", "RL Agent<br>(Q-Learning)"]
        cost_reductions = [0, rule_cost_red, rl_cost_red]
        peak_viols = [base_peak_viol, opt_peak_viol, rl_peak_viol]
        colors_3way = ["#E63946", "#06A77D", "#9D4EDD"]

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=strategies, y=cost_reductions, marker_color=colors_3way,
                text=[f"{v:.2f}%" for v in cost_reductions],
                textposition="outside", textfont_size=12
            ))
            fig.update_layout(
                title="Cost Reduction (%)",
                yaxis_title="Cost Reduction (%)",
                height=380, margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=strategies, y=peak_viols, marker_color=colors_3way,
                text=[str(v) for v in peak_viols],
                textposition="outside", textfont_size=12
            ))
            fig.update_layout(
                title="Peak Threshold Violations",
                yaxis_title="Number of Violations",
                height=380, margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        three_way_img = SCREENSHOTS / "fig_three_way_comparison.png"
        if three_way_img.exists():
            st.markdown("#### Detailed Comparison Plot (from paper)")
            st.image(str(three_way_img), use_container_width=True)

        st.markdown("---")

        st.markdown("### 🧪 Research Finding: Why Rule-Based Wins (For Now)")
        n_states = q_pack["n_states"] if q_pack else 104
        st.markdown(
            f'<div class="research-note">'
            f'<b>Rule-based optimizer outperformed RL by {rule_cost_red - rl_cost_red:.2f} percentage points.</b> '
            f'This is an honest, publishable finding with three contributing factors:'
            f'<ol>'
            f'<li><b>State-space undersampling:</b> Only {n_states} of 216 possible discrete '
            f'states were visited during training — many with too few samples for '
            f'Q-values to converge reliably.</li>'
            f'<li><b>Comfort penalty dominance:</b> 1,593 baseline comfort violations '
            f'produce a large negative reward signal that obscures the weaker '
            f'cost-saving signal.</li>'
            f'<li><b>Deterministic replay training:</b> Each episode replays the same '
            f'5,000 records, limiting the agent\'s ability to discover novel strategies.</li>'
            f'</ol>'
            f'<b>Practical implication:</b> For single-home residential optimization with '
            f'limited data, well-engineered domain heuristics can outperform data-hungry '
            f'RL. The gap may reverse with Deep Q-Networks, richer reward shaping, and '
            f'federated multi-home datasets.'
            f'</div>',
            unsafe_allow_html=True
        )


# ========================== TAB 7: SECURITY & ARCHITECTURE ==========================
with tab7:
    st.subheader("🏗️ System Architecture & Security")

    st.markdown("### Architecture")
    st.markdown("""
    ```
    Python Simulator (14 appliances, Open-Meteo weather)
        ↓  MQTT over TLS 1.2
    AWS IoT Core (X.509 mutual TLS authentication)
        ↓  IoT Rule: SELECT * FROM 'home/energy/telemetry'
    Amazon S3 (123,483 records in JSON data lake)
        ↓
    ML + RL Pipeline (pandas, sklearn, statsmodels, NumPy Q-learning)
        ↓
    Streamlit Dashboard
    ```
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔐 Security Controls")
        st.markdown("""
        | Control | Implementation |
        |---|---|
        | Authentication | X.509 device certificates |
        | Authorization | AWS IoT Policy (least privilege) |
        | Transport | TLS 1.2 (mutual TLS) |
        | Storage | S3 server-side encryption |
        | Access | IAM role with scoped S3 write |
        """)

    with col2:
        st.markdown("### 🎯 Threat Mitigations")
        st.markdown("""
        | Threat | Mitigation |
        |---|---|
        | Eavesdropping | TLS encryption |
        | Rogue device | Per-device X.509 cert |
        | Replay attack | AWS IoT session tokens |
        | Privilege escalation | Topic-scoped IoT Policy |
        | Data tampering | S3 object versioning |
        """)

    st.markdown("### 🔍 Privacy Considerations")
    st.info(
        "Residential energy telemetry reveals occupancy patterns, sleep schedules, "
        "and appliance usage. The system implements: data minimization "
        "(only essential fields published), temporal aggregation for analytics, "
        "and local (edge) preprocessing to reduce sensitive raw-signal exposure."
    )

    st.markdown("### 📦 Tech Stack Summary")
    st.markdown("""
    - **Cloud:** AWS IoT Core, Amazon S3, AWS IoT Rules Engine (region: us-east-2)
    - **Protocol:** MQTT over TLS 1.2
    - **Language:** Python 3.12
    - **ML:** scikit-learn, statsmodels
    - **RL:** NumPy Q-learning implementation
    - **Dashboard:** Streamlit + Plotly
    - **Weather:** Open-Meteo API (real Syracuse data)
    """)

st.markdown("---")
st.caption("CIS 600 Internet of Things · Spring 2026 · Syracuse University · "
            "Kartik Bamble, Aditya Shelke, Parth Sojitra, Yash Jadhav")
