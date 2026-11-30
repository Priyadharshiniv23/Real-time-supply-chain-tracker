
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="SupplyChainPro | Disruption Tracker",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #06142d;
    color: #eef4ff;
}

[data-testid="stHeader"] {
    background: rgba(6,20,45,0.95);
}

[data-testid="stSidebar"] {
    background: #041126;
    border-right: 1px solid #17365f;
}

[data-testid="stSidebar"] * {
    color: #eaf2ff;
}

.block-container {
    padding-top: 1.3rem;
    padding-bottom: 2rem;
    max-width: 1600px;
}

.dashboard-title {
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -0.7px;
    margin-bottom: 2px;
}

.dashboard-subtitle {
    color: #8fa9ce;
    font-size: 13px;
    margin-bottom: 18px;
}

.section-title {
    font-size: 18px;
    font-weight: 700;
    color: #f2f7ff;
    margin: 8px 0 10px 0;
}

.kpi-card {
    background: linear-gradient(145deg, #0b2348, #081b3a);
    border: 1px solid #194576;
    border-radius: 13px;
    padding: 16px 18px;
    min-height: 125px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.18);
}

.kpi-label {
    color: #91a9cc;
    font-size: 12px;
    font-weight: 600;
    margin-bottom: 8px;
}

.kpi-value {
    color: #ffffff;
    font-size: 27px;
    font-weight: 800;
    line-height: 1.1;
}

.kpi-note {
    color: #6f8db6;
    font-size: 11px;
    margin-top: 9px;
}

.kpi-risk { border-left: 4px solid #ff5577; }
.kpi-delay { border-left: 4px solid #ffad4d; }
.kpi-sku { border-left: 4px solid #9b7cff; }
.kpi-ontime { border-left: 4px solid #32d296; }
.kpi-avg { border-left: 4px solid #41a7ff; }

.panel {
    background: #081b3a;
    border: 1px solid #173b68;
    border-radius: 13px;
    padding: 13px 15px 8px 15px;
    margin-bottom: 12px;
}

.panel-title {
    color: #f3f7ff;
    font-size: 15px;
    font-weight: 700;
    margin-bottom: 2px;
}

.panel-subtitle {
    color: #7794ba;
    font-size: 11px;
    margin-bottom: 6px;
}

.alert-item {
    background: #0b2348;
    border: 1px solid #173b68;
    border-radius: 9px;
    padding: 10px 11px;
    margin-bottom: 8px;
}

.alert-title {
    color: #edf4ff;
    font-size: 12px;
    font-weight: 700;
}

.alert-meta {
    color: #7895ba;
    font-size: 10px;
    margin-top: 3px;
}

.insight {
    color: #9db5d5;
    font-size: 11px;
    line-height: 1.55;
    margin-bottom: 9px;
}

.small-note {
    color: #718caf;
    font-size: 10px;
}

div[data-testid="stMetric"] {
    background: #081b3a;
}

.stSelectbox label, .stMultiSelect label, .stDateInput label {
    color: #9db6d7 !important;
    font-size: 11px !important;
}

button[kind="primary"] {
    background: #2675e8 !important;
    border: none !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid #173b68;
}

hr {
    border-color: #17365f;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    file_path = "../data/DataCoSupplyChainDataset_Last_58000.csv"
    df = pd.read_csv(file_path, encoding="latin1", low_memory=False)

    df["order date (DateOrders)"] = pd.to_datetime(
        df["order date (DateOrders)"], errors="coerce"
    )
    df["shipping date (DateOrders)"] = pd.to_datetime(
        df["shipping date (DateOrders)"], errors="coerce"
    )

    numeric_cols = [
        "Late_delivery_risk",
        "Actual Delay Days",
        "Days for shipping (real)",
        "Days for shipment (scheduled)",
        "Sales",
        "Order Item Total",
        "Order Item Quantity",
        "Latitude",
        "Longitude"
    ]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found. Put 'DataCoSupplyChainDataset_Last_58000.csv' "
        "in the same folder as this Streamlit app."
    )
    st.stop()

def safe_unique(column):
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())


def money(value):
    if pd.isna(value):
        return "$0"
    if abs(value) >= 1_000_000:
        return f"${value/1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"${value/1_000:.1f}K"
    return f"${value:,.0f}"


def plot_layout(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="#081b3a",
        plot_bgcolor="#081b3a",
        font=dict(color="#c8d8ee", family="Inter"),
        margin=dict(l=12, r=12, t=12, b=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color="#a8bdd9")
        ),
        hoverlabel=dict(
            bgcolor="#0a2044",
            font_size=11,
            font_color="#ffffff"
        )
    )
    fig.update_xaxes(
        gridcolor="#17385f",
        zerolinecolor="#17385f",
        linecolor="#17385f",
        tickfont=dict(size=9, color="#7f9abd")
    )
    fig.update_yaxes(
        gridcolor="#17385f",
        zerolinecolor="#17385f",
        linecolor="#17385f",
        tickfont=dict(size=9, color="#7f9abd")
    )
    return fig

with st.sidebar:
    st.markdown(
        "<div style='font-size:21px;font-weight:800;margin:8px 0 22px 4px;'>"
        "◈ SupplyChainPro</div>",
        unsafe_allow_html=True
    )

    st.markdown("### Navigation")
    page = st.radio(
        "",
        [
            "Dashboard",
            "Disruptions",
            "Risk Analytics",
            "Reports"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown(
        "<div style='color:#32d296;font-size:11px;'>● System Online</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<div style='color:#6f8db6;font-size:10px;margin-top:5px;'>"
        f"{len(df):,} records loaded</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown(
        "<div style='font-size:12px;font-weight:700;'>Analytics Dashboard</div>"
        "<div style='font-size:10px;color:#6f8db6;margin-top:3px;'>"
        "Supply chain operations & risk monitoring</div>",
        unsafe_allow_html=True
    )
min_date = df["order date (DateOrders)"].min().date()
max_date = df["order date (DateOrders)"].max().date()

st.markdown(
    "<div class='dashboard-title'>Real-Time Supply Chain Disruption Tracker</div>"
    "<div class='dashboard-subtitle'>"
    "Monitor  •  Analyze  •  Mitigate  •  Improve supply chain resilience"
    "</div>",
    unsafe_allow_html=True
)

f1, f2, f3, f4, f5 = st.columns([1.25, 1, 1, 1, 1])

with f1:
    selected_dates = st.date_input(
        "Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

with f2:
    regions = st.multiselect(
        "Region",
        safe_unique("Order Region"),
        default=[]
    )

with f3:
    markets = st.multiselect(
        "Market",
        safe_unique("Market"),
        default=[]
    )

with f4:
    shipping_modes = st.multiselect(
        "Shipping Mode",
        safe_unique("Shipping Mode"),
        default=[]
    )

with f5:
    risk_levels = st.multiselect(
        "Risk Level",
        safe_unique("Risk Level"),
        default=[]
    )

# Date handling
if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
    start_date, end_date = selected_dates
else:
    start_date = end_date = selected_dates

mask = (
    df["order date (DateOrders)"].dt.date.between(start_date, end_date)
)

if regions:
    mask &= df["Order Region"].astype(str).isin(regions)

if markets:
    mask &= df["Market"].astype(str).isin(markets)

if shipping_modes:
    mask &= df["Shipping Mode"].astype(str).isin(shipping_modes)

if risk_levels:
    mask &= df["Risk Level"].astype(str).isin(risk_levels)

filtered = df.loc[mask].copy()

if filtered.empty:
    st.warning("No records match the selected filters.")
    st.stop()

st.caption(
    f"Showing {len(filtered):,} records from {start_date} to {end_date}."
)
total_records = len(filtered)

late_mask = filtered["Late_delivery_risk"].fillna(0).eq(1)
delayed_shipments = int(late_mask.sum())

at_risk_skus = int(
    filtered.loc[late_mask, "Product Name"].nunique()
)

on_time_pct = float(
    filtered["On Time"].astype(str).str.lower().eq("on time").mean() * 100
)

avg_delay = float(
    filtered.loc[
        filtered["Actual Delay Days"].fillna(0) > 0,
        "Actual Delay Days"
    ].mean()
) if (filtered["Actual Delay Days"].fillna(0) > 0).any() else 0

high_risk = int(
    filtered["Risk Level"].astype(str).str.lower().eq("high").sum()
)

sales = filtered["Sales"].sum()

# "Disruptions" is represented by late-delivery-risk records
total_disruptions = delayed_shipments
k1, k2, k3, k4, k5 = st.columns(5)

cards = [
    ("Total Disruptions", f"{total_disruptions:,}", "Late-delivery-risk records", "kpi-risk"),
    ("Delayed Shipments", f"{delayed_shipments:,}", "Records with delivery risk", "kpi-delay"),
    ("At-Risk SKUs", f"{at_risk_skus:,}", "Unique affected products", "kpi-sku"),
    ("On-Time Deliveries", f"{on_time_pct:.1f}%", "Based on filtered records", "kpi-ontime"),
    ("Avg. Delay (Days)", f"{avg_delay:.2f}", "Positive-delay records", "kpi-avg")
]

for col, item in zip([k1, k2, k3, k4, k5], cards):
    label, value, note, cls = item
    with col:
        st.markdown(
            f"""
            <div class="kpi-card {cls}">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("<br>", unsafe_allow_html=True)
left, middle, right = st.columns([1.65, 1.15, 0.85])

with left:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Supply Chain Disruption Map"
        "</div><div class='panel-subtitle'>"
        "Geographic distribution of shipment records and delivery risk"
        "</div>",
        unsafe_allow_html=True
    )

    map_df = filtered.dropna(
        subset=["Latitude", "Longitude"]
    ).copy()

    if len(map_df) > 2500:
        map_df = map_df.sample(2500, random_state=42)

    map_df["Risk Display"] = np.where(
        map_df["Late_delivery_risk"].eq(1),
        "Delayed / At Risk",
        "Normal"
    )

    fig_map = px.scatter_geo(
        map_df,
        lat="Latitude",
        lon="Longitude",
        color="Risk Display",
        hover_name="Order Country",
        hover_data={
            "Order Region": True,
            "Shipping Mode": True,
            "Actual Delay Days": True,
            "Latitude": False,
            "Longitude": False
        },
        color_discrete_map={
            "Delayed / At Risk": "#ff5577",
            "Normal": "#32d296"
        }
    )

    fig_map.update_geos(
        projection_type="natural earth",
        bgcolor="#081b3a",
        showland=True,
        landcolor="#102c50",
        showocean=True,
        oceancolor="#06152e",
        showcountries=True,
        countrycolor="#315276",
        coastlinecolor="#315276",
        showframe=False
    )

    fig_map.update_layout(
        height=365,
        paper_bgcolor="#081b3a",
        margin=dict(l=0, r=0, t=0, b=0),
        font=dict(color="#c8d8ee")
    )

    st.plotly_chart(
        fig_map,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

with middle:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Disruption Trend"
        "</div><div class='panel-subtitle'>"
        "Monthly delivery-risk movement"
        "</div>",
        unsafe_allow_html=True
    )

    trend = (
        filtered.assign(
            Month=filtered["order date (DateOrders)"].dt.to_period("M").astype(str)
        )
        .groupby("Month")
        .agg(
            Total=("Order Id", "count"),
            At_Risk=("Late_delivery_risk", "sum")
        )
        .reset_index()
    )

    fig_trend = go.Figure()

    fig_trend.add_trace(
        go.Scatter(
            x=trend["Month"],
            y=trend["Total"],
            mode="lines+markers",
            name="Total Records",
            line=dict(color="#41a7ff", width=2.5),
            marker=dict(size=5)
        )
    )

    fig_trend.add_trace(
        go.Scatter(
            x=trend["Month"],
            y=trend["At_Risk"],
            mode="lines+markers",
            name="At Risk",
            line=dict(color="#ff5577", width=2.5),
            marker=dict(size=5)
        )
    )

    fig_trend = plot_layout(fig_trend, 365)
    fig_trend.update_layout(
        legend=dict(orientation="h", y=1.05, x=0)
    )

    st.plotly_chart(
        fig_trend,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)
with right:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Recent Risk Alerts"
        "</div><div class='panel-subtitle'>"
        "Highest-delay records in the filtered data"
        "</div>",
        unsafe_allow_html=True
    )

    alerts = (
        filtered.sort_values(
            ["Actual Delay Days", "Late_delivery_risk"],
            ascending=False
        )
        .head(6)
    )

    for _, row in alerts.iterrows():
        risk = str(row.get("Risk Level", "Unknown"))
        delay = row.get("Actual Delay Days", 0)
        country = str(row.get("Order Country", "Unknown"))
        mode = str(row.get("Shipping Mode", "Unknown"))

        if risk.lower() == "high":
            icon = "🔴"
        elif risk.lower() == "medium":
            icon = "🟠"
        else:
            icon = "🟢"

        st.markdown(
            f"""
            <div class="alert-item">
                <div class="alert-title">{icon} {country}</div>
                <div class="alert-meta">
                    {mode} · Delay: {delay:.0f} day(s) · Risk: {risk}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

c1, c2, c3 = st.columns([1.05, 1.05, 1.3])

with c1:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Risk Distribution"
        "</div><div class='panel-subtitle'>"
        "Filtered records by risk level"
        "</div>",
        unsafe_allow_html=True
    )

    risk_dist = (
        filtered["Risk Level"]
        .fillna("Unknown")
        .astype(str)
        .value_counts()
        .reset_index()
    )
    risk_dist.columns = ["Risk Level", "Count"]

    fig_risk = px.pie(
        risk_dist,
        names="Risk Level",
        values="Count",
        hole=0.58,
        color="Risk Level",
        color_discrete_map={
            "High": "#ff5577",
            "Medium": "#ffad4d",
            "Low": "#32d296",
            "Unknown": "#6f8db6"
        }
    )

    fig_risk.update_layout(
        height=300,
        paper_bgcolor="#081b3a",
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(font=dict(size=9))
    )

    st.plotly_chart(
        fig_risk,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

with c2:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Top Affected Regions"
        "</div><div class='panel-subtitle'>"
        "Regions with the highest delivery-risk volume"
        "</div>",
        unsafe_allow_html=True
    )

    region_df = (
        filtered.loc[filtered["Late_delivery_risk"].eq(1)]
        .groupby("Order Region")
        .size()
        .reset_index(name="At Risk")
        .sort_values("At Risk", ascending=False)
        .head(8)
    )

    fig_region = px.bar(
        region_df.sort_values("At Risk"),
        x="At Risk",
        y="Order Region",
        orientation="h",
        text="At Risk"
    )

    fig_region.update_traces(
        marker_color="#8b78ff",
        textposition="outside",
        textfont=dict(size=9)
    )

    fig_region = plot_layout(fig_region, 300)
    fig_region.update_layout(
        xaxis_title="At-risk records",
        yaxis_title=""
    )

    st.plotly_chart(
        fig_region,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

with c3:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Shipping Mode Performance"
        "</div><div class='panel-subtitle'>"
        "On-time rate and delay volume by available logistics mode"
        "</div>",
        unsafe_allow_html=True
    )

    mode_df = (
        filtered.groupby("Shipping Mode")
        .agg(
            Records=("Order Id", "count"),
            At_Risk=("Late_delivery_risk", "sum"),
            Avg_Delay=("Actual Delay Days", "mean")
        )
        .reset_index()
    )

    mode_df["On_Time_%"] = (
        (1 - mode_df["At_Risk"] / mode_df["Records"]) * 100
    ).clip(0, 100)

    fig_mode = px.bar(
        mode_df.sort_values("On_Time_%"),
        x="On_Time_%",
        y="Shipping Mode",
        orientation="h",
        text=mode_df.sort_values("On_Time_%")["On_Time_%"].round(1)
    )

    fig_mode.update_traces(
        marker_color="#31c7a5",
        texttemplate="%{text}%",
        textposition="outside",
        textfont=dict(size=9)
    )

    fig_mode = plot_layout(fig_mode, 300)
    fig_mode.update_layout(
        xaxis_title="On-time rate (%)",
        yaxis_title=""
    )

    st.plotly_chart(
        fig_mode,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

c4, c5, c6 = st.columns([1.35, 1.35, 0.8])

with c4:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Delay Distribution"
        "</div><div class='panel-subtitle'>"
        "Actual delay days across filtered shipments"
        "</div>",
        unsafe_allow_html=True
    )

    delay_df = filtered.copy()
    delay_df["Actual Delay Days"] = delay_df["Actual Delay Days"].fillna(0)

    fig_delay = px.histogram(
        delay_df,
        x="Actual Delay Days",
        nbins=15
    )

    fig_delay.update_traces(
        marker_color="#41a7ff",
        opacity=0.85
    )

    fig_delay = plot_layout(fig_delay, 285)
    fig_delay.update_layout(
        xaxis_title="Actual delay (days)",
        yaxis_title="Shipment records"
    )

    st.plotly_chart(
        fig_delay,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

with c5:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Top At-Risk Categories"
        "</div><div class='panel-subtitle'>"
        "Categories contributing most to delivery risk"
        "</div>",
        unsafe_allow_html=True
    )

    cat_df = (
        filtered.loc[filtered["Late_delivery_risk"].eq(1)]
        .groupby("Category Name")
        .size()
        .reset_index(name="At Risk")
        .sort_values("At Risk", ascending=False)
        .head(8)
    )

    fig_cat = px.bar(
        cat_df.sort_values("At Risk"),
        x="At Risk",
        y="Category Name",
        orientation="h",
        text="At Risk"
    )

    fig_cat.update_traces(
        marker_color="#f08a5d",
        textposition="outside",
        textfont=dict(size=9)
    )

    fig_cat = plot_layout(fig_cat, 285)
    fig_cat.update_layout(
        xaxis_title="At-risk records",
        yaxis_title=""
    )

    st.plotly_chart(
        fig_cat,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.markdown("</div>", unsafe_allow_html=True)

with c6:
    st.markdown(
        "<div class='panel'><div class='panel-title'>"
        "Key Insights"
        "</div><div class='panel-subtitle'>"
        "Automatically calculated from the current filters"
        "</div>",
        unsafe_allow_html=True
    )

    top_region = (
        filtered.loc[filtered["Late_delivery_risk"].eq(1), "Order Region"]
        .value_counts()
        .index[0]
        if late_mask.any() else "No region"
    )

    top_category = (
        filtered.loc[filtered["Late_delivery_risk"].eq(1), "Category Name"]
        .value_counts()
        .index[0]
        if late_mask.any() else "No category"
    )

    worst_mode = (
        filtered.groupby("Shipping Mode")["Late_delivery_risk"]
        .mean()
        .sort_values(ascending=False)
        .index[0]
        if len(filtered) else "No mode"
    )

    insight_list = [
        f"• {delayed_shipments:,} records are currently classified as delivery risk.",
        f"• {top_region} is the highest-volume affected region.",
        f"• {top_category} is the most affected product category.",
        f"• {worst_mode} has the highest late-risk rate among shipping modes.",
        f"• Filtered sales volume is {money(sales)}."
    ]

    for text in insight_list:
        st.markdown(
            f"<div class='insight'>{text}</div>",
            unsafe_allow_html=True
        )

    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    "<div class='panel'><div class='panel-title'>"
    "Disruption Timeline"
    "</div><div class='panel-subtitle'>"
    "Recent high-risk shipment records for operational investigation"
    "</div>",
    unsafe_allow_html=True
)

timeline = (
    filtered.loc[filtered["Late_delivery_risk"].eq(1)]
    .sort_values("order date (DateOrders)", ascending=False)
    .head(15)
    .copy()
)

if not timeline.empty:
    timeline["Date & Time"] = timeline["order date (DateOrders)"].dt.strftime(
        "%d %b %Y %H:%M"
    )

    timeline_display = timeline[
        [
            "Date & Time",
            "Order Country",
            "Order Region",
            "Category Name",
            "Shipping Mode",
            "Actual Delay Days",
            "Risk Level"
        ]
    ].rename(
        columns={
            "Order Country": "Country",
            "Order Region": "Region",
            "Category Name": "Category",
            "Shipping Mode": "Shipping Mode",
            "Actual Delay Days": "Delay Days",
            "Risk Level": "Risk"
        }
    )

    st.dataframe(
        timeline_display,
        use_container_width=True,
        hide_index=True,
        height=360
    )
else:
    st.info("No delivery-risk records found for the current filters.")

st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    "<div class='panel'><div class='panel-title'>"
    "Risk Analytics"
    "</div><div class='panel-subtitle'>"
    "Operational risk indicators calculated from the available dataset"
    "</div>",
    unsafe_allow_html=True
)

r1, r2, r3, r4 = st.columns(4)

high_pct = (
    filtered["Risk Level"].astype(str).str.lower().eq("high").mean() * 100
)
positive_delay_pct = (
    filtered["Actual Delay Days"].fillna(0).gt(0).mean() * 100
)
avg_real_days = filtered["Days for shipping (real)"].mean()
avg_scheduled_days = filtered["Days for shipment (scheduled)"].mean()

risk_cards = [
    ("High Risk Share", f"{high_pct:.1f}%", "Records marked High"),
    ("Positive Delay Share", f"{positive_delay_pct:.1f}%", "Records with delay > 0"),
    ("Avg Real Shipping", f"{avg_real_days:.2f} days", "Actual shipping duration"),
    ("Avg Scheduled", f"{avg_scheduled_days:.2f} days", "Scheduled duration")
]

for col, (label, value, note) in zip([r1, r2, r3, r4], risk_cards):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
                <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    "<div style='text-align:center;color:#58769d;font-size:10px;padding:18px 0;'>"
    "Real-Time Supply Chain Disruption Tracker · Streamlit Analytics Dashboard · "
    "All metrics are calculated from the selected dataset and filters"
    "</div>",
    unsafe_allow_html=True
)
