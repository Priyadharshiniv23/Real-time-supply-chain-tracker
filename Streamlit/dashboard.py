import joblib
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

st.set_page_config(
    page_title="Supply Chain Disruption Tracker",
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
    background: #F4F7FB;
}

/* Main title */
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #172033;
    margin-bottom: 4px;
}

.subtitle {
    color: #667085;
    font-size: 14px;
    margin-bottom: 25px;
}

/* Section title */
.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #172033;
    margin-top: 25px;
    margin-bottom: 12px;
}

/* KPI cards */
.kpi-card {
    background: white;
    border-radius: 14px;
    padding: 20px;
    border: 1px solid #E4E7EC;
    min-height: 135px;
    box-shadow: 0px 3px 12px rgba(16, 24, 40, 0.05);
}

.kpi-label {
    color: #667085;
    font-size: 13px;
    font-weight: 600;
}

.kpi-value {
    color: #172033;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.kpi-change {
    font-size: 12px;
    margin-top: 6px;
    font-weight: 600;
}

.green {
    color: #2E9B72;
}

.red {
    color: #D64B4B;
}

.orange {
    color: #E77D3E;
}

.blue {
    color: #3187A8;
}

.purple {
    color: #7B61A8;
}

/* Sidebar / Fixed Filter Panel */
section[data-testid="stSidebar"] {
    background: #172033;
    min-width: 300px;
    max-width: 300px;
}

section[data-testid="stSidebar"] > div:first-child {
    height: 100vh;
    overflow-y: auto;
    position: sticky;
    top: 0;
    scrollbar-width: thin;
    scrollbar-color: #526078 transparent;
}

section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar {
    width: 6px;
}

section[data-testid="stSidebar"] > div:first-child::-webkit-scrollbar-thumb {
    background: #526078;
    border-radius: 10px;
}

section[data-testid="stSidebar"] * {
    color: white;
}

section[data-testid="stSidebar"] label {
    font-weight: 600;
    font-size: 13px;
}

.filter-header {
    background: #202B40;
    border: 1px solid #344159;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 16px;
}

.filter-header-title {
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
}

.filter-header-subtitle {
    font-size: 11px;
    color: #AAB4C5;
    margin-top: 3px;
}

.filter-count {
    background: #2E9B72;
    color: white;
    border-radius: 20px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 700;
    display: inline-block;
    margin-top: 8px;
}

/* Alert */
.alert-card {
    background: white;
    border-left: 5px solid #D64B4B;
    border-radius: 10px;
    padding: 15px 18px;
    margin-bottom: 10px;
    box-shadow: 0px 2px 8px rgba(16, 24, 40, 0.04);
}

.alert-title {
    font-weight: 700;
    color: #172033;
}

.alert-text {
    color: #667085;
    font-size: 13px;
    margin-top: 3px;
}

/* Insight card */
.insight-card {
    background: white;
    border-radius: 12px;
    padding: 17px;
    border: 1px solid #E4E7EC;
    margin-bottom: 10px;
}

.insight-title {
    font-size: 14px;
    font-weight: 700;
    color: #172033;
}

.insight-text {
    color: #667085;
    font-size: 13px;
    margin-top: 5px;
}

/* Footer */
.footer {
    text-align: center;
    color: #98A2B3;
    font-size: 12px;
    padding: 30px 0 10px 0;
}

</style>
""", unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR.parent
    / "data"
    / "DataCoSupplyChainDataset_Last_58000.csv"
)

MODEL_PATH = BASE_DIR.parent / "Modeling" / "random_forest_model.pkl"

try:

    model_package = joblib.load(MODEL_PATH)

    rf_model = model_package["model"]

    encoder = model_package["encoder"]
    frequency_maps = model_package["frequency_maps"]
    categorical_columns = model_package["categorical_columns"]
    constant_columns = model_package["constant_columns"]
    feature_columns = model_package["feature_columns"]

    best_threshold = model_package["best_threshold"]
    model_accuracy = model_package["accuracy"]
    threshold_accuracy = model_package["best_threshold_accuracy"]
    model_auc = model_package["roc_auc"]

    model_target = model_package["target"]
    remove_columns = model_package["remove_columns"]
    date_column = model_package["date_column"]

    model_loaded = True

except Exception as e:

    model_loaded = False

    rf_model = None
    encoder = None
    frequency_maps = {}
    categorical_columns = []
    constant_columns = []
    feature_columns = None

    best_threshold = 0.50

    model_accuracy = 0
    threshold_accuracy = 0
    model_auc = 0

    model_target = "Late_delivery_risk"
    remove_columns = []
    date_column = "order date (DateOrders)"

    model_load_error = str(e)

@st.cache_data
def load_data():

    if not DATASET_PATH.exists():
        return None

    try:

        df = pd.read_csv(
            DATASET_PATH,
            encoding="latin1",
            low_memory=False
        )

        return df

    except Exception as e:

        st.error(f"Unable to load dataset: {e}")
        return None

df = load_data()

if df is None:

    st.error(
        "Dataset not found.\n\n"
        "Expected location:\n"
        f"{DATASET_PATH}"
    )

    st.info(
        "Make sure your folder structure is:\n\n"
        "Real-Time Supply Chain Tracker/\n"
        "├── data/\n"
        "│   └── DataCoSupplyChainDataset_Last_58000.csv\n"
        "└── Streamlit/\n"
        "    └── dashboard.py"
    )

    st.stop()

df.columns = df.columns.str.strip()

if "order date (DateOrders)" in df.columns:

    df["order date (DateOrders)"] = pd.to_datetime(
        df["order date (DateOrders)"],
        errors="coerce"
    )

if "shipping date (DateOrders)" in df.columns:

    df["shipping date (DateOrders)"] = pd.to_datetime(
        df["shipping date (DateOrders)"],
        errors="coerce"
    )

st.markdown(
    '<div class="main-title">Supply Chain Disruption Tracker</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Operational delivery-risk monitoring and supply chain analytics'
    '</div>',
    unsafe_allow_html=True
)

def prepare_shipment_for_prediction(shipment):

    """
    Prepare one shipment using the same preprocessing
    used during Random Forest model training.
    """

    prediction_df = pd.DataFrame([shipment]).copy()

    if date_column in prediction_df.columns:

        prediction_df["order_datetime"] = pd.to_datetime(
            prediction_df[date_column],
            errors="coerce"
        )

        prediction_df["order_hour"] = (
            prediction_df["order_datetime"].dt.hour
        )

        prediction_df["order_dow"] = (
            prediction_df["order_datetime"].dt.dayofweek
        )

        prediction_df["order_month"] = (
            prediction_df["order_datetime"].dt.month
        )

        prediction_df["order_day"] = (
            prediction_df["order_datetime"].dt.day
        )

        prediction_df["order_is_weekend"] = (
            prediction_df["order_dow"]
            .isin([5, 6])
            .astype(int)
        )

    if "Days for shipment (scheduled)" in prediction_df.columns:

        prediction_df["scheduled_shipping_hours"] = (
            pd.to_numeric(
                prediction_df["Days for shipment (scheduled)"],
                errors="coerce"
            ) * 24
        )

    columns_to_remove = [
        model_target
    ] + [
        column
        for column in remove_columns
        if column in prediction_df.columns
    ]

    prediction_df = prediction_df.drop(
        columns=columns_to_remove,
        errors="ignore"
    )

    for column in categorical_columns:

        if column in prediction_df.columns:

            prediction_df[column] = (
                prediction_df[column]
                .fillna("Unknown")
                .astype(str)
            )

            freq_map = frequency_maps.get(
                column,
                {}
            )

            prediction_df[column + "_freq"] = (
                prediction_df[column]
                .map(freq_map)
                .fillna(0)
            )

    if (
        encoder is not None
        and len(categorical_columns) > 0
    ):

        existing_categorical = [
            column
            for column in categorical_columns
            if column in prediction_df.columns
        ]

        if existing_categorical:

            prediction_df[existing_categorical] = (
                encoder.transform(
                    prediction_df[existing_categorical]
                )
            )

    prediction_df = prediction_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    prediction_df = prediction_df.fillna(0)

    prediction_df = prediction_df.drop(
        columns=[
            column
            for column in constant_columns
            if column in prediction_df.columns
        ],
        errors="ignore"
    )

    prediction_df = prediction_df.reindex(
        columns=feature_columns,
        fill_value=0
    )

    prediction_df = prediction_df.fillna(0)

    return prediction_df

with st.sidebar:

    st.markdown(
        """
        <div class="filter-header">
            <div class="filter-header-title">Dashboard Filters</div>
            <div class="filter-header-subtitle">Refine the operational view</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if "order date (DateOrders)" in df.columns:

        valid_dates = df["order date (DateOrders)"].dropna()

        if len(valid_dates) > 0:

            min_date = valid_dates.min().date()
            max_date = valid_dates.max().date()

            selected_dates = st.date_input(
                "Order Date",
                value=(min_date, max_date),
                min_value=min_date,
                max_value=max_date
            )

        else:
            selected_dates = None

    else:
        selected_dates = None

    if "Order Region" in df.columns:

        regions = sorted(
            df["Order Region"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_regions = st.multiselect(
            "Order Region",
            regions
        )

    else:
        selected_regions = []

    if "Market" in df.columns:

        markets = sorted(
            df["Market"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_markets = st.multiselect(
            "Market",
            markets
        )

    else:
        selected_markets = []

    if "Shipping Mode" in df.columns:

        shipping_modes = sorted(
            df["Shipping Mode"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_shipping = st.multiselect(
            "Shipping Mode",
            shipping_modes
        )

    else:
        selected_shipping = []

    if "Risk Level" in df.columns:

        risk_levels = sorted(
            df["Risk Level"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_risk = st.multiselect(
            "Risk Level",
            risk_levels
        )

    else:
        selected_risk = []

    if "Customer Segment" in df.columns:

        segments = sorted(
            df["Customer Segment"]
            .dropna()
            .astype(str)
            .unique()
        )

        selected_segments = st.multiselect(
            "Customer Segment",
            segments
        )

    else:
        selected_segments = []
    
filtered = df.copy()

if selected_dates is not None:

    if isinstance(selected_dates, (list, tuple)):

        if len(selected_dates) == 2:

            start_date = pd.Timestamp(selected_dates[0])
            end_date = (
                pd.Timestamp(selected_dates[1])
                + pd.Timedelta(days=1)
            )

            filtered = filtered[
                (
                    filtered["order date (DateOrders)"] >= start_date
                )
                &
                (
                    filtered["order date (DateOrders)"] < end_date
                )
            ]

if selected_regions:

    filtered = filtered[
        filtered["Order Region"]
        .astype(str)
        .isin(selected_regions)
    ]

if selected_markets:

    filtered = filtered[
        filtered["Market"]
        .astype(str)
        .isin(selected_markets)
    ]

if selected_shipping:

    filtered = filtered[
        filtered["Shipping Mode"]
        .astype(str)
        .isin(selected_shipping)
    ]

if selected_risk:

    filtered = filtered[
        filtered["Risk Level"]
        .astype(str)
        .isin(selected_risk)
    ]

if selected_segments:

    filtered = filtered[
        filtered["Customer Segment"]
        .astype(str)
        .isin(selected_segments)
    ]

total_orders = len(filtered)

if "Late_delivery_risk" in filtered.columns:

    risk_events = int(
        pd.to_numeric(
            filtered["Late_delivery_risk"],
            errors="coerce"
        )
        .fillna(0)
        .sum()
    )

else:

    risk_events = 0

if "Actual Delay Days" in filtered.columns:

    actual_delay = pd.to_numeric(
        filtered["Actual Delay Days"],
        errors="coerce"
    )

    delayed_shipments = int(
        (actual_delay > 0).sum()
    )

    average_delay = actual_delay.mean()

else:

    delayed_shipments = 0
    average_delay = 0

if "Product Name" in filtered.columns:

    if "Late_delivery_risk" in filtered.columns:

        at_risk_products = filtered.loc[
            filtered["Late_delivery_risk"] == 1,
            "Product Name"
        ].nunique()

    else:

        at_risk_products = 0

else:

    at_risk_products = 0

if "Actual Delay Days" in filtered.columns:

    on_time_percentage = (
        (actual_delay <= 0).mean() * 100
    )

else:

    on_time_percentage = 0

risk_percentage = (
    risk_events / total_orders * 100
    if total_orders > 0
    else 0
)

st.markdown(
    '<div class="section-title">Operational Overview</div>',
    unsafe_allow_html=True
)

k1, k2, k3, k4, k5 = st.columns(5)

with k1:

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">TOTAL ORDERS</div>
            <div class="kpi-value">{total_orders:,}</div>
            <div class="kpi-change blue">
                Filtered shipments
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k2:

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">DELIVERY RISK</div>
            <div class="kpi-value">{risk_events:,}</div>
            <div class="kpi-change red">
                {risk_percentage:.1f}% of orders
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k3:

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">DELAYED SHIPMENTS</div>
            <div class="kpi-value">{delayed_shipments:,}</div>
            <div class="kpi-change orange">
                Actual delay &gt; 0 days
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k4:

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">ON-TIME DELIVERY</div>
            <div class="kpi-value">{on_time_percentage:.1f}%</div>
            <div class="kpi-change green">
                No positive delay
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with k5:

    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">AVG DELAY</div>
            <div class="kpi-value">{average_delay:.2f}</div>
            <div class="kpi-change purple">
                Days
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown(
    '<div class="section-title">AI Delivery Risk Prediction</div>',
    unsafe_allow_html=True
)

if model_loaded:
    st.caption(
        f"Random Forest • Accuracy: {model_accuracy:.2%} • "
        f"ROC-AUC: {model_auc:.4f} • Threshold: {best_threshold:.2f}"
    )

if model_loaded and rf_model is not None:

    if len(filtered) > 0:

        prediction_col1, prediction_col2 = st.columns(
            [1.35, 1]
        )

        with prediction_col1:

            st.markdown(
                """
                <div class="insight-card">
                    <div class="insight-title">
                        Select Shipment
                    </div>
                    <div class="insight-text">
                        Select an existing shipment to evaluate its
                        predicted late-delivery risk using Random Forest.
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            shipment_options = list(
                range(len(filtered))
            )

            selected_shipment_position = st.selectbox(
                "Shipment Record",
                shipment_options,
                format_func=lambda x: (
                    f"Record {x + 1}"
                )
            )

            selected_shipment = (
                filtered
                .iloc[selected_shipment_position]
                .copy()
            )

            if "Order Id" in selected_shipment.index:

                st.caption(
                    f"Order ID: {selected_shipment['Order Id']}"
                )

        try:

            prediction_input = (
                prepare_shipment_for_prediction(
                    selected_shipment
                )
            )

            risk_probability = float(
                rf_model.predict_proba(
                    prediction_input
                )[0][1]
            )

            prediction = int(
                risk_probability >= best_threshold
            )

            risk_percentage_ai = (
                risk_probability * 100
            )

            if risk_probability >= 0.70:

                risk_category = "HIGH RISK"
                risk_symbol = "🔴"

            elif risk_probability >= 0.40:

                risk_category = "MEDIUM RISK"
                risk_symbol = "🟠"

            else:

                risk_category = "LOW RISK"
                risk_symbol = "🟢"

            with prediction_col2:
                with st.container(border=True):
                    st.markdown("### AI Prediction")

                    metric_col, status_col = st.columns([1.15, 1])

                    with metric_col:
                        st.metric(
                            label="Late-delivery probability",
                            value=f"{risk_percentage_ai:.1f}%"
                        )

                    with status_col:
                        st.markdown(f"**{risk_symbol} {risk_category}**")
                        st.caption(
                            f"Classification threshold: {best_threshold:.2f}"
                        )

                    if prediction == 1:
                        st.warning(
                            "This shipment is classified as **At Risk** "
                            "at the trained classification threshold."
                        )
                    else:
                        st.success(
                            "This shipment is classified as **Lower Risk** "
                            "at the trained classification threshold."
                        )

        except Exception as prediction_error:

            st.error(
                "Unable to generate prediction."
            )

            st.code(
                str(prediction_error)
            )

    else:

        st.info(
            "No shipments are available under the current filters."
        )

else:

    st.warning(
        "Random Forest model is not available. "
        "Run supply_chain_model.py first."
    )

    if not model_loaded:

        st.caption(
            f"Model loading error: "
            f"{model_load_error}"
        )

st.markdown("---")
st.markdown("## AI Risk Explanation")
st.caption(
    "Shipment-level details associated with the current Random Forest prediction."
)

if (
    model_loaded
    and rf_model is not None
    and len(filtered) > 0
    and "prediction" in locals()
    and "risk_percentage_ai" in locals()
    and "risk_category" in locals()
    and "selected_shipment" in locals()
):

    explanation_col1, explanation_col2 = st.columns([1, 1])

    with explanation_col1:

        with st.container(border=True):

            st.markdown("### Prediction Summary")

            st.metric(
                label="Late-delivery Probability",
                value=f"{risk_percentage_ai:.1f}%"
            )

            st.markdown(
                f"**Risk Classification:** {risk_category}"
            )

            st.markdown(
                f"**Classification Threshold:** {best_threshold:.2f}"
            )

            if prediction == 1:

                st.warning(
                    "This shipment is classified as **At Risk** "
                    "at the configured classification threshold."
                )

            else:

                st.success(
                    "This shipment is classified as **Lower Risk** "
                    "at the configured classification threshold."
                )

    with explanation_col2:

        with st.container(border=True):

            st.markdown("### Shipment Details")

            detail_col1, detail_col2 = st.columns(2)

            with detail_col1:

                shipping_mode = (
                    selected_shipment["Shipping Mode"]
                    if "Shipping Mode" in selected_shipment.index
                    else "N/A"
                )

                scheduled_shipping = (
                    selected_shipment["Days for shipment (scheduled)"]
                    if "Days for shipment (scheduled)" in selected_shipment.index
                    else "N/A"
                )

                order_region = (
                    selected_shipment["Order Region"]
                    if "Order Region" in selected_shipment.index
                    else "N/A"
                )

                st.markdown(
                    f"**Shipping Mode**  \n"
                    f"{shipping_mode}"
                )

                st.markdown(
                    f"**Scheduled Shipping**  \n"
                    f"{scheduled_shipping} days"
                )

                st.markdown(
                    f"**Order Region**  \n"
                    f"{order_region}"
                )

            with detail_col2:

                market = (
                    selected_shipment["Market"]
                    if "Market" in selected_shipment.index
                    else "N/A"
                )

                customer_segment = (
                    selected_shipment["Customer Segment"]
                    if "Customer Segment" in selected_shipment.index
                    else "N/A"
                )

                order_country = (
                    selected_shipment["Order Country"]
                    if "Order Country" in selected_shipment.index
                    else "N/A"
                )

                st.markdown(
                    f"**Market**  \n"
                    f"{market}"
                )

                st.markdown(
                    f"**Customer Segment**  \n"
                    f"{customer_segment}"
                )

                st.markdown(
                    f"**Order Country**  \n"
                    f"{order_country}"
                )

    st.info(
        "The shipment details provide context for the prediction. "
        "They are not presented as individual causal explanations "
        "of the Random Forest model output."
    )

else:

    st.info(
        "Select a shipment from the AI Delivery Risk Prediction section "
        "to view its risk explanation."
    )

st.markdown("---")
st.markdown("## Prediction History")
st.caption(
    "Recent shipment-level AI predictions generated during this dashboard session."
)

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if (
    model_loaded
    and rf_model is not None
    and len(filtered) > 0
    and "prediction" in locals()
    and "risk_percentage_ai" in locals()
    and "risk_category" in locals()
    and "selected_shipment" in locals()
):

    if "Order Id" in selected_shipment.index:
        shipment_id = selected_shipment["Order Id"]
    elif "Order Item Id" in selected_shipment.index:
        shipment_id = selected_shipment["Order Item Id"]
    else:
        shipment_id = "Selected Shipment"

    prediction_key = (
        str(shipment_id),
        round(float(risk_percentage_ai), 2)
    )

    existing_keys = [
        (
            str(item["Shipment"]),
            round(float(item["Risk Probability"]), 2)
        )
        for item in st.session_state.prediction_history
    ]

    if prediction_key not in existing_keys:

        st.session_state.prediction_history.append(
            {
                "Shipment": str(shipment_id),
                "Risk Probability": float(risk_percentage_ai),
                "Risk Category": risk_category,
                "Prediction": (
                    "At Risk"
                    if prediction == 1
                    else "Lower Risk"
                ),
                "Threshold": float(best_threshold),
                "Prediction Time": pd.Timestamp.now().strftime(
                    "%d-%m-%Y %H:%M"
                )
            }
        )

if len(st.session_state.prediction_history) > 0:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    history_df = history_df.iloc[::-1].reset_index(drop=True)

    history_df["Risk Probability"] = history_df[
        "Risk Probability"
    ].map(lambda x: f"{x:.1f}%")

    history_df["Threshold"] = history_df[
        "Threshold"
    ].map(lambda x: f"{x:.2f}")

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Shipment": st.column_config.TextColumn(
                "Shipment ID"
            ),
            "Risk Probability": st.column_config.TextColumn(
                "Risk Probability"
            ),
            "Risk Category": st.column_config.TextColumn(
                "Risk Level"
            ),
            "Prediction": st.column_config.TextColumn(
                "Prediction Status"
            ),
            "Threshold": st.column_config.TextColumn(
                "Classification Threshold"
            ),
            "Prediction Time": st.column_config.TextColumn(
                "Prediction Time"
            )
        }
    )

    total_predictions = len(
        st.session_state.prediction_history
    )

    high_risk_predictions = sum(
        1
        for item in st.session_state.prediction_history
        if item["Risk Category"] == "High"
    )

    at_risk_predictions = sum(
        1
        for item in st.session_state.prediction_history
        if item["Prediction"] == "At Risk"
    )

    history_col1, history_col2, history_col3 = st.columns(3)

    with history_col1:
        st.metric(
            "Predictions Generated",
            total_predictions
        )

    with history_col2:
        st.metric(
            "High-Risk Predictions",
            high_risk_predictions
        )

    with history_col3:
        st.metric(
            "At-Risk Shipments",
            at_risk_predictions
        )

else:

    st.info(
        "No prediction history available yet. "
        "Select a shipment and generate an AI prediction."
    )

st.markdown("---")
st.markdown("## Supply Chain Disruption Detection")
st.caption(
    "Identifies shipments showing operational disruption signals "
    "based on delivery delay and shipment performance."
)

required_disruption_columns = [
    "Actual Delay Days",
    "Days for shipment (scheduled)",
    "Shipping Mode",
    "Order Region",
    "Market"
]

available_disruption_columns = [
    col for col in required_disruption_columns
    if col in filtered.columns
]

if (
    "Actual Delay Days" in filtered.columns
    and "Days for shipment (scheduled)" in filtered.columns
):

    disruption_df = filtered.copy()

    disruption_df["Actual Delay Days"] = pd.to_numeric(
        disruption_df["Actual Delay Days"],
        errors="coerce"
    ).fillna(0)

    disruption_df["Days for shipment (scheduled)"] = pd.to_numeric(
        disruption_df["Days for shipment (scheduled)"],
        errors="coerce"
    ).fillna(0)

    def classify_disruption(row):

        actual_delay = row["Actual Delay Days"]
        scheduled_days = row["Days for shipment (scheduled)"]

        # Severe operational delay
        if actual_delay >= 3:
            return "High Disruption"

        # Moderate delay
        elif actual_delay >= 1:
            return "Moderate Disruption"

        # No meaningful delay
        else:
            return "Normal"

    disruption_df["Disruption Status"] = disruption_df.apply(
        classify_disruption,
        axis=1
    )

    high_disruption = (
        disruption_df["Disruption Status"]
        == "High Disruption"
    ).sum()

    moderate_disruption = (
        disruption_df["Disruption Status"]
        == "Moderate Disruption"
    ).sum()

    normal_shipments = (
        disruption_df["Disruption Status"]
        == "Normal"
    ).sum()

    total_disruption = high_disruption + moderate_disruption

    disruption_rate = (
        (total_disruption / len(disruption_df)) * 100
        if len(disruption_df) > 0
        else 0
    )

    disruption_col1, disruption_col2, disruption_col3, disruption_col4 = st.columns(4)

    with disruption_col1:
        st.metric(
            "High Disruption",
            f"{high_disruption:,}"
        )

    with disruption_col2:
        st.metric(
            "Moderate Disruption",
            f"{moderate_disruption:,}"
        )

    with disruption_col3:
        st.metric(
            "Normal Shipments",
            f"{normal_shipments:,}"
        )

    with disruption_col4:
        st.metric(
            "Disruption Rate",
            f"{disruption_rate:.1f}%"
        )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        disruption_counts = (
            disruption_df["Disruption Status"]
            .value_counts()
            .reindex(
                [
                    "High Disruption",
                    "Moderate Disruption",
                    "Normal"
                ],
                fill_value=0
            )
            .reset_index()
        )

        disruption_counts.columns = [
            "Status",
            "Shipments"
        ]

        fig_disruption = px.pie(
            disruption_counts,
            names="Status",
            values="Shipments",
            hole=0.55,
            title="Disruption Status Distribution"
        )

        fig_disruption.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            ),
            legend_title_text="Status"
        )

        st.plotly_chart(
            fig_disruption,
            use_container_width=True
        )

    with chart_col2:

        delay_summary = (
            disruption_df["Actual Delay Days"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        delay_summary.columns = [
            "Delay Days",
            "Shipments"
        ]

        fig_delay = px.bar(
            delay_summary,
            x="Delay Days",
            y="Shipments",
            title="Shipment Delay Distribution"
        )

        fig_delay.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            ),
            xaxis_title="Actual Delay (Days)",
            yaxis_title="Number of Shipments"
        )

        st.plotly_chart(
            fig_delay,
            use_container_width=True
        )

    st.markdown("### Detected Disruptions")

    disrupted_shipments = disruption_df[
        disruption_df["Disruption Status"] != "Normal"
    ].copy()

    display_columns = [
        "Disruption Status",
        "Actual Delay Days",
        "Days for shipment (scheduled)"
    ]

    optional_columns = [
        "Order Id",
        "Shipping Mode",
        "Order Region",
        "Market",
        "Customer Segment"
    ]

    for col in optional_columns:
        if col in disrupted_shipments.columns:
            display_columns.append(col)

    display_columns = [
        col for col in display_columns
        if col in disrupted_shipments.columns
    ]

    if len(disrupted_shipments) > 0:

        disruption_display = disrupted_shipments[
            display_columns
        ].copy()

        disruption_display = disruption_display.sort_values(
            by="Actual Delay Days",
            ascending=False
        )

        st.dataframe(
            disruption_display,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No operational disruptions were detected "
            "within the current filtered shipment data."
        )

else:

    st.info(
        "Disruption detection requires Actual Delay Days "
        "and scheduled shipment duration fields."
    )

st.markdown("---")
st.markdown("## Risk Analytics")
st.caption(
    "Analyses delivery-risk patterns across regions, markets, "
    "shipping modes and customer segments."
)

if "Late_delivery_risk" in filtered.columns and len(filtered) > 0:

    risk_df = filtered.copy()

    risk_df["Late_delivery_risk"] = pd.to_numeric(
        risk_df["Late_delivery_risk"],
        errors="coerce"
    ).fillna(0)

    risk_df["Risk Flag"] = risk_df[
        "Late_delivery_risk"
    ].map({
        1: "At Risk",
        0: "Lower Risk"
    })

    total_shipments = len(risk_df)

    at_risk = (
        risk_df["Late_delivery_risk"] == 1
    ).sum()

    lower_risk = (
        risk_df["Late_delivery_risk"] == 0
    ).sum()

    risk_rate = (
        at_risk / total_shipments * 100
        if total_shipments > 0
        else 0
    )

    risk_col1, risk_col2, risk_col3, risk_col4 = st.columns(4)

    with risk_col1:
        st.metric(
            "Total Shipments",
            f"{total_shipments:,}"
        )

    with risk_col2:
        st.metric(
            "At-Risk Shipments",
            f"{at_risk:,}"
        )

    with risk_col3:
        st.metric(
            "Lower-Risk Shipments",
            f"{lower_risk:,}"
        )

    with risk_col4:
        st.metric(
            "Overall Risk Rate",
            f"{risk_rate:.1f}%"
        )

    if "Order Region" in risk_df.columns:

        region_risk = (
            risk_df.groupby("Order Region")
            .agg(
                Shipments=("Late_delivery_risk", "count"),
                At_Risk=("Late_delivery_risk", "sum")
            )
            .reset_index()
        )

        region_risk["Risk Rate"] = (
            region_risk["At_Risk"]
            / region_risk["Shipments"]
            * 100
        )

        region_risk = region_risk.sort_values(
            "Risk Rate",
            ascending=False
        )

    else:
        region_risk = pd.DataFrame()

    if "Shipping Mode" in risk_df.columns:

        shipping_risk = (
            risk_df.groupby("Shipping Mode")
            .agg(
                Shipments=("Late_delivery_risk", "count"),
                At_Risk=("Late_delivery_risk", "sum")
            )
            .reset_index()
        )

        shipping_risk["Risk Rate"] = (
            shipping_risk["At_Risk"]
            / shipping_risk["Shipments"]
            * 100
        )

        shipping_risk = shipping_risk.sort_values(
            "Risk Rate",
            ascending=False
        )

    else:
        shipping_risk = pd.DataFrame()


    analytics_col1, analytics_col2 = st.columns(2)

    with analytics_col1:

        if not region_risk.empty:

            fig_region_risk = px.bar(
                region_risk.head(10),
                x="Risk Rate",
                y="Order Region",
                orientation="h",
                title="Risk Rate by Region",
                text="Risk Rate"
            )

            fig_region_risk.update_traces(
                texttemplate="%{text:.1f}%",
                textposition="outside"
            )

            fig_region_risk.update_layout(
                margin=dict(
                    l=20,
                    r=40,
                    t=60,
                    b=20
                ),
                xaxis_title="Risk Rate (%)",
                yaxis_title="Order Region"
            )

            st.plotly_chart(
                fig_region_risk,
                use_container_width=True
            )

    with analytics_col2:

        if not shipping_risk.empty:

            fig_shipping_risk = px.scatter(
                shipping_risk,
                x="Shipments",
                y="Risk Rate",
                size="At_Risk",
                hover_name="Shipping Mode",
                title="Shipping Mode Risk Analysis"
            )

            fig_shipping_risk.update_layout(
                margin=dict(
                    l=20,
                    r=20,
                    t=60,
                    b=20
                ),
                xaxis_title="Number of Shipments",
                yaxis_title="Risk Rate (%)"
            )

            st.plotly_chart(
                fig_shipping_risk,
                use_container_width=True
            )


    if "Market" in risk_df.columns:

        market_risk = (
            risk_df.groupby("Market")
            .agg(
                Shipments=("Late_delivery_risk", "count"),
                At_Risk=("Late_delivery_risk", "sum")
            )
            .reset_index()
        )

        market_risk["Risk Rate"] = (
            market_risk["At_Risk"]
            / market_risk["Shipments"]
            * 100
        )

        market_risk = market_risk.sort_values(
            "Risk Rate",
            ascending=False
        )

        fig_market = px.pie(
            market_risk,
            names="Market",
            values="At_Risk",
            hole=0.55,
            title="At-Risk Shipments by Market"
        )

        fig_market.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            )
        )

        st.plotly_chart(
            fig_market,
            use_container_width=True
        )

    st.markdown("### Risk Analytics Summary")

    if not region_risk.empty:

        analytics_table = region_risk.copy()

        analytics_table["Risk Rate"] = (
            analytics_table["Risk Rate"]
            .round(2)
            .astype(str)
            + "%"
        )

        analytics_table = analytics_table.rename(
            columns={
                "Order Region": "Region",
                "Shipments": "Total Shipments",
                "At_Risk": "At-Risk Shipments"
            }
        )

        st.dataframe(
            analytics_table,
            use_container_width=True,
            hide_index=True
        )

else:

    st.info(
        "Risk analytics require the Late_delivery_risk "
        "field in the filtered dataset."
    )

st.markdown("---")
st.markdown("## ML → Streamlit Integration")

st.caption(
    "Live integration between the trained Random Forest model "
    "and the Streamlit shipment-risk prediction interface."
)

integration_col1, integration_col2, integration_col3 = st.columns(3)

# Model status
with integration_col1:

    if model_loaded and rf_model is not None:

        st.success("Model Connected")

        st.markdown(
            "**Random Forest**"
        )

        st.caption(
            "Trained model successfully loaded"
        )

    else:

        st.error("Model Not Connected")

        st.caption(
            "Random Forest model could not be loaded"
        )

with integration_col2:

    if (
        model_loaded
        and rf_model is not None
        and "prediction" in locals()
        and "risk_percentage_ai" in locals()
    ):

        st.success("Prediction Active")

        st.markdown(
            f"**Risk Probability:** "
            f"{risk_percentage_ai:.1f}%"
        )

        st.caption(
            "Prediction generated for selected shipment"
        )

    else:

        st.warning("Waiting for Prediction")

        st.caption(
            "Select a shipment to generate a prediction"
        )

with integration_col3:

    if model_loaded and rf_model is not None:

        st.success("Threshold Active")

        st.markdown(
            f"**Threshold:** {best_threshold:.2f}"
        )

        st.caption(
            "Saved classification threshold"
        )

    else:

        st.warning("Threshold Unavailable")

        st.caption(
            "Model configuration unavailable"
        )

st.markdown("### Prediction Pipeline")

pipeline_col1, pipeline_col2, pipeline_col3, pipeline_col4 = st.columns(4)

with pipeline_col1:

    st.markdown("**01 — Input**")
    st.write("Shipment Data")

with pipeline_col2:

    st.markdown("**02 — Processing**")
    st.write("Feature Preparation")

with pipeline_col3:

    st.markdown("**03 — ML Model**")
    st.write("Random Forest")

with pipeline_col4:

    st.markdown("**04 — Output**")
    st.write("Risk Probability")


if (
    model_loaded
    and rf_model is not None
    and "prediction" in locals()
    and "risk_percentage_ai" in locals()
    and "risk_category" in locals()
):

    st.markdown("### Current ML Prediction")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Risk Probability",
            f"{risk_percentage_ai:.1f}%"
        )

    with result_col2:

        st.metric(
            "Risk Category",
            risk_category
        )

    with result_col3:

        prediction_status = (
            "At Risk"
            if prediction == 1
            else "Lower Risk"
        )

        st.metric(
            "Prediction Status",
            prediction_status
        )

else:

    st.info(
        "The ML prediction output will appear here after "
        "selecting a shipment in the AI Delivery Risk Prediction section."
    )

st.markdown("---")
st.markdown("## Operational Risk Scoring")
st.caption(
    "Converts shipment risk probability and disruption signals "
    "into an operational risk score from 0 to 100."
)

if (
    model_loaded
    and rf_model is not None
    and "risk_percentage_ai" in locals()
    and "prediction" in locals()
    and "risk_category" in locals()
):

    ml_score = float(risk_percentage_ai)

    disruption_adjustment = 0

    if "selected_shipment" in locals():

        if "Actual Delay Days" in selected_shipment.index:

            actual_delay = pd.to_numeric(
                selected_shipment["Actual Delay Days"],
                errors="coerce"
            )

            if pd.notna(actual_delay):

                if actual_delay >= 3:
                    disruption_adjustment = 15

                elif actual_delay >= 1:
                    disruption_adjustment = 8

                else:
                    disruption_adjustment = 0

    operational_risk_score = min(
        100,
        ml_score + disruption_adjustment
    )

    if operational_risk_score >= 70:

        operational_level = "High Risk"

    elif operational_risk_score >= 40:

        operational_level = "Medium Risk"

    else:

        operational_level = "Low Risk"

    score_col1, score_col2, score_col3 = st.columns(3)

    with score_col1:

        st.metric(
            "Operational Risk Score",
            f"{operational_risk_score:.1f}/100"
        )

    with score_col2:

        st.metric(
            "ML Risk Probability",
            f"{ml_score:.1f}%"
        )

    with score_col3:

        st.metric(
            "Risk Level",
            operational_level
        )

    st.markdown("### Risk Score")

    st.progress(
        int(operational_risk_score)
    )

    breakdown_col1, breakdown_col2 = st.columns(2)

    with breakdown_col1:

        with st.container(border=True):

            st.markdown("### Score Breakdown")

            st.write(
                f"**ML Risk Contribution:** "
                f"{ml_score:.1f}"
            )

            st.write(
                f"**Disruption Adjustment:** "
                f"+{disruption_adjustment}"
            )

            st.write(
                f"**Final Risk Score:** "
                f"{operational_risk_score:.1f}/100"
            )

    with breakdown_col2:

        with st.container(border=True):

            st.markdown("### Risk Interpretation")

            if operational_level == "High Risk":

                st.error(
                    "High operational risk detected. "
                    "This shipment should be reviewed."
                )

            elif operational_level == "Medium Risk":

                st.warning(
                    "Moderate operational risk detected. "
                    "This shipment may require monitoring."
                )

            else:

                st.success(
                    "Low operational risk detected. "
                    "No immediate disruption signal identified."
                )

    st.caption(
        "Risk score = Random Forest risk probability with an "
        "additional disruption adjustment based on actual delay."
    )

else:

    st.info(
        "Generate an AI shipment prediction to calculate "
        "the operational risk score."
    )

st.markdown("---")
st.markdown("## Supply Chain Alert System")
st.caption(
    "Generates operational alerts for shipments requiring "
    "attention based on risk score, disruption status and delay."
)

if len(filtered) > 0:

    alert_df = filtered.copy()

    if "Late_delivery_risk" in alert_df.columns:

        alert_df["Late_delivery_risk"] = pd.to_numeric(
            alert_df["Late_delivery_risk"],
            errors="coerce"
        ).fillna(0)

    if "Actual Delay Days" in alert_df.columns:

        alert_df["Actual Delay Days"] = pd.to_numeric(
            alert_df["Actual Delay Days"],
            errors="coerce"
        ).fillna(0)

    def generate_alert(row):

        risk_flag = row.get("Late_delivery_risk", 0)
        delay = row.get("Actual Delay Days", 0)

        if risk_flag == 1 and delay >= 3:
            return "Critical Alert"

        elif risk_flag == 1 and delay >= 1:
            return "High Alert"

        elif risk_flag == 1:
            return "Risk Alert"

        else:
            return "No Alert"

    alert_df["Alert Status"] = alert_df.apply(
        generate_alert,
        axis=1
    )

    critical_alerts = (
        alert_df["Alert Status"] == "Critical Alert"
    ).sum()

    high_alerts = (
        alert_df["Alert Status"] == "High Alert"
    ).sum()

    risk_alerts = (
        alert_df["Alert Status"] == "Risk Alert"
    ).sum()

    total_alerts = (
        critical_alerts
        + high_alerts
        + risk_alerts
    )

    alert_col1, alert_col2, alert_col3, alert_col4 = st.columns(4)

    with alert_col1:

        st.metric(
            "Total Alerts",
            f"{total_alerts:,}"
        )

    with alert_col2:

        st.metric(
            "Critical Alerts",
            f"{critical_alerts:,}"
        )

    with alert_col3:

        st.metric(
            "High Alerts",
            f"{high_alerts:,}"
        )

    with alert_col4:

        st.metric(
            "Risk Alerts",
            f"{risk_alerts:,}"
        )

    alert_summary = (
        alert_df["Alert Status"]
        .value_counts()
        .reindex(
            [
                "Critical Alert",
                "High Alert",
                "Risk Alert",
                "No Alert"
            ],
            fill_value=0
        )
        .reset_index()
    )

    alert_summary.columns = [
        "Alert Status",
        "Shipments"
    ]

    alert_chart_col1, alert_chart_col2 = st.columns(2)

    with alert_chart_col1:

        fig_alert = px.pie(
            alert_summary,
            names="Alert Status",
            values="Shipments",
            hole=0.55,
            title="Alert Distribution"
        )

        fig_alert.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            )
        )

        st.plotly_chart(
            fig_alert,
            use_container_width=True
        )

    with alert_chart_col2:

        priority_summary = alert_summary[
            alert_summary["Alert Status"] != "No Alert"
        ].copy()

        if len(priority_summary) > 0:

            fig_priority = px.bar(
                priority_summary,
                x="Alert Status",
                y="Shipments",
                text="Shipments",
                title="Active Alert Priority"
            )

            fig_priority.update_traces(
                textposition="outside"
            )

            fig_priority.update_layout(
                margin=dict(
                    l=20,
                    r=20,
                    t=60,
                    b=20
                ),
                xaxis_title="Alert Level",
                yaxis_title="Number of Shipments"
            )

            st.plotly_chart(
                fig_priority,
                use_container_width=True
            )

        else:

            st.success(
                "No active alerts detected in the "
                "current filtered shipment data."
            )

    st.markdown("### Active Alerts")

    active_alerts = alert_df[
        alert_df["Alert Status"] != "No Alert"
    ].copy()

    if len(active_alerts) > 0:

        # Sort critical alerts first
        alert_order = {
            "Critical Alert": 1,
            "High Alert": 2,
            "Risk Alert": 3
        }

        active_alerts["Alert Priority"] = (
            active_alerts["Alert Status"]
            .map(alert_order)
        )

        active_alerts = active_alerts.sort_values(
            by=[
                "Alert Priority",
                "Actual Delay Days"
            ],
            ascending=[
                True,
                False
            ]
        )

        # Select useful columns
        alert_display_columns = [
            "Alert Status",
            "Actual Delay Days"
        ]

        optional_alert_columns = [
            "Order Id",
            "Shipping Mode",
            "Order Region",
            "Market",
            "Customer Segment"
        ]

        for column in optional_alert_columns:

            if column in active_alerts.columns:
                alert_display_columns.append(column)

        alert_display_columns = [
            column
            for column in alert_display_columns
            if column in active_alerts.columns
        ]

        alert_display = active_alerts[
            alert_display_columns
        ].copy()

        st.dataframe(
            alert_display,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No active shipment alerts detected."
        )

else:

    st.info(
        "Alert generation requires shipment data "
        "in the current filtered view."
    )

st.markdown("---")
st.markdown("## SLA Monitoring")
st.caption(
    "Monitors shipment performance against scheduled delivery "
    "time and identifies potential SLA breaches."
)

if (
    "Actual Delay Days" in filtered.columns
    and "Days for shipment (scheduled)" in filtered.columns
    and len(filtered) > 0
):

    sla_df = filtered.copy()

    sla_df["Actual Delay Days"] = pd.to_numeric(
        sla_df["Actual Delay Days"],
        errors="coerce"
    ).fillna(0)

    sla_df["Days for shipment (scheduled)"] = pd.to_numeric(
        sla_df["Days for shipment (scheduled)"],
        errors="coerce"
    ).fillna(0)

    def calculate_sla_status(row):

        delay = row["Actual Delay Days"]

        if delay > 0:
            return "SLA Breached"

        elif delay == 0:
            return "SLA Met"

        else:
            return "Ahead of SLA"

    sla_df["SLA Status"] = sla_df.apply(
        calculate_sla_status,
        axis=1
    )

    total_sla_shipments = len(sla_df)

    sla_breached = (
        sla_df["SLA Status"] == "SLA Breached"
    ).sum()

    sla_met = (
        sla_df["SLA Status"] == "SLA Met"
    ).sum()

    ahead_of_sla = (
        sla_df["SLA Status"] == "Ahead of SLA"
    ).sum()

    sla_compliance = (
        sla_met + ahead_of_sla
    ) / total_sla_shipments * 100

    sla_col1, sla_col2, sla_col3, sla_col4 = st.columns(4)

    with sla_col1:

        st.metric(
            "SLA Shipments",
            f"{total_sla_shipments:,}"
        )

    with sla_col2:

        st.metric(
            "SLA Met",
            f"{sla_met:,}"
        )

    with sla_col3:

        st.metric(
            "SLA Breached",
            f"{sla_breached:,}"
        )

    with sla_col4:

        st.metric(
            "SLA Compliance",
            f"{sla_compliance:.1f}%"
        )

    sla_summary = (
        sla_df["SLA Status"]
        .value_counts()
        .reindex(
            [
                "SLA Breached",
                "SLA Met",
                "Ahead of SLA"
            ],
            fill_value=0
        )
        .reset_index()
    )

    sla_summary.columns = [
        "SLA Status",
        "Shipments"
    ]

    sla_chart_col1, sla_chart_col2 = st.columns(2)

    with sla_chart_col1:

        fig_sla = px.pie(
            sla_summary,
            names="SLA Status",
            values="Shipments",
            hole=0.55,
            title="SLA Performance Distribution"
        )

        fig_sla.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            )
        )

        st.plotly_chart(
            fig_sla,
            use_container_width=True
        )

    with sla_chart_col2:

        delay_distribution = (
            sla_df["Actual Delay Days"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        delay_distribution.columns = [
            "Delay Days",
            "Shipments"
        ]

        fig_sla_delay = px.area(
            delay_distribution,
            x="Delay Days",
            y="Shipments",
            title="SLA Delay Trend"
        )

        fig_sla_delay.update_layout(
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            ),
            xaxis_title="Actual Delay (Days)",
            yaxis_title="Shipments"
        )

        st.plotly_chart(
            fig_sla_delay,
            use_container_width=True
        )

    st.markdown("### SLA Breach Monitoring")

    breached_shipments = sla_df[
        sla_df["SLA Status"] == "SLA Breached"
    ].copy()

    if len(breached_shipments) > 0:

        breached_shipments = breached_shipments.sort_values(
            by="Actual Delay Days",
            ascending=False
        )

        sla_display_columns = [
            "SLA Status",
            "Actual Delay Days",
            "Days for shipment (scheduled)"
        ]

        optional_sla_columns = [
            "Order Id",
            "Shipping Mode",
            "Order Region",
            "Market",
            "Customer Segment"
        ]

        for column in optional_sla_columns:

            if column in breached_shipments.columns:
                sla_display_columns.append(column)

        sla_display_columns = [
            column
            for column in sla_display_columns
            if column in breached_shipments.columns
        ]

        st.dataframe(
            breached_shipments[
                sla_display_columns
            ],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No SLA breaches detected in the current "
            "filtered shipment data."
        )

else:

    st.info(
        "SLA monitoring requires Actual Delay Days and "
        "scheduled shipment duration fields."
    )

st.markdown("---")
st.markdown("## Scenario Analysis")
st.caption(
    "Simulates different shipment conditions to compare "
    "potential delivery-risk outcomes."
)

if (
    model_loaded
    and rf_model is not None
    and "selected_shipment" in locals()
    and "risk_percentage_ai" in locals()
):

    scenario_col1, scenario_col2 = st.columns([1, 1])

    with scenario_col1:

        st.markdown("### Scenario Controls")

        scenario_shipping_mode = st.selectbox(
            "Shipping Mode",
            options=(
                list(filtered["Shipping Mode"].dropna().unique())
                if "Shipping Mode" in filtered.columns
                else ["Current"]
            ),
            key="scenario_shipping_mode"
        )

        scenario_delay = st.slider(
            "Expected Additional Delay (Days)",
            min_value=0,
            max_value=5,
            value=0,
            step=1,
            key="scenario_delay"
        )

        scenario_risk_adjustment = st.slider(
            "Operational Risk Adjustment (%)",
            min_value=0,
            max_value=20,
            value=0,
            step=1,
            key="scenario_risk_adjustment"
        )

    current_risk = float(risk_percentage_ai)

    shipping_adjustment = 0

    current_shipping = (
        selected_shipment["Shipping Mode"]
        if "Shipping Mode" in selected_shipment.index
        else None
    )

    if (
        current_shipping is not None
        and scenario_shipping_mode != current_shipping
    ):
        shipping_adjustment = 5

    delay_adjustment = scenario_delay * 5

    scenario_risk = (
        current_risk
        + delay_adjustment
        + scenario_risk_adjustment
        + shipping_adjustment
    )

    scenario_risk = min(
        100,
        scenario_risk
    )

    if scenario_risk >= 70:

        scenario_category = "High Risk"

    elif scenario_risk >= 40:

        scenario_category = "Medium Risk"

    else:

        scenario_category = "Low Risk"

    with scenario_col2:

        st.markdown("### Scenario Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:

            st.metric(
                "Current Risk",
                f"{current_risk:.1f}%"
            )

        with result_col2:

            risk_difference = scenario_risk - current_risk

            st.metric(
                "Scenario Risk",
                f"{scenario_risk:.1f}%",
                delta=f"{risk_difference:+.1f}%"
            )

        st.markdown(
            f"**Scenario Classification:** "
            f"{scenario_category}"
        )

        st.progress(
            int(scenario_risk)
        )

    st.markdown("### Current vs Scenario")

    comparison_df = pd.DataFrame(
        {
            "Condition": [
                "Current Shipment",
                "Scenario"
            ],
            "Risk Probability": [
                current_risk,
                scenario_risk
            ]
        }
    )

    fig_scenario = px.bar(
        comparison_df,
        x="Condition",
        y="Risk Probability",
        text="Risk Probability",
        title="Risk Comparison"
    )

    fig_scenario.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig_scenario.update_layout(
        yaxis_title="Risk Probability (%)",
        xaxis_title="",
        yaxis_range=[
            0,
            max(100, scenario_risk + 10)
        ],
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=20
        )
    )

    st.plotly_chart(
        fig_scenario,
        use_container_width=True
    )

    if scenario_risk > current_risk:

        st.warning(
            f"The simulated scenario increases the estimated "
            f"operational risk by {risk_difference:.1f} percentage points."
        )

    elif scenario_risk < current_risk:

        st.success(
            f"The simulated scenario reduces the estimated "
            f"operational risk by {abs(risk_difference):.1f} percentage points."
        )

    else:

        st.info(
            "The simulated scenario does not change the "
            "estimated operational risk."
        )

    st.caption(
        "Scenario analysis is a what-if simulation layer. "
        "It does not retrain or modify the Random Forest model."
    )

else:

    st.info(
        "Select a shipment and generate an AI prediction "
        "to use Scenario Analysis."
    )

st.markdown("---")
st.markdown("## Audit Logs")
st.caption(
    "Session-level record of AI predictions, risk assessments "
    "and operational events generated in the dashboard."
)

if "audit_logs" not in st.session_state:
    st.session_state.audit_logs = []

if (
    model_loaded
    and rf_model is not None
    and "selected_shipment" in locals()
    and "prediction" in locals()
    and "risk_percentage_ai" in locals()
):

    if "Order Id" in selected_shipment.index:
        audit_shipment_id = selected_shipment["Order Id"]

    elif "Order Item Id" in selected_shipment.index:
        audit_shipment_id = selected_shipment["Order Item Id"]

    else:
        audit_shipment_id = "Selected Shipment"

    audit_key = (
        str(audit_shipment_id),
        round(float(risk_percentage_ai), 2)
    )

    existing_audit_keys = [
        (
            str(log["Shipment"]),
            round(float(log["Risk Probability"]), 2)
        )
        for log in st.session_state.audit_logs
        if "Shipment" in log
        and "Risk Probability" in log
    ]

    if audit_key not in existing_audit_keys:

        st.session_state.audit_logs.append(
            {
                "Timestamp": pd.Timestamp.now().strftime(
                    "%d-%m-%Y %H:%M:%S"
                ),
                "Event": "AI Risk Prediction",
                "Shipment": str(audit_shipment_id),
                "Risk Probability": float(
                    risk_percentage_ai
                ),
                "Risk Category": risk_category,
                "Status": (
                    "At Risk"
                    if prediction == 1
                    else "Lower Risk"
                )
            }
        )

if len(st.session_state.audit_logs) > 0:

    audit_df = pd.DataFrame(
        st.session_state.audit_logs
    )

    audit_df = audit_df.iloc[::-1].reset_index(
        drop=True
    )

    total_events = len(audit_df)

    at_risk_events = (
        audit_df["Status"] == "At Risk"
    ).sum()

    high_risk_events = (
        audit_df["Risk Category"] == "High"
    ).sum()

    audit_col1, audit_col2, audit_col3 = st.columns(3)

    with audit_col1:

        st.metric(
            "Total Audit Events",
            f"{total_events:,}"
        )

    with audit_col2:

        st.metric(
            "At-Risk Events",
            f"{at_risk_events:,}"
        )

    with audit_col3:

        st.metric(
            "High-Risk Events",
            f"{high_risk_events:,}"
        )

    st.markdown("### Activity Log")

    st.dataframe(
        audit_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Timestamp": st.column_config.TextColumn(
                "Timestamp"
            ),
            "Event": st.column_config.TextColumn(
                "Event"
            ),
            "Shipment": st.column_config.TextColumn(
                "Shipment ID"
            ),
            "Risk Probability": st.column_config.NumberColumn(
                "Risk Probability (%)",
                format="%.1f"
            ),
            "Risk Category": st.column_config.TextColumn(
                "Risk Category"
            ),
            "Status": st.column_config.TextColumn(
                "Status"
            )
        }
    )

    if st.button(
        "Clear Audit Logs",
        key="clear_audit_logs"
    ):

        st.session_state.audit_logs = []

        st.rerun()

else:

    st.info(
        "No audit events recorded yet. "
        "Generate an AI prediction to create an audit entry."
    )

st.caption(
    "Audit logs are maintained for the current Streamlit "
    "session and are not persisted to an external database."
)

st.markdown(
    '<div class="section-title">Delivery Risk Trend</div>',
    unsafe_allow_html=True
)


if (
    "order date (DateOrders)" in filtered.columns
    and "Late_delivery_risk" in filtered.columns
):

    trend_df = filtered.copy()

    trend_df["Date"] = (
        trend_df["order date (DateOrders)"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        trend_df
        .groupby("Date")
        .agg(
            Total_Orders=("Late_delivery_risk", "count"),
            Risk_Events=("Late_delivery_risk", "sum")
        )
        .reset_index()
    )

    monthly["Risk_Percentage"] = (
        monthly["Risk_Events"]
        / monthly["Total_Orders"]
        * 100
    )

    fig_trend = go.Figure()

    fig_trend.add_trace(
        go.Scatter(
            x=monthly["Date"],
            y=monthly["Risk_Percentage"],
            mode="lines+markers",
            name="Risk %",
            line=dict(
                color="#D64B4B",
                width=3
            ),
            marker=dict(
                size=7
            )
        )
    )

    fig_trend.update_layout(
        height=370,
        margin=dict(
            l=20,
            r=20,
            t=30,
            b=20
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis_title="Month",
        yaxis_title="Risk Percentage",
        hovermode="x unified",
        font=dict(
            family="Inter"
        )
    )

    st.plotly_chart(
        fig_trend,
        width="stretch"
    )

col1, col2 = st.columns(2)

with col1:

    st.markdown(
        '<div class="section-title">Regional Risk Exposure</div>',
        unsafe_allow_html=True
    )

    if (
        "Order Region" in filtered.columns
        and "Late_delivery_risk" in filtered.columns
    ):

        region_df = (
            filtered
            .groupby("Order Region")
            .agg(
                Risk_Events=("Late_delivery_risk", "sum"),
                Orders=("Late_delivery_risk", "count")
            )
            .reset_index()
        )

        region_df["Risk_Percentage"] = (
            region_df["Risk_Events"]
            / region_df["Orders"]
            * 100
        )

        region_df = (
            region_df
            .sort_values(
                "Risk_Percentage",
                ascending=False
            )
            .head(10)
        )

        fig_region = px.bar(
            region_df,
            x="Risk_Percentage",
            y="Order Region",
            orientation="h",
            text=region_df["Risk_Percentage"].round(1),
            labels={
                "Risk_Percentage": "Risk %",
                "Order Region": ""
            }
        )

        fig_region.update_traces(
            marker_color="#E77D3E",
            texttemplate="%{text}%",
            textposition="outside"
        )

        fig_region.update_layout(
            height=400,
            margin=dict(
                l=10,
                r=30,
                t=20,
                b=20
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            showlegend=False
        )

        st.plotly_chart(
            fig_region,
            width="stretch"
        )

with col2:

    st.markdown(
        '<div class="section-title">Delivery Risk Distribution</div>',
        unsafe_allow_html=True
    )

    if "Late_delivery_risk" in filtered.columns:

        risk_counts = (
            filtered["Late_delivery_risk"]
            .value_counts()
            .rename_axis("Risk")
            .reset_index(name="Orders")
        )

        risk_counts["Risk"] = (
            risk_counts["Risk"]
            .map({
                0: "Low / No Risk",
                1: "At Risk"
            })
            .fillna("Unknown")
        )

        fig_risk = px.pie(
            risk_counts,
            names="Risk",
            values="Orders",
            hole=0.62
        )

        fig_risk.update_traces(
            textinfo="percent+label",
            marker=dict(
                colors=[
                    "#2E9B72",
                    "#D64B4B"
                ]
            )
        )

        fig_risk.update_layout(
            height=400,
            margin=dict(
                l=10,
                r=10,
                t=20,
                b=20
            ),
            paper_bgcolor="white",
            showlegend=True
        )

        st.plotly_chart(
            fig_risk,
            width="stretch"
        )

st.markdown(
    '<div class="section-title">Shipping Mode Analysis</div>',
    unsafe_allow_html=True
)


if (
    "Shipping Mode" in filtered.columns
    and "Late_delivery_risk" in filtered.columns
):

    shipping_df = (
        filtered
        .groupby("Shipping Mode")
        .agg(
            Orders=("Late_delivery_risk", "count"),
            Risk=("Late_delivery_risk", "sum")
        )
        .reset_index()
    )

    shipping_df["Risk Rate"] = (
        shipping_df["Risk"]
        / shipping_df["Orders"]
        * 100
    )

    fig_shipping = px.bar(
        shipping_df,
        x="Shipping Mode",
        y="Risk Rate",
        color="Shipping Mode",
        text=shipping_df["Risk Rate"].round(1),
        labels={
            "Risk Rate": "Delivery Risk (%)"
        }
    )

    fig_shipping.update_traces(
        texttemplate="%{text}%",
        textposition="outside"
    )

    fig_shipping.update_layout(
        height=390,
        margin=dict(
            l=20,
            r=20,
            t=20,
            b=20
        ),
        paper_bgcolor="white",
        plot_bgcolor="white",
        showlegend=False
    )

    st.plotly_chart(
        fig_shipping,
        width="stretch"
    )

col3, col4 = st.columns(2)

with col3:

    st.markdown(
        '<div class="section-title">Actual Delay Distribution</div>',
        unsafe_allow_html=True
    )

    if "Actual Delay Days" in filtered.columns:

        delay_df = filtered.copy()

        delay_df["Actual Delay Days"] = pd.to_numeric(
            delay_df["Actual Delay Days"],
            errors="coerce"
        )

        delay_df = delay_df.dropna(
            subset=["Actual Delay Days"]
        )

        fig_delay = px.histogram(
            delay_df,
            x="Actual Delay Days",
            nbins=15,
            marginal="box"
        )

        fig_delay.update_traces(
            marker_color="#7B61A8"
        )

        fig_delay.update_layout(
            height=390,
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Actual Delay Days",
            yaxis_title="Number of Orders"
        )

        st.plotly_chart(
            fig_delay,
            width="stretch"
        )

with col4:

    st.markdown(
        '<div class="section-title">Product Category Risk</div>',
        unsafe_allow_html=True
    )

    if (
        "Category Name" in filtered.columns
        and "Late_delivery_risk" in filtered.columns
    ):

        category_df = (
            filtered
            .groupby("Category Name")
            .agg(
                Risk=("Late_delivery_risk", "sum"),
                Orders=("Late_delivery_risk", "count")
            )
            .reset_index()
        )

        category_df["Risk Rate"] = (
            category_df["Risk"]
            / category_df["Orders"]
            * 100
        )

        category_df = (
            category_df
            .sort_values(
                "Risk Rate",
                ascending=False
            )
            .head(10)
        )

        fig_category = px.bar(
            category_df,
            x="Risk Rate",
            y="Category Name",
            orientation="h",
            text=category_df["Risk Rate"].round(1)
        )

        fig_category.update_traces(
            marker_color="#3187A8",
            texttemplate="%{text}%",
            textposition="outside"
        )

        fig_category.update_layout(
            height=390,
            margin=dict(
                l=10,
                r=30,
                t=20,
                b=20
            ),
            paper_bgcolor="white",
            plot_bgcolor="white",
            xaxis_title="Risk %",
            yaxis_title=""
        )

        st.plotly_chart(
            fig_category,
            width="stretch"
        )

st.markdown(
    '<div class="section-title">Geographic Delivery Risk</div>',
    unsafe_allow_html=True
)


if (
    "Latitude" in filtered.columns
    and "Longitude" in filtered.columns
    and "Late_delivery_risk" in filtered.columns
):

    map_df = filtered.copy()

    map_df["Latitude"] = pd.to_numeric(
        map_df["Latitude"],
        errors="coerce"
    )

    map_df["Longitude"] = pd.to_numeric(
        map_df["Longitude"],
        errors="coerce"
    )

    map_df = map_df.dropna(
        subset=["Latitude", "Longitude"]
    )

    # Keep map responsive
    if len(map_df) > 8000:

        map_df = map_df.sample(
            8000,
            random_state=42
        )

    fig_map = px.scatter_map(
        map_df,
        lat="Latitude",
        lon="Longitude",
        color="Late_delivery_risk",
        size="Late_delivery_risk",
        hover_name=(
            "Order Region"
            if "Order Region" in map_df.columns
            else None
        ),
        zoom=1,
        height=470,
        color_continuous_scale=[
            "#2E9B72",
            "#E3A008",
            "#D64B4B"
        ]
    )

    fig_map.update_layout(
        map_style="carto-positron",
        margin=dict(
            l=0,
            r=0,
            t=0,
            b=0
        )
    )

    st.plotly_chart(
        fig_map,
        width="stretch"
    )

col5, col6 = st.columns(2)

with col5:

    st.markdown(
        '<div class="section-title">Risk Alerts</div>',
        unsafe_allow_html=True
    )

    alerts = []

    if risk_percentage >= 60:

        alerts.append(
            (
                "High Delivery Risk",
                f"Risk exposure has reached {risk_percentage:.1f}% of filtered orders."
            )
        )

    elif risk_percentage >= 45:

        alerts.append(
            (
                "Elevated Delivery Risk",
                f"{risk_percentage:.1f}% of filtered orders are classified as at risk."
            )
        )

    if average_delay > 1:

        alerts.append(
            (
                "Delay Pressure",
                f"Average actual delay is {average_delay:.2f} days."
            )
        )

    if delayed_shipments > 0:

        alerts.append(
            (
                "Delayed Shipments",
                f"{delayed_shipments:,} shipments show positive actual delay."
            )
        )

    if not alerts:

        alerts.append(
            (
                "No Major Alerts",
                "Current filters do not show a significant delivery-risk signal."
            )
        )

    for title, message in alerts:

        st.markdown(
            f"""
            <div class="alert-card">
                <div class="alert-title">⚠ {title}</div>
                <div class="alert-text">{message}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

with col6:

    st.markdown(
        '<div class="section-title">Key Insights</div>',
        unsafe_allow_html=True
    )

    if len(filtered) > 0:

        # Highest risk region
        if (
            "Order Region" in filtered.columns
            and "Late_delivery_risk" in filtered.columns
        ):

            region_insight = (
                filtered
                .groupby("Order Region")["Late_delivery_risk"]
                .mean()
                .sort_values(ascending=False)
            )

            if len(region_insight) > 0:

                top_region = region_insight.index[0]

                top_region_rate = (
                    region_insight.iloc[0] * 100
                )

                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="insight-title">
                            Highest Regional Risk
                        </div>
                        <div class="insight-text">
                            {top_region} has the highest observed
                            delivery-risk rate at
                            {top_region_rate:.1f}%.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        if (
            "Shipping Mode" in filtered.columns
            and "Late_delivery_risk" in filtered.columns
        ):

            mode_insight = (
                filtered
                .groupby("Shipping Mode")["Late_delivery_risk"]
                .mean()
                .sort_values(ascending=False)
            )

            if len(mode_insight) > 0:

                top_mode = mode_insight.index[0]

                top_mode_rate = (
                    mode_insight.iloc[0] * 100
                )

                st.markdown(
                    f"""
                    <div class="insight-card">
                        <div class="insight-title">
                            Shipping Mode Signal
                        </div>
                        <div class="insight-text">
                            {top_mode} shows the highest observed
                            risk rate at
                            {top_mode_rate:.1f}%.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        st.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-title">
                    Average Delivery Delay
                </div>
                <div class="insight-text">
                    The filtered dataset records an average
                    actual delay of {average_delay:.2f} days.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown(
    '<div class="section-title">Filtered Shipment Data</div>',
    unsafe_allow_html=True
)

visible_rows = min(len(filtered), 500)

st.caption(
    f"Showing {visible_rows:,} of {len(filtered):,} filtered records"
)

st.dataframe(
    filtered.head(500),
    width="stretch",
    height=460,
    hide_index=True
)

st.markdown(
    """
    <div class="footer">
        Real-Time Supply Chain Disruption Tracker 
        <br>
        
    </div>
    """,
    unsafe_allow_html=True
)
