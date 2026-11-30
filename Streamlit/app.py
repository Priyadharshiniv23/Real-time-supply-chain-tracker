import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

df = pd.read_csv(
    "data/DataCoSupplyChainDataset_Last_58000.csv",
    encoding="latin1",
    low_memory=False
)

filtered_df = df.copy()

page = st.sidebar.selectbox(
    "Select Page",
    [
        "📊 Dashboard",
        "📦 Delivery Analysis",
        "🌍 Geographic Analysis",
        "🤖 ML Prediction",
        "📈 Model Performance",
        "📋 Data Explorer"
    ]
)

if page == "📊 Dashboard":

    st.title("Supply Chain Risk Dashboard")

    st.caption(
        "Delivery performance, operational risk and disruption trends"
    )

    total_orders = len(filtered_df)

    late_orders = int(
        filtered_df["Late_delivery_risk"].sum()
    )

    on_time_orders = total_orders - late_orders

    late_risk_percentage = (
        late_orders / total_orders * 100
        if total_orders > 0 else 0
    )

    average_delay = filtered_df["Actual Delay Days"].mean()

    total_sales = filtered_df["Sales"].sum()

    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric(
            "Total Orders",
            f"{total_orders:,}"
        )

    with col2:
        st.metric(
            "Late Orders",
            f"{late_orders:,}"
        )

    with col3:
        st.metric(
            "Late Risk",
            f"{late_risk_percentage:.1f}%"
        )

    with col4:
        st.metric(
            "Average Delay",
            f"{average_delay:.2f} days"
        )

    with col5:
        st.metric(
            "Total Sales",
            f"${total_sales:,.0f}"
        )

    st.divider()

    st.subheader("Delivery Performance")

    col1, col2 = st.columns(2)

    with col1:

        delivery_data = pd.DataFrame({
            "Status": [
                "On-Time",
                "Late"
            ],
            "Orders": [
                on_time_orders,
                late_orders
            ]
        })

        fig_delivery = px.pie(
            delivery_data,
            names="Status",
            values="Orders",
            hole=0.55,
            title="Delivery Status"
        )

        fig_delivery.update_traces(
            textinfo="percent+label",
            hovertemplate=(
                "%{label}<br>"
                "Orders: %{value:,}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )

        fig_delivery.update_layout(
            height=380,
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5
            )
        )

        st.plotly_chart(
            fig_delivery,
            width="stretch"
        )

    with col2:

        risk_counts = (
            filtered_df["Risk Level"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Level",
            "Orders"
        ]

        fig_risk = px.pie(
            risk_counts,
            names="Risk Level",
            values="Orders",
            hole=0.55,
            title="Risk Distribution"
        )

        fig_risk.update_traces(
            textinfo="percent+label",
            hovertemplate=(
                "%{label}<br>"
                "Orders: %{value:,}<br>"
                "Share: %{percent}"
                "<extra></extra>"
            )
        )

        fig_risk.update_layout(
            height=380,
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=20
            ),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.15,
                xanchor="center",
                x=0.5
            )
        )

        st.plotly_chart(
            fig_risk,
            width="stretch"
        )

    st.divider()

    st.subheader("Operational Risk Analysis")

    col1, col2 = st.columns(2)

    with col1:

        shipping_risk = (
            filtered_df
            .groupby("Shipping Mode")
            ["Late_delivery_risk"]
            .mean()
            .reset_index()
        )

        shipping_risk["Late Risk %"] = (
            shipping_risk["Late_delivery_risk"] * 100
        )

        shipping_risk = shipping_risk.sort_values(
            "Late Risk %",
            ascending=True
        )

        fig_shipping = px.bar(
            shipping_risk,
            x="Late Risk %",
            y="Shipping Mode",
            orientation="h",
            text="Late Risk %",
            title="Risk by Shipping Mode"
        )

        fig_shipping.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig_shipping.update_layout(
            height=400,
            margin=dict(
                l=20,
                r=40,
                t=60,
                b=20
            ),
            xaxis_title="Late Risk (%)",
            yaxis_title="",
            showlegend=False
        )

        st.plotly_chart(
            fig_shipping,
            width="stretch"
        )

    with col2:

        market_risk = (
            filtered_df
            .groupby("Market")
            ["Late_delivery_risk"]
            .mean()
            .reset_index()
        )

        market_risk["Late Risk %"] = (
            market_risk["Late_delivery_risk"] * 100
        )

        market_risk = market_risk.sort_values(
            "Late Risk %",
            ascending=True
        )

        fig_market = px.bar(
            market_risk,
            x="Late Risk %",
            y="Market",
            orientation="h",
            text="Late Risk %",
            title="Risk by Market"
        )

        fig_market.update_traces(
            texttemplate="%{text:.1f}%",
            textposition="outside"
        )

        fig_market.update_layout(
            height=400,
            margin=dict(
                l=20,
                r=40,
                t=60,
                b=20
            ),
            xaxis_title="Late Risk (%)",
            yaxis_title="",
            showlegend=False
        )

        st.plotly_chart(
            fig_market,
            width="stretch"
        )

    st.divider()

    st.subheader("Delivery Risk Trend")

    monthly_risk = (
        filtered_df
        .groupby(
            ["Order Year", "Order Month"]
        )
        .agg(
            Total_Orders=(
                "Late_delivery_risk",
                "count"
            ),
            Late_Orders=(
                "Late_delivery_risk",
                "sum"
            )
        )
        .reset_index()
    )

    monthly_risk["Late Risk %"] = (
        monthly_risk["Late_Orders"]
        / monthly_risk["Total_Orders"]
        * 100
    )

    monthly_risk["Month"] = (
        monthly_risk["Order Year"].astype(str)
        + "-"
        + monthly_risk["Order Month"]
        .astype(str)
        .str.zfill(2)
    )

    fig_monthly = px.line(
        monthly_risk,
        x="Month",
        y="Late Risk %",
        markers=True,
        title="Monthly Late Delivery Risk"
    )

    fig_monthly.update_traces(
        line=dict(width=3),
        marker=dict(size=8),
        hovertemplate=(
            "Month: %{x}<br>"
            "Late Risk: %{y:.1f}%"
            "<extra></extra>"
        )
    )

    fig_monthly.update_layout(
        height=420,
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=40
        ),
        xaxis_title="Month",
        yaxis_title="Late Risk (%)",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig_monthly,
        width="stretch"
    )

    st.divider()

    st.subheader("Regional Risk Analysis")

    region_risk = (
        filtered_df
        .groupby("Order Region")
        .agg(
            Orders=(
                "Late_delivery_risk",
                "count"
            ),
            Late_Orders=(
                "Late_delivery_risk",
                "sum"
            )
        )
        .reset_index()
    )

    region_risk["Late Risk %"] = (
        region_risk["Late_Orders"]
        / region_risk["Orders"]
        * 100
    )

    region_risk = region_risk.sort_values(
        "Late Risk %",
        ascending=True
    )

    fig_region = px.bar(
        region_risk,
        x="Late Risk %",
        y="Order Region",
        orientation="h",
        text="Late Risk %",
        title="Late Delivery Risk by Region"
    )

    fig_region.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig_region.update_layout(
        height=500,
        margin=dict(
            l=20,
            r=40,
            t=60,
            b=20
        ),
        xaxis_title="Late Risk (%)",
        yaxis_title="",
        showlegend=False
    )

    st.plotly_chart(
        fig_region,
        width="stretch"
    )

    st.divider()

    st.subheader("Top 10 Countries by Delivery Risk")

    country_risk = (
        filtered_df
        .groupby("Order Country")
        .agg(
            Orders=(
                "Late_delivery_risk",
                "count"
            ),
            Late_Orders=(
                "Late_delivery_risk",
                "sum"
            )
        )
        .reset_index()
    )

    country_risk["Late Risk %"] = (
        country_risk["Late_Orders"]
        / country_risk["Orders"]
        * 100
    )

    country_risk = (
        country_risk
        .sort_values(
            "Late Risk %",
            ascending=False
        )
        .head(10)
        .sort_values(
            "Late Risk %",
            ascending=True
        )
    )

    fig_country = px.bar(
        country_risk,
        x="Late Risk %",
        y="Order Country",
        orientation="h",
        text="Late Risk %",
        title="Highest Late Delivery Risk Countries"
    )

    fig_country.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig_country.update_layout(
        height=500,
        margin=dict(
            l=20,
            r=40,
            t=60,
            b=20
        ),
        xaxis_title="Late Risk (%)",
        yaxis_title="",
        showlegend=False
    )

    st.plotly_chart(
        fig_country,
        width="stretch"
    )