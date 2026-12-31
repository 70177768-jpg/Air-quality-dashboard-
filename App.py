
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------
st.set_page_config(
    page_title="Air Quality Dashboard",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 Air Quality Analysis Dashboard")
st.write("Interactive analysis of air pollution and environmental data.")

# --------------------------------
# LOAD DATA
# --------------------------------
@st.cache_data
def load_data(file):
    df = pd.read_csv(file)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Convert numerical columns
    for col in df.columns:
        if col not in ["Date", "Time", "DateTime"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Replace missing-value marker
    df.replace(-200, np.nan, inplace=True)

    # Create datetime column
    if "DateTime" not in df.columns:
        if "Date" in df.columns and "Time" in df.columns:
            df["DateTime"] = pd.to_datetime(
                df["Date"].astype(str) + " " +
                df["Time"].astype(str),
                dayfirst=True,
                errors="coerce"
            )

    return df


uploaded_file = st.file_uploader(
    "Upload Air Quality CSV Dataset",
    type=["csv"]
)

if uploaded_file is not None:

    df = load_data(uploaded_file)

    # --------------------------------
    # SIDEBAR FILTERS
    # --------------------------------
    st.sidebar.header("Dashboard Filters")

    filtered_df = df.copy()

    if "DateTime" in df.columns:
        dates = df["DateTime"].dropna()

        if not dates.empty:
            date_range = st.sidebar.date_input(
                "Select Date Range",
                value=(dates.min().date(), dates.max().date())
            )

            if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                start, end = date_range
                filtered_df = filtered_df[
                    filtered_df["DateTime"].dt.date.between(start, end)
                ]

    numeric_cols = filtered_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    if not numeric_cols:
        st.error("No numerical columns found in the dataset.")
        st.stop()

    selected_column = st.sidebar.selectbox(
        "Select Pollution Parameter",
        numeric_cols
    )

    values = filtered_df[selected_column].dropna()

    if not values.empty:
        value_range = st.sidebar.slider(
            "Numerical Range",
            float(values.min()),
            float(values.max()),
            (float(values.min()), float(values.max()))
        )

        filtered_df = filtered_df[
            filtered_df[selected_column].between(
                value_range[0], value_range[1]
            )
        ]

    categorical_cols = filtered_df.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    if categorical_cols:
        category_col = st.sidebar.selectbox(
            "Select Category",
            categorical_cols
        )

        categories = filtered_df[category_col].dropna().unique().tolist()

        selected_categories = st.sidebar.multiselect(
            "Choose Categories",
            categories,
            default=categories
        )

        filtered_df = filtered_df[
            filtered_df[category_col].isin(selected_categories)
        ]

    search = st.sidebar.text_input("Search Dataset")

    if search:
        mask = filtered_df.astype(str).apply(
            lambda x: x.str.contains(search, case=False, na=False)
        ).any(axis=1)

        filtered_df = filtered_df[mask]

    if st.sidebar.button("Reset Filters"):
        st.rerun()

    # --------------------------------
    # KPI CARDS
    # --------------------------------
    st.header("Key Performance Indicators")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Records", len(filtered_df))

    c2.metric(
        "Average",
        round(filtered_df[selected_column].mean(), 2)
    )

    c3.metric(
        "Maximum",
        round(filtered_df[selected_column].max(), 2)
    )

    c4.metric(
        "Minimum",
        round(filtered_df[selected_column].min(), 2)
    )

    st.divider()

    # --------------------------------
    # PIE CHART
    # --------------------------------
    st.header("1. Pie Chart")

    pie_col = st.selectbox(
        "Select Pie Category",
        categorical_cols,
        key="pie"
    ) if categorical_cols else None

    if pie_col:
        fig = px.pie(
            filtered_df,
            names=pie_col,
            title="Category Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # HISTOGRAM
    # --------------------------------
    st.header("2. Histogram")

    fig = px.histogram(
        filtered_df,
        x=selected_column,
        title="Pollution Frequency Distribution",
        nbins=30
    )
    st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # LINE CHART
    # --------------------------------
    st.header("3. Line Chart")

    if "DateTime" in filtered_df.columns:
        line_data = filtered_df.dropna(
            subset=["DateTime", selected_column]
        ).sort_values("DateTime")

        fig = px.line(
            line_data,
            x="DateTime",
            y=selected_column,
            title="Pollution Trend Over Time"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # BAR CHART
    # --------------------------------
    st.header("4. Bar Chart")

    if pie_col:
        bar_data = filtered_df.groupby(
            pie_col, as_index=False
        )[selected_column].mean()

        fig = px.bar(
            bar_data,
            x=pie_col,
            y=selected_column,
            title="Average Pollution by Category"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # SCATTER PLOT
    # --------------------------------
    st.header("5. Scatter Plot")

    scatter_col = st.selectbox(
        "Select Second Numerical Variable",
        [c for c in numeric_cols if c != selected_column],
        key="scatter"
    ) if len(numeric_cols) > 1 else None

    if scatter_col:
        fig = px.scatter(
            filtered_df,
            x=selected_column,
            y=scatter_col,
            title="Relationship Between Variables"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # BOX PLOT
    # --------------------------------
    st.header("6. Box Plot")

    fig = px.box(
        filtered_df,
        y=selected_column,
        title="Pollution Distribution and Outliers"
    )
    st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # HEATMAP
    # --------------------------------
    st.header("7. Correlation Heatmap")

    correlation = filtered_df[numeric_cols].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        title="Correlation Between Air Quality Features"
    )
    st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # AREA CHART
    # --------------------------------
    st.header("8. Area Chart")

    if "DateTime" in filtered_df.columns:
        area_data = (
            filtered_df.dropna(subset=["DateTime"])
            .set_index("DateTime")[selected_column]
            .resample("D")
            .mean()
            .reset_index()
        )

        fig = px.area(
            area_data,
            x="DateTime",
            y=selected_column,
            title="Daily Pollution Trend"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # COUNT PLOT
    # --------------------------------
    st.header("9. Count Plot")

    if pie_col:
        count_data = filtered_df[pie_col].value_counts().reset_index()
        count_data.columns = [pie_col, "Count"]

        fig = px.bar(
            count_data,
            x=pie_col,
            y="Count",
            title="Category Frequency"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # VIOLIN PLOT
    # --------------------------------
    st.header("10. Violin Plot")

    if pie_col:
        fig = px.violin(
            filtered_df,
            x=pie_col,
            y=selected_column,
            box=True,
            points="outliers",
            title="Pollution Distribution by Category"
        )
        st.plotly_chart(fig, use_container_width=True)

    # --------------------------------
    # DATA TABLE
    # --------------------------------
    st.header("Dataset Preview")

    st.dataframe(
        filtered_df,
        use_container_width=True
    )

    st.download_button(
        "Download Filtered Dataset",
        filtered_df.to_csv(index=False),
        "air_quality_filtered.csv",
        "text/csv"
    )

else:
    st.info("Please upload your Air Quality CSV dataset to start.")
