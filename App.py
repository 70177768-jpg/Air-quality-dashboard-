
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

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
# AUTOMATIC DATA LOADING
# --------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Air quality.csv"

@st.cache_data
def load_data(file_path):
    data = pd.read_csv(file_path)

    if "DateTime" in data.columns:
        data["DateTime"] = pd.to_datetime(
            data["DateTime"], errors="coerce"
        )

    return data

if not DATA_FILE.exists():
    st.error("CSV file not found in GitHub repository.")
    st.info("Please upload Air quality.csv to the same repository as app.py.")
    st.stop()

df = load_data(str(DATA_FILE))

if df.empty:
    st.error("Dataset is empty.")
    st.stop()

st.success("Dataset loaded automatically!")

# --------------------------------
# SIDEBAR FILTERS
# --------------------------------
st.sidebar.header("Dashboard Filters")

filtered_df = df.copy()

# Date Filter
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

# Numerical Columns
numeric_cols = filtered_df.select_dtypes(
    include=np.number
).columns.tolist()

if not numeric_cols:
    st.error("No numerical columns found.")
    st.stop()

selected_column = st.sidebar.selectbox(
    "Select Pollution Parameter",
    numeric_cols
)

# Numerical Filter
values = filtered_df[selected_column].dropna()

if not values.empty:
    min_value = float(values.min())
    max_value = float(values.max())

    if min_value < max_value:
        value_range = st.sidebar.slider(
            "Numerical Range",
            min_value=min_value,
            max_value=max_value,
            value=(min_value, max_value)
        )

        filtered_df = filtered_df[
            filtered_df[selected_column].between(
                value_range[0], value_range[1]
            )
        ]

# Categorical Filter
categorical_cols = [
    col for col in filtered_df.select_dtypes(
        exclude=np.number
    ).columns
    if col != "DateTime"
]

pie_col = None

if categorical_cols:
    pie_col = st.sidebar.selectbox(
        "Select Category",
        categorical_cols
    )

    categories = filtered_df[pie_col].dropna().unique().tolist()

    selected_categories = st.sidebar.multiselect(
        "Choose Categories",
        categories,
        default=categories
    )

    filtered_df = filtered_df[
        filtered_df[pie_col].isin(selected_categories)
    ]

# Search Filter
search = st.sidebar.text_input("Search Dataset")

if search:
    mask = filtered_df.astype(str).apply(
        lambda x: x.str.contains(
            search, case=False, na=False
        )
    ).any(axis=1)

    filtered_df = filtered_df[mask]

# --------------------------------
# EMPTY DATA CHECK
# --------------------------------
if filtered_df.empty:
    st.warning("No records found. Please change your filters.")
    st.stop()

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
# 1. PIE CHART
# --------------------------------
st.header("1. Pie Chart")

if pie_col:
    fig = px.pie(
        filtered_df,
        names=pie_col,
        title="Category Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# 2. HISTOGRAM
# --------------------------------
st.header("2. Histogram")

fig = px.histogram(
    filtered_df,
    x=selected_column,
    nbins=30,
    title="Pollution Frequency Distribution"
)
st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# 3. LINE CHART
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
# 4. BAR CHART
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
# 5. SCATTER PLOT
# --------------------------------
st.header("5. Scatter Plot")

other_numeric_cols = [
    col for col in numeric_cols if col != selected_column
]

if other_numeric_cols:
    scatter_col = st.selectbox(
        "Select Second Numerical Variable",
        other_numeric_cols
    )

    fig = px.scatter(
        filtered_df,
        x=selected_column,
        y=scatter_col,
        title="Relationship Between Variables"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# 6. BOX PLOT
# --------------------------------
st.header("6. Box Plot")

fig = px.box(
    filtered_df,
    y=selected_column,
    title="Pollution Distribution and Outliers"
)
st.plotly_chart(fig, use_container_width=True)

# --------------------------------
# 7. CORRELATION HEATMAP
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
# 8. AREA CHART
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
# 9. COUNT PLOT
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
# 10. VIOLIN PLOT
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
# DATASET PREVIEW
# --------------------------------
st.header("Dataset Preview")

st.dataframe(
    filtered_df,
    use_container_width=True
)

# --------------------------------
# DOWNLOAD DATASET
# --------------------------------
st.download_button(
    label="Download Filtered Dataset",
    data=filtered_df.to_csv(index=False),
    file_name="air_quality_filtered.csv",
    mime="text/csv"
)

st.success("Air Quality Dashboard Loaded Successfully! 🌍")

