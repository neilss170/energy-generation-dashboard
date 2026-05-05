import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.io as pio

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
from sklearn.metrics import confusion_matrix

import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# CONFIG
# =========================
st.set_page_config(layout="wide")
pio.templates.default = "plotly_dark"

PRIMARY = "Reds"

# =========================
# HEADER
# =========================
st.markdown("""
# ⚡ Energy Intelligence Dashboard
### Analytics + Machine Learning for Energy Distribution
""")


# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    df = pd.read_csv("data/energy.csv", encoding="latin1")

    df.columns = df.columns.str.replace("�", "").str.strip()

    for col in df.columns:
        if col != "State/Union Territory":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.fillna(0)

    df["Total_Energy"] = df.iloc[:, 1:].sum(axis=1)
    return df


df = load_data()

# =========================
# SIDEBAR
# =========================
st.sidebar.title("🧭 Control Panel")

view = st.sidebar.radio(
    "Select Section", ["Overview", "Insights", "ML Lab", "Forecast"]
)

states = st.sidebar.multiselect(
    "Filter States", df["State/Union Territory"], default=df["State/Union Territory"]
)

df = df[df["State/Union Territory"].isin(states)]


# =========================
# PREP ML DATA
# =========================
@st.cache_data
def prepare_ml(df):
    numeric_cols = df.select_dtypes(include=np.number).columns
    X = df[numeric_cols].drop(columns=["Total_Energy"])

    imputer = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X_scaled


X_scaled = prepare_ml(df)

# =========================
# OVERVIEW
# =========================
if view == "Overview":

    st.markdown("## 📊 Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("States", len(df))
    c2.metric("Total Energy", f"{df['Total_Energy'].sum():,.0f}")
    c3.metric("Average", f"{df['Total_Energy'].mean():,.0f}")
    c4.metric("Top State", df.loc[df["Total_Energy"].idxmax(), "State/Union Territory"])

    st.markdown("---")

    top = df.sort_values("Total_Energy", ascending=False).head(10)

    fig = px.bar(
        top,
        x="Total_Energy",
        y="State/Union Territory",
        orientation="h",
        color="Total_Energy",
        color_continuous_scale=PRIMARY,
    )

    st.plotly_chart(fig, use_container_width=True)

# =========================
# INSIGHTS
# =========================
elif view == "Insights":

    st.markdown("## ⚡ Insights")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(df, x="Total_Energy", nbins=20)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        numeric_cols = df.select_dtypes(include=np.number).columns
        corr = df[numeric_cols].corr()

        fig = px.imshow(corr, text_auto=True)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    ### 📌 Key Insights:
    - High dependency on Coal-based generation  
    - Significant variation across states  
    - Opportunity for renewable expansion  
    """)

# =========================
# ML LAB
# =========================
elif view == "ML Lab":

    st.markdown("## 🤖 Machine Learning Lab")

    model_type = st.selectbox("Choose Model", ["Classification", "Clustering"])

    # ------------------------
    # CLASSIFICATION
    # ------------------------
    if model_type == "Classification":

        df["Category"] = pd.qcut(
            df["Total_Energy"], 3, labels=["Low", "Medium", "High"]
        )

        X = X_scaled
        y = df["Category"]

        X_train, X_test, y_train, y_test = train_test_split(X, y)

        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        preds = model.predict(X_test)

        acc = model.score(X_test, y_test)
        st.metric("Accuracy", f"{acc*100:.2f}%")

        # Confusion Matrix
        cm = confusion_matrix(y_test, preds, labels=["Low", "Medium", "High"])

        fig, ax = plt.subplots()
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Reds",
            xticklabels=["Low", "Medium", "High"],
            yticklabels=["Low", "Medium", "High"],
        )
        st.pyplot(fig)

        st.markdown("""
        **Insight:**  
        Model segments states into energy tiers effectively  
        """)

    # ------------------------
    # CLUSTERING
    # ------------------------
    else:

        k = st.slider("Clusters", 2, 6, 3)

        km = KMeans(n_clusters=k, random_state=42)
        df["Cluster"] = km.fit_predict(X_scaled)

        fig = px.scatter(
            df,
            x="Total_Energy",
            y="Coal",
            color="Cluster",
            hover_data=["State/Union Territory"],
        )

        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Cluster Summary")

        numeric_cols = df.select_dtypes(include=np.number).columns
        summary = df.groupby("Cluster")[numeric_cols].mean().round(2)

        st.dataframe(summary)

        st.markdown("""
        **Insight:**  
        Clusters represent different energy profiles across states  
        """)

# =========================
# FORECAST
# =========================
elif view == "Forecast":

    st.markdown("## 🔮 Forecast Simulation")

    dates = pd.date_range("2020-01-01", "2024-12-31", freq="ME")

    trend = np.linspace(100000, 150000, len(dates))
    season = 5000 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)

    demand = trend + season

    fdf = pd.DataFrame({"Date": dates, "Demand": demand})

    fig = px.line(fdf, x="Date", y="Demand")

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    **Insight:**  
    Upward demand trend with seasonal variation  
    """)
