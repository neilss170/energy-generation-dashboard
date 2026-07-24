import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    confusion_matrix,
    classification_report,
)

import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(layout="wide")
st.title("Energy Generation Dashboard")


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

    energy_cols = df.columns[1:]
    df["Total_Energy"] = df[energy_cols].sum(axis=1)

    return df


df = load_data()

# =========================
# KPI
# =========================
c1, c2, c3 = st.columns(3)
c1.metric("States", len(df))
c2.metric("Total Energy", f"{df['Total_Energy'].sum():,.0f}")
c3.metric("Avg Energy", f"{df['Total_Energy'].mean():,.0f}")

# =========================
# BASIC VISUALS
# =========================
col1, col2 = st.columns(2)

with col1:
    top = df.sort_values("Total_Energy", ascending=False).head(10)
    fig = px.bar(top, x="Total_Energy", y="State/Union Territory", orientation="h")
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.histogram(df, x="Total_Energy", nbins=20)
    st.plotly_chart(fig, use_container_width=True)


# =========================
# PREPARE ML DATA
# =========================
@st.cache_data
def prepare_ml_data(df):
    numeric_cols = [
        col
        for col in df.columns
        if col not in ["State/Union Territory", "Total_Energy"]
    ]

    X = df[numeric_cols]

    imputer = SimpleImputer(strategy="mean")
    X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    return X_scaled, numeric_cols


X_scaled, numeric_cols = prepare_ml_data(df)

# =========================
# ML SECTION
# =========================
st.header("🤖 Machine Learning")

tab1, tab2, tab3 = st.tabs(
    ["🎯 Classification", "📊 Clustering", "📈 Model Comparison"]
)

# =========================
# TAB 1 — CLASSIFICATION
# =========================
with tab1:

    df["Energy_Category"] = pd.qcut(
        df["Total_Energy"], q=3, labels=["Low", "Medium", "High"]
    )

    X = X_scaled
    y = df["Energy_Category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    clf = RandomForestClassifier(random_state=42)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)

    st.metric("Accuracy", f"{clf.score(X_test, y_test)*100:.2f}%")

    # Confusion matrix
    st.subheader("Confusion Matrix")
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

    # Report
    st.subheader("Classification Report")
    report = classification_report(y_test, preds, output_dict=True)
    st.dataframe(pd.DataFrame(report).transpose())

    # Feature importance
    st.subheader("Feature Importance")
    imp = pd.DataFrame(
        {"Feature": X.columns, "Importance": clf.feature_importances_}
    ).sort_values("Importance", ascending=False)

    fig = px.bar(imp, x="Importance", y="Feature", orientation="h")
    st.plotly_chart(fig, use_container_width=True)


# =========================
# TAB 2 — CLUSTERING
# =========================
with tab2:

    inertias = []
    for k in range(1, 10):
        km = KMeans(n_clusters=k, random_state=42)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig = px.line(x=list(range(1, 10)), y=inertias, markers=True)
    st.plotly_chart(fig)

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
    st.plotly_chart(fig)

    st.subheader("Cluster Summary")

numeric_cols = df.select_dtypes(include=np.number).columns

cluster_summary = df.groupby("Cluster")[numeric_cols].mean().round(2)

st.dataframe(cluster_summary)


# =========================
# TAB 3 — MODEL COMPARISON
# =========================
with tab3:

    X = X_scaled
    y = df["Total_Energy"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {"Linear": LinearRegression(), "RandomForest": RandomForestRegressor()}

    results = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        r2 = r2_score(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))

        results.append({"Model": name, "R2": r2, "RMSE": rmse})

    res = pd.DataFrame(results)
    st.dataframe(res)

    fig = px.bar(res, x="Model", y="R2", color="R2")
    st.plotly_chart(fig)


# =========================
# FORECAST SIMULATION
# =========================
st.header("🔮 Forecast Simulation")


@st.cache_data
def create_forecast():
    dates = pd.date_range("2020-01-01", "2024-12-31", freq="ME")

    trend = np.linspace(100000, 150000, len(dates))
    season = 5000 * np.sin(2 * np.pi * np.arange(len(dates)) / 12)
    noise = np.random.normal(0, 2000, len(dates))

    df = pd.DataFrame({"Date": dates, "Demand": trend + season + noise})

    return df


fdf = create_forecast()

fig = px.line(fdf, x="Date", y="Demand")
st.plotly_chart(fig)
