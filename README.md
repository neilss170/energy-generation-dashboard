# India Energy Generation Dashboard

This Streamlit project explores a state-level snapshot of electricity generation
in India. It compares energy sources, state totals, missing-data coverage, simple
regression models, and state clusters.

## Features

### Data analysis
- Interactive energy generation dashboard
- State-wise energy comparisons
- Energy source distributions
- Missing data visualization

### Modelling
- **Predictive Modeling**: Linear Regression & Random Forest for energy prediction
- **Clustering Analysis**: K-means clustering of states by energy profiles
- **Feature Importance**: Analysis of which energy sources most influence total generation
- **Model Evaluation**: Performance metrics and comparison across models

### Forecasting demonstration

The forecasting section uses simulated time-series values to demonstrate the
workflow. The source CSV is a single snapshot, so it cannot support a genuine
historical demand forecast.

## Run locally

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the dashboard:
```bash
streamlit run app.py
```

3. Open your browser to `http://localhost:8501`

## Models

### Predictive Models
- **Linear Regression**: Baseline model for energy prediction
- **Random Forest**: Ensemble model with feature importance analysis

### Clustering
- **K-means Clustering**: Groups states by energy generation patterns
- **Elbow Method**: Determines optimal number of clusters

### Evaluation Metrics
- Mean Absolute Error (MAE)
- Root Mean Square Error (RMSE)
- R² Score
- Model accuracy percentage

## Dashboard sections

1. **Main Dashboard**: KPIs, top states, energy distribution, energy mix
2. **🔮 Predictive Modeling**: Train and evaluate ML models
3. **📊 Clustering Analysis**: Group states by energy profiles
4. **📈 Feature Importance**: Analyze energy source relationships
5. **🎯 Model Evaluation**: Compare model performances
6. **🔮 Forecasting Simulation**: Time series forecasting demo

## Findings from the dataset

- **Data Quality**: Only 1 out of 35 states has complete energy data
- **Energy Mix**: Coal dominates (47%), followed by Other Renewable (32%)
- **Top Producers**: Gujarat, Maharashtra, Rajasthan lead energy generation
- **Missing Data**: Significant gaps in Lignite (91%), Nuclear (83%), Diesel (80%)

## Tools

- **Frontend**: Streamlit
- **Visualization**: Plotly Express & Graph Objects
- **Machine Learning**: scikit-learn
- **Data Processing**: pandas, numpy
- **Charts**: Interactive Plotly charts

## Project structure

```
energy-demand-forecasting/
├── app.py                 # Main Streamlit dashboard with ML
├── eda.py                 # Exploratory data analysis script
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── data/
│   └── energy.csv        # Energy generation dataset
└── *.png                 # Generated visualization files
```

## Possible improvements

1. **Real Time Series Data**: Integrate actual historical energy demand data
2. **Advanced ML Models**: LSTM, Prophet, ARIMA for time series forecasting
3. **Weather Integration**: Include weather data for demand prediction
4. **Economic Factors**: GDP, population, industrial output variables
5. **Real-time Dashboard**: Live energy data updates
6. **API Development**: REST API for model predictions

## Data scope

Current dataset: India's state-wise energy generation (2023-24)
- 35 States/Union Territories
- 7 Energy sources: Coal, Lignite, Gas, Diesel, Nuclear, Hydel, Other Renewable
- Single time snapshot (not time series)

For real forecasting, time series data from CEA India or similar sources would be needed.
