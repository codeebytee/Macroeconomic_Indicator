import pandas as pd
import numpy as np
import warnings
import io
import base64
import datetime

# Plotting
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

# Data & Modeling
import wbdata
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

# Flask Web Server
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import traceback

# --- 0. CONFIGURATION ---

# Set Plotly default template to dark mode
pio.templates.default = "plotly_dark"

# Suppress minor warnings for cleaner output
warnings.filterwarnings("ignore")

# --- 1. FLASK APP INITIALIZATION ---
app = Flask(__name__, static_folder='.', static_url_path='')
CORS(app) # Enable Cross-Origin Resource Sharing

# --- 2. GLOBAL MAPS & DEFAULTS ---
INDICATOR_MAP = {
    'GDP_Growth': 'NY.GDP.MKTP.KD.ZG',
    'Inflation': 'FP.CPI.TOTL.ZG',
    'Unemployment': 'SL.UEM.TOTL.ZS',
    'GDP (Current USD)': 'NY.GDP.MKTP.CD',
    'Foreign Direct Investment (FDI)': 'BX.KLT.DINV.CD.WD',
    'Total Reserves (incl. gold)': 'FI.RES.TOTL.CD',
    'Population, Total': 'SP.POP.TOTL',
    'Government Debt (% of GDP)': 'GC.DOD.TOTL.GD.ZS'
}

COUNTRY_MAP = {
    'USA': 'USA', 'China': 'CHN', 'Germany': 'DEU', 'India': 'IND',
    'Japan': 'JPN', 'United Kingdom': 'GBR', 'France': 'FRA',
    'Brazil': 'BRA', 'Canada': 'CAN'
}

DEFAULT_START_YEAR = 2000
DEFAULT_END_YEAR = 2023
FORECAST_PERIOD_YEARS = 5
TEST_SPLIT_YEARS = 3

# --- 3. HELPER FUNCTIONS ---

def fig_to_json(fig):
    """Converts a Plotly figure to a JSON string."""
    return pio.to_json(fig)

def format_eval_table(eval_df):
    """Formats the evaluation DataFrame as a nice HTML table for dark mode."""
    eval_html = eval_df.to_html(classes="w-full text-left border-collapse", border=0)
    # Add Tailwind classes for dark mode
    eval_html = eval_html.replace('<table', '<table class="min-w-full divide-y divide-gray-200 dark:divide-gray-700"')
    eval_html = eval_html.replace('<th>', '<th class="px-4 py-2 bg-gray-50 dark:bg-gray-700 text-left text-xs font-medium text-gray-500 dark:text-gray-300 uppercase tracking-wider">')
    eval_html = eval_html.replace('<td>', '<td class="px-4 py-2 whitespace-nowrap text-sm text-gray-700 dark:text-gray-200">')
    return eval_html

# --- 4. DATA FETCHING ---

def fetch_multi_country_data(country_names, country_codes, wb_indicator_id, indicator_name, start_year, end_year):
    """Fetches data for multiple countries and merges them into one DataFrame."""
    print(f"Fetching multi-country data for: {country_names}")
    data_date = (datetime.datetime(start_year, 1, 1), datetime.datetime(end_year, 1, 1))
    all_dfs = []
    
    for i, country_code in enumerate(country_codes):
        country_name = country_names[i]
        try:
            # Fetch data, renaming the indicator column to the country's name
            indicator_dict = {wb_indicator_id: country_name}
            df = wbdata.get_dataframe(indicator_dict, country=country_code, date=data_date)
            
            if not df.empty:
                df = df.reset_index().rename(columns={'date': 'Year'})
                # Convert 'Year' string to datetime object for proper plotting
                df['Date'] = pd.to_datetime(df['Year'], format='%Y')
                df = df.set_index('Date')
                df = df[[country_name]] # Keep only the column we care about
                all_dfs.append(df)
            else:
                print(f"No data for {country_name}")
        except Exception as e:
            print(f"Error fetching data for {country_name}: {e}")

    if not all_dfs:
        raise ValueError(f"No data found for any of the selected countries for indicator {indicator_name}.")
    
    # Merge all individual country DataFrames
    merged_df = pd.concat(all_dfs, axis=1)
    merged_df = merged_df.sort_index(ascending=True)
    merged_df = merged_df.resample('AS').last() # Ensure annual frequency
    
    # Fill missing values (ffill/bfill) but don't drop rows,
    # as some countries might have data where others don't.
    merged_df = merged_df.ffill().bfill()
    
    print(f"Multi-country data shape: {merged_df.shape}")
    return merged_df.dropna(how='all') # Drop rows where *all* countries are NaN

def fetch_single_country_data(country_iso_code, wb_indicator_id, indicator_name, start_year, end_year):
    """Fetches and preprocesses data for a single country."""
    print(f"Fetching single-country data for {country_iso_code} / {indicator_name}")
    data_date = (datetime.datetime(start_year, 1, 1), datetime.datetime(end_year, 1, 1))
    
    indicator_dict = {wb_indicator_id: indicator_name}
    df = wbdata.get_dataframe(indicator_dict, country=country_iso_code, date=data_date)
    
    if df.empty:
        raise ValueError(f"No data returned from World Bank for {country_iso_code} / {indicator_name}.")
    
    df = df.reset_index().rename(columns={'date': 'Year'})
    # Convert 'Year' string to datetime object for proper plotting
    df['Date'] = pd.to_datetime(df['Year'], format='%Y')
    df = df.set_index('Date')
    df = df[[indicator_name]]
    df = df.sort_index(ascending=True)
    df = df.resample('AS').last() # Ensure annual frequency
    df = df.ffill().bfill().dropna() # Fill missing years
    
    print(f"Data shape after cleaning: {df.shape}")
    if df.empty:
        raise ValueError("Data is empty after processing.")
    return df

# --- 5. VISUALIZATION LOGIC ---

def plot_multi_country_comparison(data, indicator_name):
    """Plots a comparison chart for multiple countries using Plotly."""
    print("Plotting multi-country comparison...")
    
    # Use go.Figure and add one trace per country for robustness
    fig = go.Figure()

    for country_name in data.columns:
        fig.add_trace(go.Scatter(
            x=data.index.tolist(), # Convert to list
            y=data[country_name].tolist(), # Convert to list
            name=country_name, # This will show up in the legend
            mode='lines+markers'
        ))

    fig.update_layout(
        title=f'Historical Comparison: {indicator_name}',
        xaxis_title='Year',
        yaxis_title=indicator_name,
        legend_title_text='Country', 
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40)
    )
    return fig

def plot_single_country_trend(data, indicator_name, country_code, start_year, end_year):
    """Plots the historical trend for a single country using Plotly."""
    print(f"Visualizing Trend for {indicator_name} in {country_code}")
    
    # Use go.Figure for a more robust plot, explicitly setting x and y.
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=data.index.tolist(), # Convert to list
        y=data[indicator_name].tolist(), # Convert to list
        name=indicator_name,
        mode='lines+markers',
        line=dict(color='white'),
        marker=dict(color='white')
    ))

    fig.update_traces(hovertemplate='Year: %{x|%Y}<br>Value: %{y}')
    fig.update_layout(
        title=f'{indicator_name} - {country_code} ({start_year}-{end_year})',
        xaxis_title='Year',
        yaxis_title='Value',
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40) # Smaller margins
    )
    return fig

def plot_forecast_vs_actual(full_data, test_data, y_pred_dict, future_forecast_dict, indicator_name, country_code):
    """Plots the forecast vs. actuals using Plotly."""
    print(f"Plotting forecasts for {indicator_name} in {country_code}...")

    fig = go.Figure()

    # 1. Add Historical Actual data
    fig.add_trace(go.Scatter(
        x=full_data.index.tolist(), # Convert to list
        y=full_data.tolist(), # Convert to list
        name='Historical Actual', 
        mode='lines+markers',
        line=dict(color='white') # Brighter line for dark mode
    ))

    # 2. Add Test Period Predictions
    for model_name, y_pred in y_pred_dict.items():
        if y_pred is not None:
            fig.add_trace(go.Scatter(
                x=test_data.index.tolist(), # Convert to list
                y=y_pred.tolist(), # Convert to list
                name=f'{model_name} (Test)', 
                mode='lines+markers',
                line=dict(color='#17BECF', dash='dash') # Cyan dash
            ))

    # 3. Add Future Forecast and Confidence Interval
    model_name = 'ARIMA' # Hardcoded as it's the only one
    forecast = future_forecast_dict.get(model_name)
    
    if forecast is not None:
        forecast_index = forecast.predicted_mean.index
        forecast_mean = forecast.predicted_mean
        conf_int = forecast.conf_int(alpha=0.05)
        
        # Add Forecast line
        fig.add_trace(go.Scatter(
            x=forecast_index.tolist(), # Convert to list
            y=forecast_mean.tolist(), # Convert to list
            name=f'{model_name} (Forecast)', 
            mode='lines+markers',
            line=dict(color='#FF7F0E', dash='dot') # Orange dot
        ))
        
        # Add Confidence Interval (as a filled area)
        fig.add_trace(go.Scatter(
            x=forecast_index.to_list() + forecast_index[::-1].to_list(),
            y=pd.concat([conf_int.iloc[:, 1], conf_int.iloc[:, 0][::-1]]), # y for fill
            fill='toself',
            fillcolor='rgba(255, 127, 14, 0.2)', # Faint orange
            line=dict(color='rgba(255, 255, 255, 0)'), # No border
            name=f'{model_name} 95% CI',
            hoverinfo='skip'
        ))

    # 4. Add Test Period Shaded Region
    fig.add_vrect(
        x0=test_data.index[0], 
        x1=full_data.index[-1],
        fillcolor="gray", 
        opacity=0.2, 
        layer="below", 
        line_width=0,
        name='Test Period'
    )

    fig.update_layout(
        title=f'Forecast vs. Actuals: {indicator_name} ({country_code})',
        xaxis_title='Year', 
        yaxis_title='Value',
        hovermode="x unified",
        margin=dict(l=40, r=40, t=60, b=40) # Smaller margins
    )
    return fig


# --- 6. MODELING LOGIC ---

def evaluate_model(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    return rmse, mape

def arima_forecast(train_data, test_data, forecast_steps):
    order = (1, 1, 0) # Simple (p,d,q) for annual, non-seasonal data
    try:
        model = SARIMAX(train_data, order=order, enforce_stationarity=False, enforce_invertibility=False)
        results = model.fit(disp=False)
        
        eval_pred = results.get_prediction(start=test_data.index[0], end=test_data.index[-1])
        y_pred_eval = eval_pred.predicted_mean
        
        full_model = SARIMAX(pd.concat([train_data, test_data]), order=order, enforce_stationarity=False, enforce_invertibility=False)
        full_results = full_model.fit(disp=False)
        
        future_forecast = full_results.get_forecast(steps=forecast_steps)
        
        return y_pred_eval, future_forecast
    except Exception as e:
        print(f"ARIMA Model Error: {e}")
        return None, None

def perform_forecasting_pipeline(data, indicator_name, country_code):
    print(f"Starting Forecasting Pipeline for {indicator_name} in {country_code}")
    
    all_forecasts_list = []
    evaluation_results = {}
    ts_data = data[indicator_name].dropna()
    
    if len(ts_data) <= TEST_SPLIT_YEARS + 5:
        raise ValueError(f"Skipping {indicator_name}: Not enough data for test/train split (found {len(ts_data)} points).")
        
    train_data = ts_data.iloc[:-TEST_SPLIT_YEARS]
    test_data = ts_data.iloc[-TEST_SPLIT_YEARS:]
    
    y_pred_dict, future_forecast_dict = {}, {}
    evaluation_results[indicator_name] = {}

    print("  - Running ARIMA...")
    y_pred_arima, forecast_arima = arima_forecast(train_data, test_data, FORECAST_PERIOD_YEARS)
    y_pred_dict['ARIMA'] = y_pred_arima
    future_forecast_dict['ARIMA'] = forecast_arima
    
    print("  - Evaluating models...")
    for model_name, y_pred in y_pred_dict.items():
        if y_pred is not None:
            rmse, mape = evaluate_model(test_data, y_pred)
            evaluation_results[indicator_name][model_name] = {'RMSE': f"{rmse:.2f}", 'MAPE': f"{mape:.2f}%"}
        else:
            evaluation_results[indicator_name][model_name] = {'RMSE': 'N/A', 'MAPE': 'N/A'}

    forecast_fig = plot_forecast_vs_actual(ts_data, test_data, y_pred_dict, future_forecast_dict, indicator_name, country_code)
    
    for model_name, forecast in future_forecast_dict.items():
        if forecast is not None and model_name == 'ARIMA':
            forecast_data = forecast.predicted_mean.to_frame(name='Forecast')
            forecast_data = forecast_data.reset_index().rename(columns={'index': 'Date'})
            forecast_data['Date'] = forecast_data['Date'].dt.year
            forecast_data['Indicator'] = indicator_name
            forecast_data['Model'] = model_name
            forecast_data['Country'] = country_code
            forecast_data['Forecast'] = forecast_data['Forecast'].round(2)
            all_forecasts_list.append(forecast_data)

    final_forecast_csv_str = ""
    if all_forecasts_list:
        final_forecasts_df = pd.concat(all_forecasts_list)
        final_forecast_csv_str = final_forecasts_df.to_csv(index=False)
        
    eval_df = pd.DataFrame.from_dict(evaluation_results[indicator_name], orient='index')
    eval_html = format_eval_table(eval_df)
    
    return forecast_fig, eval_html, final_forecast_csv_str

# --- 7. FLASK API ENDPOINTS ---

@app.route('/')
def serve_index():
    """Serves the index.html file from the static folder."""
    return send_from_directory('.', 'index.html')

@app.route('/forecast', methods=['POST'])
def handle_forecast():
    """API endpoint to run the forecast."""
    try:
        # 1. Get User Input from request
        print("\n--- New /forecast request received ---")
        data = request.get_json()
        
        if not isinstance(data, dict):
            return jsonify({"error": f"Invalid request format. Expected a JSON object."}), 400

        country_names = data.get('countries') # Now a list
        indicator_name = data.get('indicator')
        start_year = int(data.get('start_year', DEFAULT_START_YEAR))
        end_year = int(data.get('end_year', DEFAULT_END_YEAR))

        if not country_names or len(country_names) == 0:
            return jsonify({"error": "Please select one or more countries"}), 400
        if not indicator_name:
            return jsonify({"error": "Missing 'indicator' parameter"}), 400

        country_codes = [COUNTRY_MAP[name] for name in country_names]
        indicator_code = INDICATOR_MAP[indicator_name]
        print(f"Countries: {country_names}, Indicator: {indicator_name}, Period: {start_year}-{end_year}")

        # --- LOGIC FOR MULTI-COUNTRY COMPARISON ---
        if len(country_names) > 1:
            print("Running multi-country comparison...")
            merged_df = fetch_multi_country_data(country_names, country_codes, indicator_code, indicator_name, start_year, end_year)
            
            comparison_fig = plot_multi_country_comparison(merged_df, indicator_name)
            
            print("--- Successfully processed multi-country request. ---")
            return jsonify({
                "plot_type": "comparison",
                "comparison_plot_json": fig_to_json(comparison_fig)
            })

        # --- LOGIC FOR SINGLE-COUNTRY FORECAST ---
        elif len(country_names) == 1:
            print("Running single-country forecast...")
            country_name = country_names[0]
            country_code = country_codes[0]

            # 2. Fetch and Preprocess Data
            full_data = fetch_single_country_data(country_code, indicator_code, indicator_name, start_year, end_year)
            
            # 3. Visualize Trends
            trend_fig = plot_single_country_trend(full_data, indicator_name, country_code, start_year, end_year)
            
            # 4. Run Forecasting Pipeline
            forecast_fig, eval_html, csv_str = perform_forecasting_pipeline(full_data, indicator_name, country_code)
            
            # 5. Create CSV data for download
            csv_b64 = ""
            if csv_str:
                csv_b64 = base64.b64encode(csv_str.encode('utf-8')).decode('utf-8')

            # 6. Send Results back to frontend
            print("--- Successfully processed single-country request. ---")
            return jsonify({
                "plot_type": "forecast",
                "trend_plot_json": fig_to_json(trend_fig),
                "forecast_plot_json": fig_to_json(forecast_fig),
                "eval_html": eval_html,
                "csv_b64": csv_b64,
                "filename": f'{country_code}_{indicator_name}_forecast.csv'
            })

    except Exception as e:
        print(f"An error occurred: {e}")
        traceback.print_exc() # Print full traceback to server console
        return jsonify({"error": str(e)}), 500

# --- 8. RUN THE APP ---
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)

