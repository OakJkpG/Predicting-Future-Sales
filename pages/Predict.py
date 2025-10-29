import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# --- 1. Page Setup ---
st.set_page_config(
    page_title="Predict Demo",
    page_icon="🔮",
    layout="wide"
)
st.title("🔮 Future Sales Prediction")
st.write("Select a model and sample data to test the prediction.")

# --- 2. Define Paths (Very Important) ---
# Use os.path.join for cross-platform compatibility
MODELS_DIR = 'models'
DATASETS_DIR = 'datasets'

# --- 3. Load Models and Data (Cached) ---
@st.cache_resource
def load_models():
    """Loads all 3 models from the models/ folder"""
    try:
        models = {
            "XGBoost (Best RMSE: 0.97)": joblib.load(os.path.join(MODELS_DIR, 'xgb_model.pkl')),
            "LightGBM (RMSE: 1.01)": joblib.load(os.path.join(MODELS_DIR, 'lgbm_model.pkl')),
            "Random Forest (RMSE: 1.02)": joblib.load(os.path.join(MODELS_DIR, 'rf_model.pkl'))
        }
        return models
    except FileNotFoundError:
        return None

@st.cache_resource
def load_data():
    """Loads the prepared features and original test file from the datasets/ folder"""
    try:
        test_features = pd.read_csv(os.path.join(DATASETS_DIR, 'test_features_for_demo.csv'))
        test_original = pd.read_csv(os.path.join(DATASETS_DIR, 'test_original.csv'))
        return test_features, test_original
    except FileNotFoundError:
        return None, None

# --- 4. Load Resources ---
models = load_models()
test_features, test_original = load_data()

# --- 5. Check if files loaded successfully ---
if models is None or test_features is None:
    st.error(f"Error: Could not find model files in '{MODELS_DIR}' or data files in '{DATASETS_DIR}'")
    st.info(f"Please ensure you have placed the .pkl files in '{MODELS_DIR}' and .csv files in '{DATASETS_DIR}'.")
else:
    # --- 6. Sidebar (Input Menu) ---
    st.sidebar.header("⚙️ 1. Select Settings")

    # 6.1: Select Model
    model_name = st.sidebar.selectbox(
        "Select the model to use:",
        list(models.keys())
    )
    st.sidebar.info("**RMSE** (Root Mean Squared Error) is the model's error metric. Lower is better.")
    selected_model = models[model_name]

    # 6.2: Select Sample Data
    st.sidebar.header("📊 2. Select Data")
    sample_choice = st.sidebar.selectbox(
        "Select sample dataset:",
        [
            "Sample 1: First 30 Rows",
            "Sample 2: 30 Random Rows",
            "Sample 3: Last 30 Rows"
        ]
    )
    st.sidebar.info("This is the pre-computed feature data (e.g., Lag Features) from the Test Set.")
    
    sample_df = None
    sample_ids = None

    if sample_choice == "Sample 1: First 30 Rows":
        sample_df = test_features.head(30)
        sample_ids = test_original.head(30)['ID']
    
    elif sample_choice == "Sample 2: 30 Random Rows":
        sample_df = test_features.sample(30, random_state=42)
        sample_ids = test_original.loc[sample_df.index]['ID']
    
    elif sample_choice == "Sample 3: Last 30 Rows":
        sample_df = test_features.tail(30)
        sample_ids = test_original.tail(30)['ID']

    # --- 7. Main Display Area ---
    
    st.info("👇 Press the button below to send the selected sample data to the model for prediction.")

    if st.button(f"🔮 Start Prediction with {model_name}"):
        if sample_df is not None:
            
            # 7.1: Show Input Data
            st.subheader("1. Input Features")
            st.markdown("""
            This is the **Feature** data received by the model (not raw data). 
            You can see newly engineered columns, such as:
            - `item_avg_price`: Average price of this item
            - `shop_avg_monthly_sales`: Average monthly sales for this shop
            - `item_cnt_month_lag_1`: Sales of this item 1 month ago
            """)
            st.dataframe(sample_df.head())
            
            with st.spinner("Model is calculating... Please wait."):
                predictions_raw = selected_model.predict(sample_df)
                predictions_clipped = np.clip(predictions_raw, 0, 20)
            
            st.success("Prediction Complete!")
            st.balloons()
            
            # Create results DataFrame
            results_df = pd.DataFrame({
                'ID': sample_ids.values,
                'item_cnt_month_predicted': predictions_clipped
            })
            results_df['item_cnt_month_predicted'] = results_df['item_cnt_month_predicted'].round(2)
            
            # 7.2: Show Results Table
            st.subheader("2. Prediction Results (Table)")
            st.markdown("""
            `item_cnt_month_predicted` is the **total sales count** predicted by the model for the next month (Nov 2015). 
            This value is always **Clipped** to be between 0 and 20, as per the Kaggle competition rules.
            """)
            st.dataframe(results_df)

            # 7.3: Show Results Chart
            st.subheader("3. Prediction Results (Chart)")
            st.markdown("Bar chart comparing the predicted sales for each `ID` (Shop-Item pair).")
            
            results_df_for_plot = results_df.copy()
            results_df_for_plot['ID'] = results_df_for_plot['ID'].astype(str)
            
            st.bar_chart(results_df_for_plot, x='ID', y='item_cnt_month_predicted')

            # 7.4: Download Button
            @st.cache_data
            def convert_df_to_csv(df):
                return df.to_csv(index=False).encode('utf-8')

            csv = convert_df_to_csv(results_df)
            st.download_button(
                label="Download Results as CSV",
                data=csv,
                file_name=f'predictions_{model_name.split(" ")[0]}.csv',
                mime='text/csv',
            )
            
        else:
            st.warning("Please select valid data before predicting.")

