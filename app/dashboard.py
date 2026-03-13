import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# --- PAGE CONFIG ---
st.set_page_config(page_title="Rocket League EDA", page_icon="🚗", layout="wide")

st.title("🚗 Rocket League Playstyle Dashboard")
st.markdown("Explore the statistics behind the cars. Data sourced from Ballchasing.com.")

# --- DATA LOADING ---
@st.cache_data
def load_data():
    # Looks for the data file in the standard project structure
    file_path = 'data/processed/clean_players.csv'
    
    # Fallback path if the script is run from a different working directory
    if not os.path.exists(file_path):
        file_path = '../data/processed/clean_players.csv'
        
    try:
        return pd.read_csv(file_path)
    except FileNotFoundError:
        return pd.DataFrame()

df = load_data()

# Check if data loaded successfully and has the detailed stats columns
if not df.empty and 'stats.core.score' in df.columns:
    
    # --- SIDEBAR FILTERS ---
    st.sidebar.header("Dashboard Filters")
    show_raw = st.sidebar.checkbox("Show Raw Data", value=False)
    
    if show_raw:
        st.subheader("Raw Player Data")
        st.dataframe(df.head(50))

    # --- CORRELATION MATRIX ---
    st.subheader("Feature Correlation")
    st.write("Understand what mechanics correlate most with overall score.")
    
    # Filter for numerical columns that contain stats
    col_options = [col for col in df.columns if 'stats' in col and df[col].dtype in ['float64', 'int64']]
    
    # Let user select what they want to correlate
    selected_cols = st.multiselect(
        "Select metrics for correlation matrix", 
        options=col_options,
        default=[
            'stats.core.score', 
            'stats.core.goals',
            'stats.boost.amount_stolen', 
            'stats.positioning.time_defensive_third',
            'stats.movement.avg_speed'
        ]
    )
    
    if len(selected_cols) > 1:
        corr_df = df[selected_cols].dropna()
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # Set dark background to match the game's aesthetic
        plt.style.use('dark_background')
        sns.heatmap(corr_df.corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        
        st.pyplot(fig)
    else:
        st.warning("Please select at least two metrics for the correlation matrix.")

    st.divider()

    # --- K-MEANS CLUSTERING ---
    st.subheader("Playstyle Clustering (K-Means)")
    st.write("Are players distinctly grouping into 'Striker' and 'Defender' roles?")
    
    # Sidebar clustering inputs
    n_clusters = st.sidebar.slider("Number of Clusters (K)", min_value=2, max_value=5, value=3)
    
    # Ensure default columns exist before setting them
    default_x = 'stats.positioning.percent_behind_ball' if 'stats.positioning.percent_behind_ball' in col_options else col_options[0]
    default_y = 'stats.boost.bpm' if 'stats.boost.bpm' in col_options else col_options[1]
    
    x_axis = st.selectbox("X-Axis Metric", options=col_options, index=col_options.index(default_x))
    y_axis = st.selectbox("Y-Axis Metric", options=col_options, index=col_options.index(default_y))

    cluster_data = df[[x_axis, y_axis]].dropna()
    
    if not cluster_data.empty:
        # Standardize features for K-Means
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(cluster_data)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        cluster_data['Cluster'] = kmeans.fit_predict(scaled_features)
        
        fig2, ax2 = plt.subplots(figsize=(10, 6))
        sns.scatterplot(
            data=cluster_data, 
            x=x_axis, 
            y=y_axis, 
            hue='Cluster', 
            palette='viridis', 
            s=100, 
            ax=ax2
        )
        st.pyplot(fig2)

else:
    st.error("⚠️ Detailed data not found.")
    st.info("Please make sure you have successfully run the Jupyter Notebook to extract detailed stats and generated `data/processed/clean_players.csv`.")