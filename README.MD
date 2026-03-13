# Rocket League Exploratory Data Analysis (EDA) 

Welcome to the Rocket League EDA project! This repository contains the code and analysis pipeline used to extract, transform, and visualize competitive Rocket League match data.

By leveraging the [Ballchasing.com API](https://ballchasing.com/doc/api#upload-v2-post), this project translates raw binary `.replay` files into structured datasets to uncover the statistical truths behind winning games. We explore feature correlations and use unsupervised machine learning (K-Means clustering) to define specific player playstyles (like "The Anchor" or "The Striker").

# Project Structure

    rocket-league-eda/
    ├── .env                        # (Create this) Stores your secret API key
    ├── .gitignore                  # Prevents uploading data/keys to GitHub
    ├── requirements.txt            # Lists all Python dependencies
    ├── README.md                   # Project overview and setup instructions
    ├── data/
    │   ├── raw/                    # Stores the raw JSON responses from the API
    │   └── processed/              # Stores the flattened, clean CSV files
    ├── notebooks/
    │   └── rocket_league_eda.py    # Main script/notebook for extraction and EDA
    └── app/
        └── dashboard.py            # Streamlit app for interactive visualization

# Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.8+**
- A valid Ballchasing API Key. You can get a free API key by signing in to Ballchasing.com using your Steam or Epic Games account and navigating to the API section.

# Setup and Installation

1. Clone the repository and navigate to the directory:

```bash
git clone https://github.com/YashovardhanGupta/Rocket_League_Stats.git
cd Rocket_league_stats
```

2. Set up a virtual environment:
```bash
python -m venv venv
# Activate on Windows:
venv\Scripts\activate
# Activate on Mac/Linux:
source venv/bin/activate
```
3. Install the dependencies

```bash
pip install -r requirements.txt
```

4. Configure your API key: Create a file name `.env` in the root directory of the project and add your Ballchasing API key:

```
BALLCHASING_API_KEY=your_actual_api_key_here
```

# Running the Analysis

1. The EDA Pipeline (Data Fetching and Clustering)
The core analysis is located in the `notebooks/` directory. Running the script will:
    1. Ping the Ballchasing API for high-level match replays.
    2. Flatten the nested JSON telemetry data into a pandas DataFrame.
    3. Save a cleaned `.csv` file to `data/processed/clean_players.csv`.
    4. Generate a Correlation Matrix and a K-Means Scatterplot defining distinct playstyles.

Run the notebook in Jupyter or execute the script via an interactive python window:

```
# If running as a standard notebook
jupyter notebook notebooks/rocket_league_eda.ipynb
```

2. The Interactive Dashboard

If you want to interact with the parsed data visually, you can spin up the Streamlit dashboard:

```bash
streamlit run app/dashboard.py
```

This will open a local web server (usually at `http://localhost:8501`) where you can adjust K-Means clusters, visualize correlation heatmaps, and explore the raw dataset in real-time.

# Key findings

- **Speed and Boost Economy**: Maintaining momentum `(avg_speed)` and stealing opponent boost `(amount_stolen)` exhibit the strongest positive correlations with a team's overall score.

- **Distinct Playstyle**:  Applying K-Means clustering to `boost.bpm` and `percent_behind_ball` naturally separates players into identifiable roles (e.g., Aggressive Strikers vs. Defensive Anchors), proving that positioning metrics are highly deterministic of a player's strategic approach.

*Created for the Data Science, Machine Learning, and AI Blogathon.*