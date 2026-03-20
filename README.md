# IPL_innings_predictor
A Streamlit-based IPL first-innings score prediction app with a high-impact UI and ensemble ML model stack. Users can select teams, set match state (overs, runs, wickets), and get a live averaged final score range with confidence and model breakdown.

## 🚀 Features

- Streamlit web app with immersive stadium-themed styling
- Input parameters:
  - Batting team, Bowling team
  - Current score, overs completed, wickets fallen
  - Pitch condition, toss winner, venue part (specific UI enhancements)
- Ensemble model stack:
  - RandomForestRegressor
  - GradientBoostingRegressor
  - ExtraTreesRegressor
  - NNLS-based stacking to blend ML and physics-based forecasting
- Real-time predicted final score (`predicted`, `low`, `high`)
- Insights: wicket impact, phase pressure (powerplay/middle/death), confidence meter

## 📁 Repository Structure

- `app.py` - main Streamlit app with full UI, model behaviors and prediction logic
- `requirements.txt` - Python dependencies

## 🛠️ Prerequisites

- Python 3.9+
- `pip` package manager

## 🧩 Install dependencies

```bash
cd c:\ipl_1stinnings_score_predictor
python -m pip install -r requirements.txt
```

## ▶️ Run the app

```bash
streamlit run app.py
```

After startup, open the shown URL (usually http://localhost:8501)

## 🌐 Live demo (optional)

- Add your deployed site here once available: `https://iplinningspredictor-drsvu86jfcvmhuxqh8lwwq.streamlit.app/`

## 🧪 Usage

1. Choose batting and bowling teams from dropdowns.
2. Provide current match state:
   - `Current Score`
   - `Overs Completed`
   - `Wickets Fallen`
3. Click "🏏  PREDICT FINAL SCORE  →"
4. Review model outputs:
   - Predicted final score
   - Lower/upper range
   - Model contributions
   - Alerts for innings end or high uncertainty

## ⚙️ Notes

- `app.py` currently embeds team metadata (colors, abbreviations, emoji) and pre-trained model hyperparameters.
- Model pipelines use encoded team features, matchup stats, and crafted feature engineering including progress + momentum.

## 🧾 Troubleshooting

- If Streamlit fails to load, check dependency install (e.g., `streamlit`, `scikit-learn`, `numpy`, `scipy`).
- If port conflict occurs, use `streamlit run app.py --server.port 8502`.

## 🛡️ License

MIT-style (no explicit file in repo, so include as project owner requirement).
