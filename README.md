# Tourism Experience Atlas

Data analysis, machine learning and an interactive dashboard built on tourist visits to **Bali, Yogyakarta and Malang** (Indonesia).

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Models-orange)
![LightGBM](https://img.shields.io/badge/LightGBM-XGBoost-green)

## Project Links

| | Link |
|---|---|
| GitHub repository | https://github.com/AkshitaChauhan3206/Tourism_Analysis |
| Live dashboard | https://tourism-analysis-dashboard.streamlit.app |

## Overview

A tourism company wants to know who its visitors are, what they enjoy, and where the experience breaks. This project takes ten raw Excel files (52,930 visits by 33,530 travellers across 30 attractions, 2013 to 2022), cleans them, finds patterns, builds models and turns everything into a dashboard a manager can use.

The project answers three questions:

1. Who visits, from where and when?
2. Which attractions make visitors happy, and which do not?
3. What should the business do next, and how far can the models be trusted?

## Key Findings

- **Visitors are mostly happy.** About 80% of visits get 4 or 5 stars (average rating 4.16).
- **Kuta Beach is the biggest problem.** 2,765 visits, an average of only 3.42 stars, and 23% of visitors give 1 or 2 stars.
- **Malang is an under-promoted gem.** Best average rating (4.37) but only 1.6% of visits. Mount Semeru and Bromo score above 4.6.
- **Market concentration is a risk.** Australia, the UK and the US bring 50% of visits, and Bali takes 85%.
- **Travel style follows home country.** 39% of Australians travel as families, while 55% of UK visitors travel as couples.
- **Repeat visitors keep their style.** About 76% of returning travellers choose the same visit mode as last time.
- **Visits fell about 54% from 2016 to 2019**, before the pandemic. This needs to be checked with the data owner because it may come from how reviews were collected.

## Dashboard

The dashboard has a sidebar with filters (years, continent, visit mode, destination) and seven tabs:

| Tab | What it gives you |
|---|---|
| Overview | 7 KPI cards, visit and rating trend, seasonality, rating mix, year by month heatmap |
| Markets | World map of origin countries, top markets, continent and region sunburst, travel season by continent |
| Attractions | Stars and problem spots chart, leaderboard, rating by type, deep dive for any attraction |
| Travellers | Visit mode mix by year, continent and attraction type, market segments |
| Action Plan | Eight recommendations with evidence, action and the number to track |
| Trip Planner | Enter home country, month and interests to get the likely travel style, five recommended attractions, expected rating and chance of disappointment |
| Model Lab | Model comparison, confusion matrix, feature importance, recommender test, limits, bias and deployment notes |

## Machine Learning

All models are trained with a split by traveller, so one person never appears in both train and test. History features use only earlier visits, and models are chosen by cross validation, not by test score.

| Task | Best model | Result on the test group | Baseline |
|---|---|---|---|
| Predict visit mode (5 classes) | LightGBM | 50.0% accuracy, macro F1 0.401 | 41.8% accuracy, macro F1 0.118 |
| Predict rating | LightGBM | RMSE 0.891, R2 0.128 | RMSE 0.954 |
| Risk of a 1 or 2 star review | LightGBM | ROC AUC 0.73, riskiest 20% of visits hold 49.5% of low ratings | 20% by chance |
| Recommend attractions | Profile based hybrid | Hit rate at 5: 68.9% for new travellers | 65.7% for plain popularity |
| Market segments | K-Means (3 groups) | Family led, couples led, friends led | none |

## Honest Notes on the Models

- The visit mode model is weak for **first time visitors** (36% accuracy, while always guessing Couples gives 41.5%). For returning travellers it reaches 74%, but the simple rule "same as last trip" reaches 76%. The dashboard shows probabilities and calls the first visit guess a soft hint.
- Ratings are only weakly predictable (R2 about 0.13). The model is useful for spotting risky places, not for predicting one person's exact stars.
- For returning travellers, adding visit history did not beat plain popularity in the recommender test, so the history part is kept small.

## Data Preparation Highlights

- Updated_Item has 1,698 rows but only 30 have visits, so it was not used.
- Attraction city ids pointed to cities in Cameroon. They were mapped by hand to Bali, Malang and Yogyakarta using the addresses.
- City was linked to the wrong country in some rows, so the user's country is treated as the truth and region and continent are rebuilt from it.
- Users with missing or placeholder places (Asia, Europe) were cleaned, and repeat reviews were kept as real repeat visits.
- All data files together are about 11 MB, which is safe for GitHub.

## Tech Stack

Python, pandas, NumPy, scikit-learn, LightGBM, XGBoost, Plotly, Streamlit, Matplotlib, Seaborn, Jupyter.

## How to Run on Your Computer

1. Download or clone the repository:
   ```
   git clone https://github.com/AkshitaChauhan3206/Tourism_Analysis.git
   cd tourism-experience-analysis
   ```
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Rebuild the cleaned data from the raw Excel files (optional, the cleaned files are already included):
   ```
   python src/prepare_data.py
   ```
4. Retrain the models (optional, the trained models are already included, takes a few minutes):
   ```
   python src/train_models.py
   ```
5. Start the dashboard:
   ```
   streamlit run app.py
   ```
6. Open the notebook for the full EDA and modelling steps:
   ```
   jupyter notebook notebooks/Tourism_EDA_and_Modeling.ipynb
   ```

## Deploy on Streamlit Community Cloud

1. Push the whole project to a public GitHub repository.
2. Go to share.streamlit.io and sign in with GitHub.
3. Click New app and choose the repository and the main branch.
4. Set the main file path to `app.py` and click Deploy.
5. Copy the app link and paste it in the Project Links table at the top of this file.

## Limitations

- The data covers only 30 attractions in three Indonesian destinations, so the findings do not apply to other places.
- Ratings come from people who chose to write a review, and Australia, the UK and the US dominate the data.
- Business travellers are only about 1% of visits, so that class is hard to predict.
- The data has no price, group size, trip length or review text, so the reasons behind low ratings are not visible.

## Author

**Akshita Chauhan**
GitHub: [AkshitaChauhan3206](https://github.com/AkshitaChauhan3206) | LinkedIn: [akshita-chauhan-it](https://www.linkedin.com/in/akshita-chauhan-it)
