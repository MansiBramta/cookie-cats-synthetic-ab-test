# Synthetic Cookie Cats A/B Test

📝 **Published article:** [A/B Testing Explained: Three Methods, One 0.82-Point Retention Drop](https://towardsdatascience.com/ab-testing-explained-three-methods-one-082-point-retention-drop/) (Towards Data Science)

Code, data and analysis for my Towards Data Science article, **Learning A/B Testing With a Mobile Game: A Complete Walkthrough**.

## About the data

**The data is synthetic.** It was generated to mirror the structure and headline results of the well-known Cookie Cats A/B test (same group sizes, retention rates and skew in game rounds), so the analysis is easy to compare with other tutorials. No real player records are used. The conclusions illustrate the method, not findings about the real game.

The dataset has 90,189 rows and 5 columns:

| Column | Meaning |
|---|---|
| `userid` | Unique player ID |
| `version` | `gate_30` (gate at level 30) or `gate_40` (gate at level 40) |
| `sum_gamerounds` | Game rounds played in the first 14 days |
| `retention_1` | Did the player come back 1 day after installing? (True/False) |
| `retention_7` | Did the player come back 7 days after installing? (True/False) |

The data includes one deliberately implausible player (49,854 rounds), which the article uses to demonstrate outlier handling.

## What the analysis covers

- Data quality checks
- Sample ratio mismatch (SRM) checks: binomial, chi-square, z-test, G-test and Bayesian
- Outlier detection and removal
- Retention comparison: z-test, chi-square and logistic regression
- Bootstrap confidence interval for the retention gap
- Bayesian A/B test (Beta-Binomial)
- Game rounds: Mann-Whitney U test
- Power analysis

## Files

| File | What it is |
|---|---|
| `make_synthetic.py` | Generates the dataset (fixed random seed, so the output is reproducible) |
| `cookie_cats_synthetic.csv` | The generated dataset |
| `cookie_cats.ipynb` | The full analysis notebook |
| `cookie_cats.md` | The full Blog notebook |
| `requirements.txt` | Python libraries needed |
| `LICENSE` | MIT licence (code) |
| `LICENSE-DATA.md` | CC0 licence (data) |

## How to run it

1. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
2. (Optional) Regenerate the data. It recreates `cookie_cats_synthetic.csv`:
   ```
   python make_synthetic.py
   ```
3. Open `cookie_cats.ipynb` in Jupyter or VS Code and run all cells.

## Licences

- **Code:** MIT (see `LICENSE`)
- **Data:** CC0 1.0, public domain dedication (see `LICENSE-DATA.md`)

## Author

Mansi Bramta

## Links

| Resource | Link |
|---|---|
| LinkedIn | [Mansi Bramta](https://www.linkedin.com/in/mansi-bramta-65358741b) |
| Medium blog | [Learning A/B Testing With a Mobile Game: A Complete Walkthrough](https://medium.com/@mansibramta12/learning-a-b-testing-with-a-mobile-game-a-complete-walkthrough-cf233d437ac2) |
| Kaggle notebook (real data) | [ab_testing](https://www.kaggle.com/code/mansibramta/ab-testing) |
