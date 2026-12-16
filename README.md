# Student Math Score Prediction — Linear Regression

An end-to-end Machine Learning regression project that predicts students' **`MathScore`** based on their reading/writing scores and demographic/study background using `Expanded_data_with_more_features.csv`.

---

## 📊 Dataset Overview
* **Rows:** 30,641 students
* **Original Columns:** 15 (10 categorical, 4 numerical, 1 redundant index column `Unnamed: 0`)
* **Target Variable:** `MathScore`
* **Features:** 18 encoded features (after preprocessing)

---

## 🛠️ Project Workflow

1. **Dataset Exploration:** Inspected dataset shape, data types, summary statistics, and missing value percentages.
2. **Data Preprocessing:**
   * Dropped the redundant `Unnamed: 0` column.
   * Imputed missing values: **Median** for `NrSiblings` and **Mode** for categorical columns.
   * Handled score outliers using **IQR Capping** (`MathScore`, `ReadingScore`, `WritingScore`).
   * Applied **Ordinal Encoding** for ordered features (`WklyStudyHours`, `PracticeSport`, `ParentEduc`) and **One-Hot Encoding** (`drop_first=True`) for nominal features.
3. **Exploratory Data Analysis (EDA):** Visualized target distribution (`MathScore` follows a near-normal distribution) and analyzed feature correlations (`ReadingScore` $r = 0.82$, `WritingScore` $r = 0.81$).
4. **Train-Test Split & Feature Scaling:**
   * Split data into **80% Train (24,512)** and **20% Test (6,129)** with `random_state=42`.
   * Applied `StandardScaler` (`fit_transform` on train, `transform` on test) to prevent data leakage.
5. **Model Training & Evaluation:** Trained a `LinearRegression` model from `scikit-learn` and evaluated it using $R^2$, MSE, RMSE, and MAE.
6. **Visualization:** Plotted **Actual vs. Predicted** scores and the **Residuals Distribution**.

---

## 📈 Model Performance

| Metric | Score |
| :--- | :---: |
| **Train $R^2$** | `0.8737` |
| **Test $R^2$** | `0.8708` |
| **MSE** | `29.7133` |
| **RMSE** | `5.4510` |
| **MAE** | `4.3574` |

### Key Takeaways
* **No Overfitting:** Train $R^2$ (`0.8737`) and Test $R^2$ (`0.8708`) are nearly identical, showing strong generalization.
* **Top Predictors:** `WritingScore`, `ReadingScore`, `Gender`, `LunchType`, `EthnicGroup`, and `TestPrep`.
* **Residuals:** Normally distributed around zero, confirming no major prediction bias.

---

## 💻 Tech Stack
* **Language:** Python
* **Libraries:** `Pandas`, `NumPy`, `Matplotlib`, `Seaborn`, `Scikit-Learn`

---

## 🚀 How to Run
```bash
# 1. Clone the repository
git clone [https://github.com/Salah-Eldin01/](https://github.com/Salah-Eldin01/)<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn

# 3. Open and run the Jupyter Notebook
jupyter notebook
