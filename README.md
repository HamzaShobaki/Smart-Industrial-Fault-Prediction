# ⚙️ Smart Industrial Fault Prediction

## 📖 Project Overview
Unplanned mechanical breakdowns in industrial manufacturing lines cause severe financial losses and safety hazards. This project builds an automated Smart Industrial Fault Prediction system that monitors real-time telemetry sensors on rotary machinery (such as industrial milling machines) to detect imminent mechanical failures before they occur.

Operating under the Software-Only Track for the IoT Machine Learning course, this system utilizes the UCI AI4I 2020 dataset to predict and classify machine failures.

## 🎯 Objectives & Research Question

**Objective:**
To build, evaluate, and compare an end-to-end machine learning pipeline that handles highly imbalanced industrial telemetry data.

**Research Question:**
Under stratified 5-fold cross-validation on imbalanced industrial sensor data, to what extent do tree-based ensemble models (Random Forest, Gradient Boosting) and RBF-kernel SVMs improve the Macro-F1 score and minority-class Recall compared to a regularized Logistic Regression baseline?

## 📊 Dataset & Features

**Dataset:** UCI AI4I 2020 Predictive Maintenance Dataset  
**Size:** 10,000 instances, 14 columns (96.61% Normal, 3.39% Machine Failure).

**Input Features:**
* Air temperature [K]
* Process temperature [K]
* Rotational speed [rpm]
* Torque [Nm]
* Tool wear [min]
* Type (Product Quality: L, M, H)

**Target Labels:**
* **Primary:** Machine failure (0 = Normal, 1 = Fault)
* **Diagnostic:** TWF (Tool Wear), HDF (Heat Dissipation), PWF (Power), OSF (Overstrain), RNF (Random).

## 🚀 Project Progress

### ✅ Phase 1: Setup & Proposal
- Problem definition and dataset acquisition (`ai4i2020.csv`).
- Formal project proposal with related works.
- Initial repository setup and exploratory data analysis (EDA).

### ✅ Phase 2: Stream Simulation & Baseline Model (Current Phase)
- **Live Stream Simulation (`stream.py`):** Replays industrial sensor readings row-by-row with a 0.5-second delay to simulate real-time IoT telemetry.
- **Data Cleaning & Preprocessing (`Base line_model 2.ipynb`):** Verified zero missing/duplicate values, removed leakage columns, applied a 70/30 stratified split, and wrapped `StandardScaler` + `OneHotEncoder` inside a `scikit-learn` Pipeline.
- **Baseline Modeling & Evaluation:** Trained and compared regularized Logistic Regression (**Ridge L2** vs. **Lasso L1**) with `class_weight='balanced'` using **Stratified 5-Fold Cross-Validation**.

#### 📈 Phase 2 Baseline Results

| Model | CV Accuracy | CV Precision (Fault) | CV Recall (Fault) | CV Macro-F1 | Test Macro-F1 | Test Recall (Fault) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Ridge - L2)** | 0.8246 | 0.1406 | 0.8145 | 0.5702 | 0.5738 | 0.7941 |
| **Logistic Regression (Lasso - L1)** | 0.8247 | 0.1407 | 0.8145 | 0.5704 | 0.5735 | 0.7941 |

*Key Takeaway:* Both linear baselines achieved ~80% minority-class Recall but low Precision (~14.1%), confirming non-linear failure boundaries and motivating the transition to tree-based ensembles (Random Forest and Gradient Boosting) in Phase 3.

## 📂 Repository Structure

```text
├── data/
│   └── ai4i2020.csv                     # The main dataset (10,000 rows)
├── notebooks/
│   ├── 01_EDA_and_Setup.ipynb           # Phase 1: Data exploration and initial setup
│   └── Base line_model 2.ipynb          # Phase 2: Regularized Logistic Regression (Ridge vs. Lasso)
├── docs/
│   ├── Phase_1_Proposal.pdf             # Phase 1: Project Proposal Document
│   └── Phase_2_Progress_Report.pdf      # Phase 2: Progress Report
├── stream.py                            # Phase 2: Live sensor stream simulator
├── requirements.txt                     # Project Python dependencies
└── README.md
```

## 🛠️ Installation & Usage

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Run the live sensor stream simulator (Phase 2):**
```bash
python stream.py
```

3. **Run the Phase 2 Base line model (Ridge vs. Lasso with 5-Fold CV):**
```bash
jupyter notebook "Base line_model 2.ipynb"
```






