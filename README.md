# Heart Disease Classification Modeling

![Random Forest Sample Decision Tree](./assets/sample_tree_structure.png)

## Overview

This project presents a comprehensive machine learning analysis for predicting heart disease based on clinical patient records. The analysis was conducted as part of the **BI-ML1 course at FIT CTU in 2025**.

The dataset contains anonymized medical and demographic information from patients, including vital signs, laboratory results, and clinical assessments. Through systematic model development, internal structure analysis, and rigorous evaluation, this project demonstrates the application of supervised learning techniques to a critical healthcare challenge.

## Dataset

The analysis uses clinical patient records containing the following features:

- **Demographic:** Age, Sex
- **Vital Signs:** Resting Blood Pressure, Maximum Heart Rate
- **Laboratory Results:** Cholesterol levels, Fasting Blood Sugar
- **Clinical Assessments:** Chest Pain Type, Resting ECG results, Exercise-Induced Angina, ST Slope, Oldpeak
- **Target Variable:** Heart Disease (binary: presence/absence)

The dataset includes 734 patient records with 11 features and 1 target variable.

## Impact and Purpose

Heart disease remains a leading cause of mortality worldwide, making accurate predictive models increasingly valuable for clinical decision-making. Through machine learning analysis, this project aims to:

- **Support early detection** - Identifying high-risk individuals enables timely intervention and preventive care
- **Optimize resource allocation** - Risk stratification helps healthcare providers prioritize patients requiring immediate attention
- **Enable evidence-based screening** - Data-driven models complement traditional clinical assessment methods
- **Improve patient outcomes** - Earlier identification of at-risk patients can lead to better treatment outcomes

The analysis demonstrates how machine learning pipelines can transform clinical data into actionable predictions while maintaining interpretability through standardized medical measurements.

## Analysis Methodology

The analysis progresses through several systematic stages:

1. **Data Partitioning**: Separation of training/validation and test sets to ensure unbiased performance evaluation
2. **Exploratory Data Analysis**: Examination of dataset structure, data quality, feature distributions, and target balance
3. **Preprocessing Pipeline**: Systematic data preparation including missing value handling, feature scaling, and categorical encoding
4. **Model Development**: Comparative evaluation of multiple classification algorithms with hyperparameter optimization via cross-validation grid search
5. **Model Selection**: Selection of the best-performing model based on validation metrics
6. **Model Analysis**: Examination of the selected model's internal structure, including base learner depth distribution, permutation feature importance, and decision tree visualization
7. **Final Evaluation**: Performance assessment on holdout test data to verify generalization capability

## Usage

To explore the analysis:

**Clone the repository:**
```bash
git clone https://github.com/T-im4i-k/heart-disease-classification.git
cd heart-disease-classification
```

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Run the analysis notebook:**
```bash
cd src/
jupyter notebook analysis.ipynb
```

The notebook contains all preprocessing steps, model development, hyperparameter tuning, evaluation metrics, and detailed findings.

## References

**Python Libraries:**
- [pandas](https://pandas.pydata.org/) - Data manipulation and analysis
- [NumPy](https://numpy.org/) - Numerical computing
- [scikit-learn](https://scikit-learn.org/) - Machine learning models and preprocessing
- [Plotly](https://plotly.com/python/) - Interactive visualizations
- [Matplotlib](https://matplotlib.org/) — tree visualizations

**AI Assistance:**
- ChatGPT-4.1 (OpenAI) - Code suggestions and documentation
- ChatGPT-4o (OpenAI) - Analysis guidance and text refinement

---

**Course**: BI-ML1 | **Institution**: FIT CTU | **Year**: 2025
