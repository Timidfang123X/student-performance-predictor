# Student Performance Prediction Project

## Overview

This project uses machine learning to predict student exam performance based on various factors such as study habits, attendance, family background, and academic history. The goal is to identify which features are most important for predicting student success and compare the performance of different machine learning models.

The project uses the **Student Performance Dataset** from the UCI Machine Learning Repository, which contains information about Portuguese secondary school students and their mathematics exam scores. We train three different models (Linear Regression, Random Forest, and Gradient Boosting) to predict final exam grades and analyze which factors matter most.

This project demonstrates a complete machine learning workflow, from data exploration and visualization to model training, evaluation, and interpretation. It's designed to be educational and accessible, with clear explanations suitable for beginners in machine learning.

## Dataset

The dataset is automatically downloaded from the UCI ML Repository when you run the notebook. It contains information about 395 students, including:
- Demographic information (age, gender, address, family size)
- Parental background (education level, job type)
- Academic factors (study time, past failures, absences)
- Social and lifestyle factors (free time, going out, health)
- Target variable: Final exam grade (G3) on a 0-20 scale

**Dataset Source:** [UCI ML Repository - Student Performance](https://archive.ics.uci.edu/ml/datasets/Student+Performance)

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

1. **Clone or download this project** to your local machine.

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```
   
   Then activate it:
   - On Windows:
     ```bash
     venv\Scripts\activate
     ```
   - On macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

3. **Install required packages**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook**:
   ```bash
   jupyter notebook
   ```

5. **Open the notebook**: In the Jupyter interface, open `student_performance_experiments.ipynb`

6. **Run all cells**: You can run cells individually by pressing `Shift + Enter`, or run all cells from the menu: `Cell > Run All`

The notebook will automatically download the dataset when you run the data loading cell.

## Project Structure

```
.
├── student_performance_experiments.ipynb  # Main Jupyter notebook
├── requirements.txt                        # Python dependencies
├── README.md                              # This file
└── data/                                  # Dataset folder (created automatically)
    ├── student.zip                        # Downloaded dataset
    └── student-mat.csv                    # Extracted data file
```

## What the Project Does

1. **Data Exploration**: Loads and explores the student performance dataset, showing summary statistics and visualizations
2. **Data Preprocessing**: Converts categorical features to numeric format and splits data into training/testing sets
3. **Model Training**: Trains three different machine learning models:
   - Linear Regression
   - Random Forest Regressor
   - Gradient Boosting Regressor
4. **Model Evaluation**: Compares models using metrics like MAE, RMSE, and R²
5. **Feature Importance Analysis**: Identifies which features are most predictive of exam performance
6. **Interpretation**: Provides insights about what factors matter most for student success

## Mini Research Questions

This project addresses several research questions:

### 1. Which features seem most predictive of exam scores?

The feature importance analysis reveals that:
- **Past failures** are consistently the strongest predictor across all models
- **Study time** significantly impacts exam performance
- **Absences** (attendance) are crucial for student success
- **Family educational support** and **parental education level** also play important roles

### 2. Do tree-based models outperform linear models on this dataset?

Yes! The results consistently show that:
- **Gradient Boosting** achieves the best performance (highest R² score)
- **Random Forest** performs second best
- **Linear Regression** has the lowest performance

This suggests that the relationships between student features and exam performance are **non-linear** and complex, which tree-based models can capture better than simple linear relationships.

### 3. How big is the performance gap?

The performance gap between models varies, but typically:
- Gradient Boosting achieves R² scores around **0.20-0.30** (explaining 20-30% of variance)
- Random Forest achieves R² scores around **0.15-0.25**
- Linear Regression achieves R² scores around **0.10-0.20**

**Note**: The R² scores may seem low, but this is expected because:
- We're predicting from factors other than previous grades (we excluded G1 and G2)
- Predicting human performance is inherently difficult
- The models still provide valuable insights about which factors matter

The gap between tree-based models and linear regression demonstrates that **non-linear models are better suited** for this type of prediction problem.

## Key Findings

1. **Academic History Matters**: Students with past failures are at higher risk of poor performance
2. **Study Habits Are Crucial**: More study time correlates strongly with better exam scores
3. **Attendance Counts**: Regular attendance (fewer absences) is important for success
4. **Family Environment Plays a Role**: Educational support and parental background influence outcomes
5. **Complex Relationships**: Non-linear models (tree-based) outperform simple linear models

## Technical Details

- **Programming Language**: Python 3.8+
- **Main Libraries**: pandas, numpy, scikit-learn, matplotlib, seaborn
- **Models Used**: Linear Regression, Random Forest, Gradient Boosting
- **Evaluation Metrics**: Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), R-squared (R²)
- **Data Split**: 80% training, 20% testing

## Future Improvements

Potential extensions to this project:
- Try more advanced models (XGBoost, Neural Networks)
- Include G1 and G2 as features (would improve accuracy but less interesting for prediction)
- Analyze feature interactions
- Collect additional relevant features
- Investigate outliers and edge cases
- Implement cross-validation for more robust evaluation

## License

This project is for educational purposes. The dataset is from the UCI Machine Learning Repository and is publicly available.

## Contact

This project was created as a demonstration of machine learning techniques for educational purposes. Feel free to use and modify it for learning!

---

**Happy Learning!**

