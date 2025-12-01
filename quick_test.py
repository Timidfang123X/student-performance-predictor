"""
Quick test script to verify the notebook code works.
Run this with: python quick_test.py
"""

print("="*80)
print("QUICK TEST: Verifying Notebook Components")
print("="*80)

# Test imports
print("\n[1/5] Testing imports...")
try:
    import pandas as pd
    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.preprocessing import LabelEncoder
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("   ✓ All imports successful!")
except ImportError as e:
    print(f"   ✗ Import error: {e}")
    print("   → Run: pip install pandas numpy scikit-learn matplotlib seaborn")
    exit(1)

# Test data loading
print("\n[2/5] Testing data download and loading...")
try:
    import urllib.request
    import zipfile
    import os
    
    dataset_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"
    
    if not os.path.exists('data'):
        os.makedirs('data')
    
    zip_path = 'data/student.zip'
    if not os.path.exists(zip_path):
        print("   Downloading dataset (this may take a moment)...")
        urllib.request.urlretrieve(dataset_url, zip_path)
    
    if not os.path.exists('data/student-mat.csv'):
        print("   Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall('data')
    
    df = pd.read_csv('data/student-mat.csv', sep=';')
    print(f"   ✓ Dataset loaded! ({df.shape[0]} students, {df.shape[1]} features)")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Test preprocessing
print("\n[3/5] Testing data preprocessing...")
try:
    feature_columns = ['school', 'sex', 'age', 'address', 'famsize', 'Pstatus',
                       'Medu', 'Fedu', 'Mjob', 'Fjob', 'reason', 'guardian',
                       'traveltime', 'studytime', 'failures', 'schoolsup', 'famsup',
                       'paid', 'activities', 'nursery', 'higher', 'internet',
                       'romantic', 'famrel', 'freetime', 'goout', 'Dalc', 'Walc',
                       'health', 'absences']
    
    X = df[feature_columns].copy()
    y = df['G3'].copy()
    
    for col in X.columns:
        if X[col].dtype == 'object':
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"   ✓ Data preprocessed! (Train: {X_train.shape[0]}, Test: {X_test.shape[0]})")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Test model training
print("\n[4/5] Testing model training...")
try:
    linear_model = LinearRegression()
    rf_model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10)
    gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42, max_depth=5)
    
    linear_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)
    gb_model.fit(X_train, y_train)
    print("   ✓ All 3 models trained successfully!")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

# Test evaluation
print("\n[5/5] Testing model evaluation...")
try:
    def evaluate_model(model, X_test, y_test):
        y_pred = model.predict(X_test)
        return {
            'MAE': mean_absolute_error(y_test, y_pred),
            'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
            'R²': r2_score(y_test, y_pred)
        }
    
    results = {
        'Linear Regression': evaluate_model(linear_model, X_test, y_test),
        'Random Forest': evaluate_model(rf_model, X_test, y_test),
        'Gradient Boosting': evaluate_model(gb_model, X_test, y_test)
    }
    
    print("\n   Model Performance:")
    for name, metrics in results.items():
        print(f"   {name:20s} R² = {metrics['R²']:.3f}, MAE = {metrics['MAE']:.2f}")
    
    print("\n   ✓ All models evaluated successfully!")
except Exception as e:
    print(f"   ✗ Error: {e}")
    exit(1)

print("\n" + "="*80)
print("✓ ALL TESTS PASSED! Your notebook is ready to use.")
print("="*80)
print("\nTo run the full notebook:")
print("  1. Install Jupyter: pip install jupyter notebook")
print("  2. Launch Jupyter: jupyter notebook")
print("  3. Open: student_performance_experiments.ipynb")
print("  4. Run all cells: Cell > Run All")
print("="*80)

