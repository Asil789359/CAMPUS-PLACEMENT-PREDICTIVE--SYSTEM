import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import argparse

# Simulate training data
def simulate_data(n_samples=1000):
    np.random.seed(42)
    data = []
    for _ in range(n_samples):
        gpa = np.random.uniform(0, 4.0)
        skills = np.random.choice(['Python', 'Java', 'C++', 'SQL', 'Machine Learning', 'Data Analysis'], size=np.random.randint(1, 6), replace=False)
        projects = np.random.randint(0, 11)
        # Simple logic for placement: higher GPA, more skills, more projects increase chance
        placed = 1 if (gpa > 2.5 and len(skills) > 2 and projects > 3) or np.random.random() < 0.3 else 0
        data.append({'GPA': gpa, 'Skills': skills, 'Projects': projects, 'Placed': placed})
    return pd.DataFrame(data)

# Preprocess data
def preprocess_data(df):
    df['Skills_Count'] = df['Skills'].apply(len)
    X = df[['GPA', 'Skills_Count', 'Projects']]
    y = df['Placed']
    return X, y

# Train model
def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"Model Accuracy: {accuracy_score(y_test, y_pred):.2f}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    return model

# Predict placement probability
def predict_placement(model, gpa, skills, projects):
    skills_count = len(skills.split(',')) if isinstance(skills, str) else len(skills)
    input_data = pd.DataFrame([[gpa, skills_count, projects]], columns=['GPA', 'Skills_Count', 'Projects'])
    prob = model.predict_proba(input_data)[0][1]
    return prob

if __name__ == "__main__":
    # Simulate and train model
    df = simulate_data()
    X, y = preprocess_data(df)
    model = train_model(X, y)

    # Command-line interface
    parser = argparse.ArgumentParser(description='Predict campus placement probability.')
    parser.add_argument('--gpa', type=float, required=True, help='Student GPA (0-4.0)')
    parser.add_argument('--skills', type=str, required=True, help='Comma-separated list of skills (e.g., Python,Java)')
    parser.add_argument('--projects', type=int, required=True, help='Number of projects (0-10)')

    args = parser.parse_args()
    prob = predict_placement(model, args.gpa, args.skills, args.projects)
    print(f"Placement Probability: {prob:.2f}")
