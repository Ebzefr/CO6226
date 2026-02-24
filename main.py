import pandas as pd
import numpy as np

from naive_bayes import NaiveBayesClassifier
from evaluation_metrics import calculate_confusion_matrix, print_classification_report


# Load dataset
print("STUDENT PERFORMANCE CLASSIFICATION")

df = pd.read_csv('student-scores.csv')
print(f"\nDataset loaded: {len(df)} records")

# Preprocessing
print("\n")
print("PREPROCESSING")

print(f"Total missing values: {df.isnull().sum().sum()}")

# Encode categorical variables
df['part_time_job_encoded'] = df['part_time_job'].map({True: 1, False: 0})
df['extracurricular_encoded'] = df['extracurricular_activities'].map({True: 1, False: 0})
df['gender_encoded'] = df['gender'].map({'male': 1, 'female': 0})

# Calculate average score
score_columns = ['math_score', 'history_score', 'physics_score', 
                 'chemistry_score', 'biology_score', 'english_score', 
                 'geography_score']
df['average_score'] = df[score_columns].mean(axis=1)

# Create performance categories
def categorize_performance(score):
    if score >= 80:
        return 'High'
    elif score >= 60:
        return 'Medium'
    else:
        return 'Low'

df['performance_level'] = df['average_score'].apply(categorize_performance)

print("\nPerformance Level Distribution:")
print(df['performance_level'].value_counts())

# Prepare features and target
feature_columns = ['part_time_job_encoded', 'absence_days', 
                   'extracurricular_encoded', 'weekly_self_study_hours', 
                   'gender_encoded']

X = df[feature_columns].values
y = df['performance_level'].values

# Train-test split
print("\n")
print("TRAIN-TEST SPLIT")

np.random.seed(42)
indices = np.random.permutation(len(X))

train_size = int(0.8 * len(X))
X_train = X[indices[:train_size]]
y_train = y[indices[:train_size]]
X_test = X[indices[train_size:]]
y_test = y[indices[train_size:]]

print(f"\nTraining set: {len(X_train)} samples")
print(f"Testing set: {len(X_test)} samples")

# Train classifier
print("\n")
print("TRAINING")

classifier = NaiveBayesClassifier()
classifier.fit(X_train, y_train)

# Predictions
print("\n")
print("PREDICTIONS")

train_predictions = classifier.predict(X_train)
test_predictions = classifier.predict(X_test)

train_accuracy = classifier.score(X_train, y_train)
test_accuracy = classifier.score(X_test, y_test)

print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
print(f"Testing Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")

# Sample predictions
print("\nSample Predictions:")
print(f"{'Predicted':<12} {'Actual':<12} {'Correct?'}")
print("-" * 40)
for i in range(10):
    correct = "✓" if test_predictions[i] == y_test[i] else "✗"
    print(f"{test_predictions[i]:<12} {y_test[i]:<12} {correct}")

# Evaluation
print("\n")
print("EVALUATION METRICS")

# Confusion matrix
conf_matrix = calculate_confusion_matrix(y_test, test_predictions, classifier.classes)

print("\nConfusion Matrix:")
print("              Predicted")
print("              ", end="")
for c in classifier.classes:
    print(f"{c:>10}", end="")
print("\nActual")

for i, c in enumerate(classifier.classes):
    print(f"{c:>10}", end="    ")
    for j in range(len(classifier.classes)):
        print(f"{conf_matrix[i][j]:>10}", end="")
    print()

# Detailed metrics
print_classification_report(y_test, test_predictions, classifier.classes)

print("\n")
print("CLASSIFICATION COMPLETE")
