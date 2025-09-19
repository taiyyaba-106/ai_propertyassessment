import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset
try:
    df = pd.read_csv('properties.csv')
    df = df.sample(n=10000, random_state=42)  # Limit to 10,000 records
    print("Dataset loaded and sampled (10,000 rows).")
    print(f"Shape: {df.shape}\n")
except:
    print("Error loading file. Please check the filename/path.")
    exit()

# 2. Quick overview
print("=== First 5 Rows ===")
print(df.head())

# Optional: Create location_rating (dummy from zip_code)
df['location_rating'] = df['zip_code'] % 10  # Simplified proxy

# 3. Risk level assignment logic
def assign_risk(row):
    if row['price'] >= 600000 and row['location_rating'] >= 7:
        return 'low'   #Low: expensive, high-location-rating properties
    elif row['price'] >= 300000:
        return 'medium'  #Medium: medium-price properties
    else:
        return 'high'   #High: cheap and low-rated location'

df['risk_level'] = df.apply(assign_risk, axis=1)

print("\n=== Risk Level Distribution ===")
print(df['risk_level'].value_counts())

# 4. Statistical Summary
print("\n=== Statistical Summary ===")
print(df[['price', 'bed', 'bath', 'acre_lot', 'house_size', 'location_rating']].describe())

# 5. Select features
features = ['price', 'bed', 'bath', 'acre_lot', 'house_size', 'location_rating']
X = df[features]
y = df['risk_level']

# Handle missing values
X.fillna(0, inplace=True)

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 7. Model training
print("\n Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)

# 8. Evaluation
print("\n=== Model Evaluation ===")
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Accuracy: {accuracy:.2%}")

# Precision, Recall, F1
precision = precision_score(y_test, y_pred, average='weighted')
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"✅ Precision: {precision:.2%}")
print(f"✅ Recall:    {recall:.2%}")
print(f"✅ F1 Score:  {f1:.2%}")

# Classification report
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred))

# 9. Confusion Matrix with Heatmap
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.title('Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.show()

# 10. Feature Importance
importance = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
print("\n=== Feature Importance ===")
print(importance)

plt.figure(figsize=(10, 5))
importance.plot(kind='bar', title='Feature Importance for Risk Prediction')
plt.ylabel('Importance Score')
plt.tight_layout()
plt.show()

# 11. Sample Prediction
print("\n=== 🔮 Sample Prediction ===")
sample_property = {
    'price': 350000,
    'bed': 3,
    'bath': 2,
    'acre_lot': 0.12,
    'house_size': 1800,
    'location_rating': 7
}
sample_df = pd.DataFrame([sample_property])
prediction = model.predict(sample_df)[0]
probabilities = model.predict_proba(sample_df)[0]

print(f"Property Features: {sample_property}")
print(f"🔍 Predicted Risk Level: {prediction}")
print("📊 Probability for each class:")
for i, cls in enumerate(model.classes_):
    print(f"  {cls}: {probabilities[i]:.1%}")
