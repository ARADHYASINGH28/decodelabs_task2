from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("========== AI Data Classification Project ==========")

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Display Dataset Information
print("\nDataset Loaded Successfully!")
print("Dataset Shape:", X.shape)
print("Classes:", iris.target_names)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nData Split Completed")
print("Training Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Create Model
model = DecisionTreeClassifier(random_state=42)

# Train Model
model.fit(X_train, y_train)

print("\nModel Trained Successfully!")

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("\n========== RESULTS ==========")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nFirst 5 Actual Values:    ", y_test[:5])
print("First 5 Predicted Values: ", predictions[:5])

# Test with New Sample
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nSample Input:", sample)
print("Predicted Flower:", iris.target_names[prediction][0])

print("\nProject Completed Successfully!")