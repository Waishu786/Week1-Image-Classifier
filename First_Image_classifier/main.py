from sklearn.datasets import load_digits

# Load handwritten digit dataset
digits = load_digits()

# Display dataset information
print("Images shape:", digits.images.shape)
print("First 10 labels:", digits.target[:10])

import matplotlib.pyplot as plt

# Create a figure with 10 subplots
fig, axes = plt.subplots(2, 5, figsize=(12, 5))

# Flatten axes for easy iteration
axes = axes.ravel()

# Display first 10 images
for i in range(10):

    axes[i].imshow(digits.images[i], cmap="gray")

    axes[i].set_title(f"Label: {digits.target[i]}")

    axes[i].axis("off")

# Adjust layout
plt.tight_layout()

# Display figure
plt.show()


X = digits.data

y = digits.target

print("X shape:", X.shape)
print("y shape:", y.shape)


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


from sklearn.neighbors import KNeighborsClassifier

# Store accuracy results
results = {}

# Test different K values
for k in [1, 3, 5, 9]:

    # Create model
    model = KNeighborsClassifier(n_neighbors=k)

    # Train model
    model.fit(X_train, y_train)

    # Calculate test accuracy
    accuracy = model.score(X_test, y_test)

    # Save result
    results[k] = accuracy

# Display results
print("\nKNN Accuracy Comparison")

for k, accuracy in results.items():
    print(f"K = {k}: Accuracy = {accuracy * 100:.2f}%")



print("\nK Value       Test Accuracy")

for k, accuracy in results.items():
    print(f"{k:<14} {accuracy * 100:.2f}%")


# Find the best K value
best_k = max(results, key=results.get)

# Create the best model
best_model = KNeighborsClassifier(n_neighbors=best_k)

# Train using training data
best_model.fit(X_train, y_train)

# Predict test images
predictions = best_model.predict(X_test)

# Display predictions
fig, axes = plt.subplots(2, 5, figsize=(12, 6))

axes = axes.ravel()

for i in range(10):

    axes[i].imshow(X_test[i].reshape(8, 8), cmap="gray")

    actual = y_test[i]
    predicted = predictions[i]

    if actual == predicted:
        color = "green"
    else:
        color = "red"

    axes[i].set_title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color=color
    )

    axes[i].axis("off")

plt.tight_layout()
plt.show()

print("Best K value:", best_k)
print("Best Test Accuracy:", results[best_k] * 100, "%")




from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
lr_model = LogisticRegression(max_iter=2000)

# Train model
lr_model.fit(X_train, y_train)

# Calculate accuracy
lr_accuracy = lr_model.score(X_test, y_test)

print("Logistic Regression Accuracy:",
      lr_accuracy * 100, "%")