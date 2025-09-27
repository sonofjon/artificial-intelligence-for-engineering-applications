"""Assignment 1.

ANN example for classification of breast cancer dataset.
"""

import matplotlib.pyplot as plt
from matlab_confusion_matrix import plot_ml_confusion_matrices
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler

# Load the breast cancer dataset
data = loadmat("BreastCancerDataset.mat")

# Define input and output variables:
x = data["Input"]
t = data["Output"]

# Convert one-hot encoded labels to single labels
t = t.argmax(axis=1)

# Normalize the input
#   MinMaxScaler - scales and shifts the values in the input data x to be
#   within the range [0, 1]: x_scaled = (x - min(x)) / (max(x) - min(x))
scaler = MinMaxScaler()
x = scaler.fit_transform(x)

# Choose a Training Function
#   For MLPClassifier solver options, see scikit-learn documentation
#   - 'adam' - Adam optimizer (popular default choice, works well in most cases)
#   - 'lbfgs' - Limited-memory BFGS (common for smaller datasets, < 1000 samples)
#   - 'sgd' - Stochastic gradient descent (used for larger datasets or when
#             memory is constrained
solver = "adam"

# Create a Pattern Recognition Network
# Single hidden layer NN
hidden_layer_size = 10  # check for different number of hidden layer neurons
net = MLPClassifier(
    hidden_layer_sizes=(hidden_layer_size,),
    solver=solver,
    max_iter=1000,
    random_state=42,
)

# Two hidden layer NN
# hidden_layer_size1 = 22
# hidden_layer_size2 = 20
# net = MLPClassifier(
#     hidden_layer_sizes=(hidden_layer_size1, hidden_layer_size2),
#     solver=solver,
#     max_iter=1000,
#     random_state=42,
# )

# Three hidden layer NN
# hidden_layer_size1 = 15
# hidden_layer_size2 = 20
# hidden_layer_size3 = 25
# net = MLPClassifier(
#     hidden_layer_sizes=(
#         hidden_layer_size1,
#         hidden_layer_size2,
#         hidden_layer_size3,
#     ),
#     solver=solver,
#     max_iter=1000,
#     random_state=42,
# )

# Division of Data for Training, Validation, Testing
# Training set: 70%, Validation+Test set: 30%
# Then split the 30% into Validation: 15% and Test: 15%
x_train, x_temp, t_train, t_temp = train_test_split(
    x,
    t,
    test_size=0.30,
    random_state=42,
)
x_val, x_test, t_val, t_test = train_test_split(
    x_temp,
    t_temp,
    test_size=0.50,
    random_state=42,
)

# Train the Network
net.fit(x_train, t_train)

# Test the Network with a new dataset
#   (we do not have new testset in this example)
# y = net.predict(x)
# performance = net.score(x, t)
# print(f"Performance: {performance}")

# View the Network
print("Network Architecture:")
print(f"Hidden layers: {net.hidden_layer_sizes}")
print(f"Solver: {net.solver}")
print(f"Number of iterations: {net.n_iter_}")
print(f"Training accuracy: {net.score(x_train, t_train):.4f}")
print(f"Validation accuracy: {net.score(x_val, t_val):.4f}")
print(f"Test accuracy: {net.score(x_test, t_test):.4f}")

# Generate predictions for all datasets
y_train_pred = net.predict(x_train)
y_val_pred = net.predict(x_val)
y_test_pred = net.predict(x_test)

# Plot confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(8, 8))

plot_ml_confusion_matrices(
    t_train,
    y_train_pred,  # Training results
    t_val,
    y_val_pred,  # Validation results
    t_test,
    y_test_pred,  # Test results
    axes=axes,
    class_labels=["Benign", "Malignant"],
)

plt.tight_layout()
plt.savefig(
    "assignment-1-test-confusion-matrix.pdf",
    format="pdf",
    bbox_inches="tight",
)
print("Confusion matrices saved as 'assignment-1-test-confusion-matrix.pdf'")

plt.show()
