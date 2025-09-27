"""Assignment 1.

ANN example for classification of Auto MPG dataset.
"""

import matplotlib.pyplot as plt
import numpy as np
from matlab_confusion_matrix import plot_ml_confusion_matrices
from sklearn.metrics import classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MinMaxScaler


def load_auto_mpg_data():
    """Load and preprocess the auto MPG dataset for origin classification.

    Classifies cars as American (0), European (1), or Japanese (2) based on
    their technical characteristics: MPG, cylinders, displacement, horsepower,
    weight, acceleration, and model year.

    Returns the preprocessed features and origin classification labels.
    """
    # Read the data file
    data = []
    with open("auto+mpg/auto-mpg.data") as file:
        for line in file:
            parts = line.strip().split()
            if len(parts) >= 8:  # Ensure we have all necessary columns
                # Convert numeric values, handle missing horsepower values
                try:
                    mpg = float(parts[0])
                    cylinders = float(parts[1])
                    displacement = float(parts[2])
                    # Handle missing horsepower values (marked as "?")
                    horsepower = float(parts[3]) if parts[3] != "?" else np.nan
                    weight = float(parts[4])
                    acceleration = float(parts[5])
                    model_year = float(parts[6])
                    origin = float(parts[7])

                    data.append(
                        [
                            mpg,
                            cylinders,
                            displacement,
                            horsepower,
                            weight,
                            acceleration,
                            model_year,
                            origin,
                        ]
                    )
                except ValueError:
                    continue  # Skip lines with parsing errors

    data = np.array(data)

    # Separate features and target - classify by origin
    # Features: mpg, cylinders, displacement, horsepower, weight,
    #           acceleration, model_year
    # Target: origin (1=American, 2=European, 3=Japanese)
    #         origin is the 8th column (index 7)
    origin_labels = data[:, 7].astype(int)
    features = data[:, 0:7]

    # Handle missing horsepower values by using median imputation
    #   horsepower is now the 4th feature (index 3)
    horsepower_col = features[:, 3]
    median_horsepower = np.nanmedian(horsepower_col)
    horsepower_col[np.isnan(horsepower_col)] = median_horsepower
    features[:, 3] = horsepower_col

    # Convert origin labels to 0-based indexing for sklearn
    # Original: 1=American, 2=European, 3=Japanese
    # New: 0=American, 1=European, 2=Japanese
    labels = origin_labels - 1

    return features, labels


# Load the auto MPG dataset
x, t = load_auto_mpg_data()

print(f"Dataset loaded: {len(x)} samples with {x.shape[1]} features")
print(
    "Features: MPG, Cylinders, Displacement, Horsepower, Weight, Acceleration, Model Year"
)
print("Target: Origin")
print(
    f"Class distribution: American cars: {np.sum(t == 0)}, "
    f"European cars: {np.sum(t == 1)}, "
    f"Japanese cars: {np.sum(t == 2)}",
)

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

# Create a Pattern Recognition Network
# Single hidden layer NN
# hidden_layer_size = 7  # check for different number of hidden layer neurons
# net = MLPClassifier(
#     hidden_layer_sizes=(hidden_layer_size,),
#     solver="lbfgs",
#     max_iter=5000,  # Increased for better convergence
#     random_state=42,
# )

# Two hidden layer NN
# hidden_layer_size1 = 10
# hidden_layer_size2 = 7
# net = MLPClassifier(
#     hidden_layer_sizes=(hidden_layer_size1, hidden_layer_size2),
#     solver="lbfgs",
#     max_iter=5000,  # Increased for better convergence
#     random_state=42,
# )

# Three hidden layer NN
hidden_layer_size1 = 10
hidden_layer_size2 = 15
hidden_layer_size3 = 7
net = MLPClassifier(
    hidden_layer_sizes=(
        hidden_layer_size1,
        hidden_layer_size2,
        hidden_layer_size3,
    ),
    solver="adam",
    max_iter=5000,  # increased for better convergence
    random_state=42,
)

# Division of Data for Training, Validation, Testing
# Training set: 70%, Validation+Test set: 30%
# Then split the 30% into Validation: 15% and Test: 15%
x_train, x_temp, t_train, t_temp = train_test_split(
    x,
    t,
    test_size=0.30,
    random_state=42,
    stratify=t,
)
x_val, x_test, t_val, t_test = train_test_split(
    x_temp,
    t_temp,
    test_size=0.50,
    random_state=42,
    stratify=t_temp,
)

# Train the Network
net.fit(x_train, t_train)

# Test the Network with a new dataset
#   (we do not have new testset in this example)
# y = net.predict(x)
# performance = net.score(x, t)
# print(f"Performance: {performance}")

# View the Network
print("\nNetwork Architecture:")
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

# Detailed per-class performance analysis
class_labels = ["American", "European", "Japanese"]
print("\nDetailed test set performance:")
print(
    classification_report(
        t_test, y_test_pred, target_names=class_labels, digits=4,
    )
)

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
    class_labels=["American", "European", "Japanese"],
)

plt.tight_layout()
plt.savefig(
    "assignment-1-confusion-matrix.pdf",
    format="pdf",
    bbox_inches="tight",
)
print("Confusion matrices saved as 'assignment-1-confusion-matrix.pdf'")

plt.show()


# Experiment with different configurations
print("\n" + "=" * 60)
print("EXPERIMENTING WITH DIFFERENT CONFIGURATIONS")
print("=" * 60)

# Different solvers to try
solvers = ["adam", "lbfgs", "sgd"]
# solvers = ["adam"]
# solvers = ["lbfgs"]

# Different hidden layer configurations
hidden_configs = [
    # (3,),  # Single layer with 10 neurons
    (5,),  # Single layer with 10 neurons
    (7,),  # Single layer with 10 neurons
    (10,),  # Single layer with 10 neurons
    (15,),  # Single layer with 10 neurons
    (20,),  # Single layer with 20 neurons
    (30,),  # Larger single layer
    (10, 5),  # Two layers
    (15, 10),  # Two layers
    (30, 20),  # Even larger two layers
    (15, 20, 10),  # Three layers - current best
    (20, 25, 15),  # Larger three layers
    (25, 30, 20),  # Even larger three layers
    (30, 40, 25),  # Much larger three layers
    (15, 25, 20, 10),  # Four layers
    (20, 30, 25, 15),  # Larger four layers
]

# Different train/test splits
test_splits = [0.2, 0.3, 0.4]

# Regularization parameters to try
alpha_values = [0.0001, 0.001, 0.01, 0.1]  # L2 regularization strength
# alpha_values = [0.0001]  # Default value
# alpha_values = [0.1]

# Store results for comparison
results = []

for solver_name in solvers:
    for hidden_config in hidden_configs:
        for test_split in test_splits:
            for alpha in alpha_values:
                try:
                    net_exp = MLPClassifier(
                        hidden_layer_sizes=hidden_config,
                        solver=solver_name,
                        max_iter=5000,
                        alpha=alpha,  # L2 regularization
                        random_state=42,
                        )

                    # Split data with current test split
                    x_train_exp, x_test_exp, t_train_exp, t_test_exp = (
                        train_test_split(
                            x,
                            t,
                            test_size=test_split,
                            random_state=42,
                            stratify=t,
                        )
                    )

                    # Train and evaluate
                    net_exp.fit(x_train_exp, t_train_exp)
                    train_acc = net_exp.score(x_train_exp, t_train_exp)
                    test_acc = net_exp.score(x_test_exp, t_test_exp)

                    # Store results
                    results.append(
                        {
                            "solver": solver_name,
                            "hidden_layers": hidden_config,
                            "test_split": test_split,
                            "alpha": alpha,
                            "train_accuracy": train_acc,
                            "test_accuracy": test_acc,
                            "iterations": net_exp.n_iter_,
                        }
                    )

                    print(
                        f"Solver: {solver_name:>6}, Hidden: {str(hidden_config):>12}, "
                        f"Test split: {test_split:.1f}, Alpha: {alpha:.4f}, "
                        f"Train acc: {train_acc:.3f}, Test acc: {test_acc:.3f}, "
                        f"Iterations: {net_exp.n_iter_}"
                    )

                except Exception as e:
                    print(
                        f"Failed - Solver: {solver_name}, Hidden: {hidden_config}, "
                        f"Test split: {test_split}, Alpha: {alpha} - Error: {e}"
                    )

# Find and display best configuration
if results:
    best_result = max(results, key=lambda x: x["test_accuracy"])
    print("\n" + "=" * 60)
    print("BEST CONFIGURATION FOUND:")
    print("=" * 60)
    print(f"Solver: {best_result['solver']}")
    print(f"Hidden layers: {best_result['hidden_layers']}")
    print(f"Test split: {best_result['test_split']}")
    print(f"Alpha (L2 regularization): {best_result['alpha']}")
    print(f"Training accuracy: {best_result['train_accuracy']:.4f}")
    print(f"Test accuracy: {best_result['test_accuracy']:.4f}")
    print(f"Iterations: {best_result['iterations']}")

    # Sort all results by test accuracy and get top 20
    sorted_results = sorted(results, key=lambda x: x["test_accuracy"], reverse=True)
    top_20_results = sorted_results[:20]

    print(f"\n" + "=" * 80)
    print("TOP 20 CONFIGURATIONS BY TEST ACCURACY")
    print("=" * 80)

    for i, result in enumerate(top_20_results, 1):
        print(
            f"Rank {i:>2}: Solver: {result['solver']:>6}, "
            f"Hidden: {str(result['hidden_layers']):>15}, "
            f"Alpha: {result['alpha']:>8.4f}, "
            f"Test split: {result['test_split']:.1f}, "
            f"Train acc: {result['train_accuracy']:.3f}, "
            f"Test acc: {result['test_accuracy']:.3f}, "
            f"Iterations: {result['iterations']}"
        )
