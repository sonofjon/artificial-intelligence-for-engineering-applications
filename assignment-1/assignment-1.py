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


# =============================================================================
# Hyperparameter optimization using GridSearchCV
#
# Systematically tests different solver, architecture, and regularization
# combinations to find the optimal neural network configuration.  Modify
# these parameters to customize your search space.
# =============================================================================

# Enable/disable optimization
run_optimization = False

# Solvers to test
solvers = ["adam", "lbfgs", "sgd"]
# solvers = ["adam", "lbfgs"]
# solvers = ["adam"]
# solvers = ["lbfgs"]

# Network architectures to test
hidden_layer_sizes = [
    # Single layer networks
    (5,),
    (7,),
    (10,),
    (15,),
    (20,),
    (30,),
    # Two layer networks
    # (7, 5), (15, 10), (30, 20),
    (7, 5),
    (10, 7),
    (15, 10),
    (20, 15),
    (30, 20),
    # Three layer networks
    (7, 10, 5),
    (10, 15, 7),
    (15, 20, 10),
    (20, 30, 15),
    # Four layer networks
    (7, 15, 10, 5),
    (10, 20, 15, 7),
    (15, 30, 20, 10),
]

# L2 regularization strength values to test
alpha_values = [0.0001, 0.001, 0.01, 0.1]  # default is 0.0001
# alpha_values = [0.0001]

# Cross-validation settings
cv_folds = 5    # Number of cross-validation folds (default is 5)
# cv_scoring = "accuracy"     # Scoring metric (default is None, 'accuracy')
cv_scoring = "f1_weighted"  # Balanced performance across all classes
cv_n_jobs = -1  # Number of CPU cores (-1 = all cores, 1 = single core)
cv_verbose = 2  # Verbosity level (0 = silent, 1 = progress, 2 = detailed)

# =============================================================================

# Execute optimization if enabled
if not run_optimization:
    exit()

print("\n" + "=" * 60)
print("Execute hyperparameter optimization (GridSearchCV)")
print("=" * 60)

# Build parameter grid from variables
param_grid = {
    "solver": solvers,
    "hidden_layer_sizes": hidden_layer_sizes,
    "alpha": alpha_values,
}

# Create GridSearchCV using the parameter variables
grid_search = GridSearchCV(
    MLPClassifier(max_iter=5000, random_state=42),
    param_grid,
    cv=cv_folds,
    scoring=cv_scoring,
    n_jobs=cv_n_jobs,
    verbose=cv_verbose,
    return_train_score=True,  # To analyze overfitting
)

# Note: GridSearchCV uses cross-validation instead of single train/test
# splits.  This is more robust than our previous approach with different
# test_splits

print("Starting grid search...")
print(
    f"Total combinations to test: {len(param_grid['solver']) * len(param_grid['hidden_layer_sizes']) * len(param_grid['alpha'])}"
)

# Fit the grid search
grid_search.fit(x, t)

print("Grid search completed!")

# Extract results
results = []
for i in range(len(grid_search.cv_results_["params"])):
    results.append(
        {
            "solver": grid_search.cv_results_["params"][i]["solver"],
            "hidden_layers": grid_search.cv_results_["params"][i][
                "hidden_layer_sizes"
            ],
            "alpha": grid_search.cv_results_["params"][i]["alpha"],
            "mean_test_score": grid_search.cv_results_["mean_test_score"][i],
            "mean_train_score": grid_search.cv_results_["mean_train_score"][i],
            "std_test_score": grid_search.cv_results_["std_test_score"][i],
        }
    )

# Display best configuration
print("\n" + "=" * 60)
print("Best configuration found (GridSearchCV):")
print("=" * 60)
print(f"Solver: {grid_search.best_params_['solver']}")
print(f"Hidden layers: {grid_search.best_params_['hidden_layer_sizes']}")
print(f"Alpha (L2 regularization): {grid_search.best_params_['alpha']}")
print(f"Best cross-validation score: {grid_search.best_score_:.4f}")

# Sort all results by test score and get top 20
sorted_results = sorted(
    results, key=lambda x: x["mean_test_score"], reverse=True,
)
top_20_results = sorted_results[:20]

print("\n" + "=" * 60)
print("Top 20 configurations by cross-validation accuracy")
print("=" * 60)

for i, result in enumerate(top_20_results, 1):
    overfitting_gap = result["mean_train_score"] - result["mean_test_score"]
    print(
        f"Rank {i:>2}: Solver: {result['solver']:>6}, "
        f"Hidden: {str(result['hidden_layers']):>15}, "
        f"Alpha: {result['alpha']:>8.4f}, "
        f"CV Score: {result['mean_test_score']:.3f} ± {result['std_test_score']:.3f}, "
        f"Train Score: {result['mean_train_score']:.3f}, "
        f"Gap: {overfitting_gap:>5.3f}"
    )
