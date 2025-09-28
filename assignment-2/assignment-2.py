"""Assignment 2.

ANN example for regression of Auto MPG dataset.
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    ShuffleSplit,
    train_test_split,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler

# Configure matplotlib to keep plot windows open
plt.ion()


def load_auto_mpg_data(use_onehot_origin=False):
    """Load and preprocess the auto MPG dataset for MPG regression.

    Predicts Miles Per Gallon (MPG) based on car technical characteristics:
    cylinders, displacement, horsepower, weight, acceleration, model year,
    and origin.

    Parameters
    ----------
    use_onehot_origin : bool
        If True, one-hot encode origin (American, European, Japanese).
        If False, use origin as continuous variable (1, 2, 3).

    Returns
    -------
    features : np.ndarray
        Preprocessed feature matrix
    mpg_targets : np.ndarray
        MPG target values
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

    # Separate features and target - predict MPG
    # Features: cylinders, displacement, horsepower, weight,
    #           acceleration, model_year, origin
    # Target: mpg (Miles Per Gallon)
    #         mpg is the 1st column (index 0)
    mpg_targets = data[:, 0]
    features = data[:, 1:8]

    # Handle missing horsepower values by using median imputation
    #   horsepower is now the 3rd feature (index 2) in the feature array
    horsepower_col = features[:, 2]
    median_horsepower = np.nanmedian(horsepower_col)
    horsepower_col[np.isnan(horsepower_col)] = median_horsepower
    features[:, 2] = horsepower_col

    # Handle origin encoding
    if use_onehot_origin:
        # Separate origin from other features
        origin_col = features[:, 6]  # Origin is last column (index 6)
        other_features = features[:, :6]  # All features except origin

        # Create one-hot encoding for origin
        # Origin values: 1=American, 2=European, 3=Japanese
        american = (origin_col == 1).astype(float)
        european = (origin_col == 2).astype(float)
        japanese = (origin_col == 3).astype(float)

        # Combine: [cylinders, displacement, horsepower, weight,
        # acceleration, model_year, american, european, japanese]
        features = np.column_stack(
            [other_features, american, european, japanese]
        )

        print(
            "Origin one-hot encoded: [American, European, Japanese] as separate binary features"
        )
    else:
        print(
            "Origin used as continuous variable: 1=American, 2=European, 3=Japanese"
        )

    # Return features and MPG target values
    return features, mpg_targets


# =============================================================================
# Feature Encoding Configuration
# Choose whether to one-hot encode origin or use it as continuous variable
# =============================================================================

use_onehot_origin = True  # Set to True to one-hot encode origin

# Load the auto MPG dataset
x, t = load_auto_mpg_data(use_onehot_origin=use_onehot_origin)

print(f"Dataset loaded: {len(x)} samples with {x.shape[1]} features")

if use_onehot_origin:
    print(
        "Features: Cylinders, Displacement, Horsepower, Weight, Acceleration, Model Year, American, European, Japanese"
    )
else:
    print(
        "Features: Cylinders, Displacement, Horsepower, Weight, Acceleration, Model Year, Origin"
    )

print("Target: MPG (Miles Per Gallon)")
print(f"MPG range: {np.min(t):.1f} - {np.max(t):.1f}, Mean: {np.mean(t):.1f}")

# Normalize the input
#   MinMaxScaler - scales and shifts the values in the input data x to be
#   within the range [0, 1]: x_scaled = (x - min(x)) / (max(x) - min(x))
scaler = MinMaxScaler()
x = scaler.fit_transform(x)

# =============================================================================
# Shared Model Configuration
# These parameters are reused across main training, uncertainty analysis,
# and hyperparameter optimization to ensure consistency.
#
# Choose a Training Function
#   For MLPRegressor solver options, see scikit-learn documentation
#   - 'adam' - Adam optimizer (popular default choice, works well in most cases)
#   - 'lbfgs' - Limited-memory BFGS (common for smaller datasets, < 1000 samples)
#   - 'sgd' - Stochastic gradient descent (used for larger datasets or when
#             memory is constrained
# =============================================================================

# Single hidden layer NN
model_hidden_layers = (15,)  # One layer
model_solver = "sgd"
model_max_iter = 5000
model_random_state = 42

# Two hidden layer NN
# model_hidden_layers = (7, 5)  # Two layers
# model_solver = "sgd"
# model_max_iter = 5000
# model_random_state = 42

# Three hidden layer NN
# model_hidden_layers = (20, 30, 15)  # Three layers
# model_solver = "adam"
# model_max_iter = 5000
# model_random_state = 42

# Three hidden layer NN
# model_hidden_layers = (15, 30, 20, 10)  # Four layers
# model_solver = "adam"
# model_max_iter = 5000
# model_random_state = 42

# =============================================================================

# Create a Regression Network
net = MLPRegressor(
    hidden_layer_sizes=model_hidden_layers,
    solver=model_solver,
    max_iter=model_max_iter,
    random_state=model_random_state,
)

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
print("\nNetwork Architecture:")
print(f"Hidden layers: {net.hidden_layer_sizes}")
print(f"Solver: {net.solver}")
print(f"Number of iterations: {net.n_iter_}")
print(f"Training R² score: {net.score(x_train, t_train):.4f}")
print(f"Validation R² score: {net.score(x_val, t_val):.4f}")
print(f"Test R² score: {net.score(x_test, t_test):.4f}")

# Generate predictions for all datasets
y_train_pred = net.predict(x_train)
y_val_pred = net.predict(x_val)
y_test_pred = net.predict(x_test)

# Calculate detailed regression metrics
train_mse = mean_squared_error(t_train, y_train_pred)
val_mse = mean_squared_error(t_val, y_val_pred)
test_mse = mean_squared_error(t_test, y_test_pred)

train_mae = mean_absolute_error(t_train, y_train_pred)
val_mae = mean_absolute_error(t_val, y_val_pred)
test_mae = mean_absolute_error(t_test, y_test_pred)

train_r2 = r2_score(t_train, y_train_pred)
val_r2 = r2_score(t_val, y_val_pred)
test_r2 = r2_score(t_test, y_test_pred)

print("\nDetailed regression performance:")
print(
    f"Training    MSE: {train_mse:.4f}, MAE: {train_mae:.4f}, R²: {train_r2:.4f}"
)
print(f"Validation  MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")
print(
    f"Test        MSE: {test_mse:.4f}, MAE: {test_mae:.4f}, R²: {test_r2:.4f}"
)

# Plot regression results
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Training predictions vs actual
axes[0, 0].scatter(t_train, y_train_pred, alpha=0.6)
axes[0, 0].plot(
    [t_train.min(), t_train.max()], [t_train.min(), t_train.max()], "r--", lw=2,
)
axes[0, 0].set_xlabel("Actual MPG")
axes[0, 0].set_ylabel("Predicted MPG")
axes[0, 0].set_title(f"Training Set (R² = {train_r2:.3f})")
axes[0, 0].grid(True, alpha=0.3)

# Validation predictions vs actual
axes[0, 1].scatter(t_val, y_val_pred, alpha=0.6, color="orange")
axes[0, 1].plot(
    [t_val.min(), t_val.max()], [t_val.min(), t_val.max()], "r--", lw=2
)
axes[0, 1].set_xlabel("Actual MPG")
axes[0, 1].set_ylabel("Predicted MPG")
axes[0, 1].set_title(f"Validation Set (R² = {val_r2:.3f})")
axes[0, 1].grid(True, alpha=0.3)

# Test predictions vs actual
axes[1, 0].scatter(t_test, y_test_pred, alpha=0.6, color="green")
axes[1, 0].plot(
    [t_test.min(), t_test.max()], [t_test.min(), t_test.max()], "r--", lw=2
)
axes[1, 0].set_xlabel("Actual MPG")
axes[1, 0].set_ylabel("Predicted MPG")
axes[1, 0].set_title(f"Test Set (R² = {test_r2:.3f})")
axes[1, 0].grid(True, alpha=0.3)

# Residuals plot for test set
residuals = t_test - y_test_pred
axes[1, 1].scatter(y_test_pred, residuals, alpha=0.6, color="red")
axes[1, 1].axhline(y=0, color="black", linestyle="--")
axes[1, 1].set_xlabel("Predicted MPG")
axes[1, 1].set_ylabel("Residuals (Actual - Predicted)")
axes[1, 1].set_title("Test Set Residuals")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(
    "assignment-2-regression-results.pdf",
    format="pdf",
    bbox_inches="tight",
)
print("Regression results saved as 'assignment-2-regression-results.pdf'")

plt.show()
plt.pause(0.1)  # Hack to force matplotlib to display the window


# =============================================================================
# Uncertainty Analysis using Multiple Random Splits
#
# Trains and evaluates the same model architecture 20 times, each time with
# a different random selection of which cars go into train/validation/test
# sets.  Uses different random_state values (0, 1, 2, ..., 19) to create
# different random subsets from the same 398 total cars. This quantifies how
# much performance varies just due to which specific cars happen to be
# selected for testing, helping identify whether performance differences are
# real improvements or just statistical luck.
# =============================================================================

# Configuration for uncertainty analysis
run_uncertainty_analysis = True  # Set to True to enable uncertainty analysis
n_splits = 20  # Number of different train/test splits to try
# Uses same 3-way split: 70% train, 15% val, 15% test

# Execute uncertainty analysis if enabled
if not run_uncertainty_analysis:
    exit()

print("\n" + "=" * 60)
print("Uncertainty Analysis (Multiple Random Splits)")
print("=" * 60)

# Create model using the same configuration as main training
uncertainty_model = MLPRegressor(
    hidden_layer_sizes=model_hidden_layers,
    solver=model_solver,
    max_iter=model_max_iter,
    random_state=model_random_state,
)

# Store results from multiple splits
r2_scores = []
mse_scores = []
mae_scores = []

for split_num in range(n_splits):
    # Different 3-way split each iteration (matches main training procedure)
    # Step 1: 70% train, 30% temp
    x_split_train, x_split_temp, t_split_train, t_split_temp = (
        train_test_split(
            x,
            t,
            test_size=0.30,
            random_state=split_num,
        )
    )
    # Step 2: Split the 30% into 15% validation + 15% test
    x_split_val, x_split_test, t_split_val, t_split_test = train_test_split(
        x_split_temp,
        t_split_temp,
        test_size=0.50,
        random_state=split_num,
    )

    # Train and evaluate (same as main training: fit on train, evaluate on test)
    uncertainty_model.fit(x_split_train, t_split_train)

    # Calculate regression metrics
    y_split_pred = uncertainty_model.predict(x_split_test)

    r2 = r2_score(t_split_test, y_split_pred)
    mse = mean_squared_error(t_split_test, y_split_pred)
    mae = mean_absolute_error(t_split_test, y_split_pred)

    r2_scores.append(r2)
    mse_scores.append(mse)
    mae_scores.append(mae)


def print_stats(name, values, as_percentage=True):
    """Print comprehensive statistical summary for uncertainty analysis.

    Displays mean ± standard deviation, range (min-max), and 95% confidence
    interval for a collection of metric values across multiple random
    splits.

    Parameters
    ----------
    name : str
        Descriptive name for the metric being analyzed
    values : array-like
        Collection of metric values from multiple train/test splits
    as_percentage : bool
        Whether to format values as percentages (True) or regular numbers
        (False)

    """
    values = np.array(values)
    print(f"{name}:")

    if as_percentage:
        print(
            f"  Mean ± Standard Deviation: {values.mean():.1%} ± {values.std():.1%}"
        )
        print(f"  Range (Min - Max): {values.min():.1%} - {values.max():.1%}")
        print(
            f"  95% Confidence Interval: {np.percentile(values, 2.5):.1%} - {np.percentile(values, 97.5):.1%}"
        )
    else:
        print(
            f"  Mean ± Standard Deviation: {values.mean():.4f} ± {values.std():.4f}"
        )
        print(f"  Range (Min - Max): {values.min():.4f} - {values.max():.4f}")
        print(
            f"  95% Confidence Interval: {np.percentile(values, 2.5):.4f} - {np.percentile(values, 97.5):.4f}"
        )
    print()


print(f"\nResults across {n_splits} different train/test splits:")
print_stats(
    "R² Score (Coefficient of Determination)", r2_scores, as_percentage=True
)
print_stats("Mean Squared Error (MSE)", mse_scores, as_percentage=False)
print_stats("Mean Absolute Error (MAE)", mae_scores, as_percentage=False)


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
cv_folds = 5  # Number of cross-validation folds (default is 5)
cv_scoring = "r2"  # R² score for regression (default is None)
# cv_scoring = "neg_mean_squared_error"  # Alternative: negative MSE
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

# Use shuffled folds (instead of sequential) and match uncertainty analysis:
# 85% train, 15% test
cv_splitter = ShuffleSplit(n_splits=20, test_size=0.15, random_state=42)

# Create GridSearchCV using the parameter variables
#   Use higher max_iter since some combinations need more iterations
grid_search = GridSearchCV(
    MLPRegressor(max_iter=5*model_max_iter, random_state=model_random_state),
    param_grid,
    cv=cv_splitter,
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
    results,
    key=lambda x: x["mean_test_score"],
    reverse=True,
)
top_20_results = sorted_results[:20]

print("\n" + "=" * 60)
print("Top 20 configurations by cross-validation R² score")
print("=" * 60)

for i, result in enumerate(top_20_results, 1):
    overfitting_gap = result["mean_train_score"] - result["mean_test_score"]
    print(
        f"Rank {i:>2}: Solver: {result['solver']:>6}, "
        f"Hidden: {str(result['hidden_layers']):>15}, "
        f"Alpha: {result['alpha']:>8.4f}, "
        f"CV R² Score: {result['mean_test_score']:.3f} ± {result['std_test_score']:.3f}, "
        f"Train R² Score: {result['mean_train_score']:.3f}, "
        f"Gap: {overfitting_gap:>5.3f}"
    )
