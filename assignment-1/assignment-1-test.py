# Engineers 4.0
#
# ANN example for classification in Python
#
# Breast cancer dataset

from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix
from matplotlib.patches import Rectangle
import numpy as np
from scipy.io import loadmat
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")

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
#     hidden_layer_sizes=(hidden_layer_size1, hidden_layer_size2, hidden_layer_size3),
#     solver=solver,
#     max_iter=1000,
#     random_state=42,
# )

# Division of Data for Training, Validation, Testing
# Training set: 70%, Validation+Test set: 30%
# Then split the 30% into Validation: 15% and Test: 15%
x_train, x_temp, t_train, t_temp = train_test_split(
    x, t, test_size=0.30, random_state=42
)
x_val, x_test, t_val, t_test = train_test_split(
    x_temp, t_temp, test_size=0.50, random_state=42
)

# Train the Network
net.fit(x_train, t_train)

# Test the Network with a new dataset (we do not have new testset in this example)
# y = net.predict(x)
# performance = net.score(x, t)
# print(f"Performance: {performance}")

# View the Network (Python equivalent - print network parameters)
print("Network Architecture:")
print(f"Hidden layers: {net.hidden_layer_sizes}")
print(f"Solver: {net.solver}")
print(f"Number of iterations: {net.n_iter_}")
print(f"Training accuracy: {net.score(x_train, t_train):.4f}")
print(f"Validation accuracy: {net.score(x_val, t_val):.4f}")
print(f"Test accuracy: {net.score(x_test, t_test):.4f}")

# Plot confusion matrices for training, validation, and test sets
def plot_matlab_style_confusion_matrix(y_true, y_pred, ax, title):
    # Get raw confusion matrix
    cm_raw = confusion_matrix(y_true, y_pred)

    # Calculate metrics
    tn, fp, fn, tp = cm_raw.ravel()

    # Calculate precision, recall, and accuracy
    # For binary classification with classes 0=Benign, 1=Malignant:
    # Recall = TP / (TP + FN) for each class
    recall_benign = tn / (tn + fn) if (tn + fn) > 0 else 0      # Benign recall
    recall_malignant = tp / (tp + fn) if (tp + fn) > 0 else 0   # Malignant recall

    # Precision = TP / (TP + FP) for each class
    precision_benign = tn / (tn + fp) if (tn + fp) > 0 else 0      # Benign precision
    precision_malignant = tp / (tp + fp) if (tp + fp) > 0 else 0   # Malignant precision

    overall_accuracy = (tp + tn) / (tp + tn + fp + fn)

    # Turn off the axis image display and set up grid
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.invert_yaxis()

    # Define colors like MATLAB
    correct_color = '#90EE90'  # Light green for correct predictions
    incorrect_color = '#FFB6C1'  # Light pink for incorrect predictions
    summary_color = '#E6E6FA'  # Light gray for precision/recall cells

    # Draw colored rectangles
    # Confusion matrix cells
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, facecolor=correct_color, edgecolor='black', linewidth=1))  # tn
    ax.add_patch(Rectangle((0.5, -0.5), 1, 1, facecolor=incorrect_color, edgecolor='black', linewidth=1))  # fp
    ax.add_patch(Rectangle((-0.5, 0.5), 1, 1, facecolor=incorrect_color, edgecolor='black', linewidth=1))  # fn
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, facecolor=correct_color, edgecolor='black', linewidth=1))   # tp

    # Summary cells (precision/recall)
    ax.add_patch(Rectangle((1.5, -0.5), 1, 1, facecolor=summary_color, edgecolor='black', linewidth=1))  # recall benign
    ax.add_patch(Rectangle((1.5, 0.5), 1, 1, facecolor=summary_color, edgecolor='black', linewidth=1))   # recall malignant
    ax.add_patch(Rectangle((-0.5, 1.5), 1, 1, facecolor=summary_color, edgecolor='black', linewidth=1))  # precision benign
    ax.add_patch(Rectangle((0.5, 1.5), 1, 1, facecolor=summary_color, edgecolor='black', linewidth=1))   # precision malignant
    ax.add_patch(Rectangle((1.5, 1.5), 1, 1, facecolor=summary_color, edgecolor='black', linewidth=1))   # overall accuracy

    # Create all text objects first (minimal parameters)
    text_objects = []

    # Raw counts (black) and percentages
    text_objects.append(ax.text(0, 0, f'{tn}\n{tn/(tn+fp):.1%}', va="center", color='black'))
    text_objects.append(ax.text(1, 0, f'{fp}\n{fp/(tn+fp):.1%}', va="center", color='black'))
    text_objects.append(ax.text(0, 1, f'{fn}\n{fn/(fn+tp):.1%}', va="center", color='black'))
    text_objects.append(ax.text(1, 1, f'{tp}\n{tp/(fn+tp):.1%}', va="center", color='black'))

    # Precision/Recall with separate colors for good/bad percentages
    # Recall benign (top line green, bottom line red)
    text_objects.append(ax.text(2, 0, f'{recall_benign:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 0, f'{(1-recall_benign):.1%}', va="top", color='red'))

    # Recall malignant
    text_objects.append(ax.text(2, 1, f'{recall_malignant:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 1, f'{(1-recall_malignant):.1%}', va="top", color='red'))

    # Precision benign
    text_objects.append(ax.text(0, 2, f'{precision_benign:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(0, 2, f'{(1-precision_benign):.1%}', va="top", color='red'))

    # Precision malignant
    text_objects.append(ax.text(1, 2, f'{precision_malignant:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(1, 2, f'{(1-precision_malignant):.1%}', va="top", color='red'))

    # Overall accuracy
    text_objects.append(ax.text(2, 2, f'{overall_accuracy:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 2, f'{(1-overall_accuracy):.1%}', va="top", color='red'))

    # Set common text formatting for all text objects
    for text_obj in text_objects:
        text_obj.set_ha("center")
        text_obj.set_fontsize(8)
        text_obj.set_fontweight('bold')

    # Set labels
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels(['1', '2', ''])
    ax.set_yticklabels(['1', '2', ''])
    ax.set_xlabel('Target Class')
    ax.set_ylabel('Output Class')
    ax.set_title(title)

    # Set title font size separately
    ax.title.set_fontsize(10)

    # Set all other axis font sizes in one place
    ax.tick_params(axis='both', which='major', labelsize=8)
    for item in ([ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontsize(8)
    return ax

fig, axes = plt.subplots(2, 2, figsize=(6, 6))
axes = axes.flatten()  # Make it easier to index

# Training confusion matrix
y_train_pred = net.predict(x_train)
plot_matlab_style_confusion_matrix(t_train, y_train_pred, axes[0], 'Training Confusion Matrix')

# Validation confusion matrix
y_val_pred = net.predict(x_val)
plot_matlab_style_confusion_matrix(t_val, y_val_pred, axes[1], 'Validation Confusion Matrix')

# Test confusion matrix
y_test_pred = net.predict(x_test)
plot_matlab_style_confusion_matrix(t_test, y_test_pred, axes[2], 'Test Confusion Matrix')

# All confusion matrix (combine all data)
x_all = np.vstack([x_train, x_val, x_test])
t_all = np.hstack([t_train, t_val, t_test])
y_all_pred = net.predict(x_all)
plot_matlab_style_confusion_matrix(t_all, y_all_pred, axes[3], 'All Confusion Matrix')

plt.tight_layout()

# Save as PDF
plt.savefig('assignment-1-test-confusion-matrix.pdf', format='pdf', dpi=300, bbox_inches='tight')
print("Confusion matrices saved as 'assignment-1-test-confusion-matrix.pdf'")

plt.show()
