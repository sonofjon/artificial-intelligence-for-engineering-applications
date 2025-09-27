"""MATLAB-style Confusion Matrix Visualization Module.

This module provides functions to create confusion matrices that match
MATLAB's appearance and functionality, including precision/recall summaries
and dual-color percentage displays.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix


def plot_matlab_style_confusion_matrix(
    y_true,
    y_pred,
    ax,
    title="Confusion Matrix",
    class_labels=None,
    colors=None,
    font_sizes=None,
    show_percentages=True,
    show_counts=True,
):
    """Create a MATLAB-style confusion matrix with precision/recall summaries.

    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_pred : array-like
        Predicted class labels
    ax : matplotlib.axes.Axes
        Matplotlib axes object to plot on
    title : str, optional
        Title for the confusion matrix (default: "Confusion Matrix")
    class_labels : list or None, optional
        Labels for classes. If None, uses ['1', '2'] for binary classification
    colors : dict or None, optional
        Color scheme dictionary with keys: 'correct', 'incorrect', 'summary'
        If None, uses MATLAB-style colors
    font_sizes : dict or None, optional
        Font sizes dictionary with keys: 'text', 'title', 'axis_labels',
        'tick_labels'.  If None, uses default sizes
    show_percentages : bool, optional
        Whether to show percentages in confusion matrix cells (default: True)
    show_counts : bool, optional
        Whether to show raw counts in confusion matrix cells (default: True)

    Returns:
    --------
    matplotlib.axes.Axes
        The modified axes object

    Raises:
    -------
    ValueError
        If y_true and y_pred have different lengths or if not binary
        classification
    """
    # Validate inputs
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length"
        raise ValueError(msg)

    # Get raw confusion matrix
    cm_raw = confusion_matrix(y_true, y_pred)

    # Check if binary classification
    if cm_raw.shape != (2, 2):
        msg = "Currently only supports binary classification (2x2 confusion matrix)"
        raise ValueError(msg)

    # Set default parameters
    if class_labels is None:
        class_labels = ["1", "2"]

    if colors is None:
        colors = {
            "correct": "#90EE90",  # Light green for correct predictions
            "incorrect": "#FFB6C1",  # Light pink for incorrect predictions
            "summary": "#E6E6FA",  # Light lavender for precision/recall cells
        }

    if font_sizes is None:
        font_sizes = {
            "text": 8,
            "title": 10,
            "axis_labels": 10,
            "tick_labels": 9,
        }

    # Calculate metrics
    tn, fp, fn, tp = cm_raw.ravel()

    # Calculate precision, recall, and accuracy for each class
    # For binary classification with classes 0 and 1:
    recall_class0 = tn / (tn + fn) if (tn + fn) > 0 else 0  # Class 0 recall
    recall_class1 = tp / (tp + fn) if (tp + fn) > 0 else 0  # Class 1 recall

    precision_class0 = (
        tn / (tn + fp) if (tn + fp) > 0 else 0
    )  # Class 0 precision
    precision_class1 = (
        tp / (tp + fp) if (tp + fp) > 0 else 0
    )  # Class 1 precision

    overall_accuracy = (tp + tn) / (tp + tn + fp + fn)

    # Set up the plot area for 3x3 grid
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.invert_yaxis()

    # Draw colored rectangles for the 3x3 grid
    # Main confusion matrix cells (2x2)
    ax.add_patch(
        Rectangle(
            (-0.5, -0.5),
            1,
            1,
            facecolor=colors["correct"],
            edgecolor="black",
            linewidth=1,
        )
    )  # tn
    ax.add_patch(
        Rectangle(
            (0.5, -0.5),
            1,
            1,
            facecolor=colors["incorrect"],
            edgecolor="black",
            linewidth=1,
        )
    )  # fp
    ax.add_patch(
        Rectangle(
            (-0.5, 0.5),
            1,
            1,
            facecolor=colors["incorrect"],
            edgecolor="black",
            linewidth=1,
        )
    )  # fn
    ax.add_patch(
        Rectangle(
            (0.5, 0.5),
            1,
            1,
            facecolor=colors["correct"],
            edgecolor="black",
            linewidth=1,
        )
    )  # tp

    # Summary cells (precision/recall/accuracy)
    ax.add_patch(
        Rectangle(
            (1.5, -0.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )  # recall class 0
    ax.add_patch(
        Rectangle(
            (1.5, 0.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )  # recall class 1
    ax.add_patch(
        Rectangle(
            (-0.5, 1.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )  # precision class 0
    ax.add_patch(
        Rectangle(
            (0.5, 1.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )  # precision class 1
    ax.add_patch(
        Rectangle(
            (1.5, 1.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )  # overall accuracy

    # Create text content based on options
    def format_cell_text(count, total):
        """Format text for confusion matrix cells based on display options."""
        if show_counts and show_percentages:
            return f"{count}\n{count / total:.1%}"
        if show_counts:
            return str(count)
        if show_percentages:
            return f"{count / total:.1%}"
        return str(count)  # Default to counts if both are False

    # Create all text objects first (minimal parameters)
    text_objects = []

    # Main confusion matrix cell values
    text_objects.append(
        ax.text(
            0,
            0,
            format_cell_text(tn, tn + fp),
            va="center",
            color="black",
        )
    )
    text_objects.append(
        ax.text(
            1,
            0,
            format_cell_text(fp, tn + fp),
            va="center",
            color="black",
        )
    )
    text_objects.append(
        ax.text(
            0,
            1,
            format_cell_text(fn, fn + tp),
            va="center",
            color="black",
        )
    )
    text_objects.append(
        ax.text(
            1,
            1,
            format_cell_text(tp, fn + tp),
            va="center",
            color="black",
        )
    )

    # Precision/Recall with separate colors for success/error rates
    # Recall for class 0
    #   (stacked green success rate on top, red error rate on bottom)
    text_objects.append(
        ax.text(2, 0, f"{recall_class0:.1%}", va="bottom", color="green"),
    )
    text_objects.append(
        ax.text(2, 0, f"{(1 - recall_class0):.1%}", va="top", color="red"),
    )

    # Recall for class 1
    text_objects.append(
        ax.text(2, 1, f"{recall_class1:.1%}", va="bottom", color="green"),
    )
    text_objects.append(
        ax.text(2, 1, f"{(1 - recall_class1):.1%}", va="top", color="red"),
    )

    # Precision for class 0
    text_objects.append(
        ax.text(0, 2, f"{precision_class0:.1%}", va="bottom", color="green"),
    )
    text_objects.append(
        ax.text(0, 2, f"{(1 - precision_class0):.1%}", va="top", color="red"),
    )

    # Precision for class 1
    text_objects.append(
        ax.text(1, 2, f"{precision_class1:.1%}", va="bottom", color="green"),
    )
    text_objects.append(
        ax.text(1, 2, f"{(1 - precision_class1):.1%}", va="top", color="red"),
    )

    # Overall accuracy (stacked success/error rates)
    text_objects.append(
        ax.text(2, 2, f"{overall_accuracy:.1%}", va="bottom", color="green"),
    )
    text_objects.append(
        ax.text(2, 2, f"{(1 - overall_accuracy):.1%}", va="top", color="red"),
    )

    # Set common text formatting for all text objects
    for text_obj in text_objects:
        text_obj.set_ha("center")
        text_obj.set_fontsize(font_sizes["text"])
        text_obj.set_fontweight("bold")

    # Set up title, axis labels and ticks
    ax.set_title(title)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2])
    ax.set_xticklabels([class_labels[0], class_labels[1], "Precision"])
    ax.set_yticklabels(
        [class_labels[0], class_labels[1], "Recall"],
        rotation=90,
        va="center",
    )
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Output Class")

    # Adjust axis label positions to center on the 2x2 matrix.
    # Default xlabel is typically at y=-0.1 to -0.15, ylabel at x=-0.1 to -0.15.
    # X: Center of 2x2 matrix is at 0.5.
    #    Normalized: (0.5-(-0.5))/3.0 = 1/3 ≈ 0.333
    # Y: Center of 2x2 matrix is at 0.5.
    #    Normalized: (2.5-0.5)/3.0 = 2/3 ≈ 0.667 (with inverted axis)
    # Keep default Y spacing, adjust X centering
    ax.xaxis.set_label_coords(0.333, -0.12)
    # Keep default X spacing, adjust Y centering
    ax.yaxis.set_label_coords(-0.12, 0.667)

    # Set title font size separately
    ax.title.set_fontsize(font_sizes["title"])

    # Set tick label font sizes separately
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=font_sizes["tick_labels"],
    )

    # Set axis label font sizes separately
    ax.xaxis.label.set_fontsize(font_sizes["axis_labels"])
    ax.yaxis.label.set_fontsize(font_sizes["axis_labels"])

    return ax


def plot_ml_results_confusion_matrices(
    y_true_train,
    y_pred_train,
    y_true_val,
    y_pred_val,
    y_true_test,
    y_pred_test,
    figsize=(6, 6),
    save_path=None,
    class_labels=None,
):
    """Plot confusion matrices for machine learning results.

    Takes individual train/validation/test results and automatically creates
    the standard 2x2 layout with Training/Validation/Test/All matrices.

    Parameters:
    -----------
    y_true_train : array-like
        True labels for training set
    y_pred_train : array-like
        Predicted labels for training set
    y_true_val : array-like
        True labels for validation set
    y_pred_val : array-like
        Predicted labels for validation set
    y_true_test : array-like
        True labels for test set
    y_pred_test : array-like
        Predicted labels for test set
    figsize : tuple, optional
        Figure size (width, height) in inches (default: (6, 6))
    save_path : str or None, optional
        If provided, saves the figure to this path
    class_labels : list or None, optional
        Labels for classes (e.g., ['Benign', 'Malignant'])

    Returns:
    --------
    tuple
        (fig, axes) - matplotlib figure and axes objects

    Example:
    --------
    # After training your model:
    fig, axes = plot_ml_results_confusion_matrices(
        t_train, model.predict(x_train),    # Training results
        t_val, model.predict(x_val),        # Validation results
        t_test, model.predict(x_test),      # Test results
        save_path='results.pdf'
    )

    """
    # Create combined "All" dataset
    y_true_all = np.hstack([y_true_train, y_true_val, y_true_test])
    y_pred_all = np.hstack([y_pred_train, y_pred_val, y_pred_test])

    # Prepare datasets and titles
    datasets = [
        (y_true_train, y_pred_train),
        (y_true_val, y_pred_val),
        (y_true_test, y_pred_test),
        (y_true_all, y_pred_all),
    ]

    titles = [
        "Training Confusion Matrix",
        "Validation Confusion Matrix",
        "Test Confusion Matrix",
        "All Confusion Matrix",
    ]

    # Create 2x2 subplot layout
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    axes = axes.flatten()

    # Create each confusion matrix
    for i, ((y_true, y_pred), title) in enumerate(zip(datasets, titles)):
        plot_matlab_style_confusion_matrix(
            y_true,
            y_pred,
            axes[i],
            title,
            class_labels=class_labels,
        )

    plt.tight_layout()

    # Save if path provided
    if save_path:
        plt.savefig(save_path, format="pdf", bbox_inches="tight")
        print(f"Confusion matrices saved as '{save_path}'")

    return fig, axes
