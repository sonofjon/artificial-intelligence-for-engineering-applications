"""MATLAB-style Confusion Matrix Visualization Module.

This module provides functions to create confusion matrices that match
MATLAB's appearance and functionality, including precision/recall summaries
and dual-color percentage displays.
"""

import numpy as np
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix


def plot_confusion_matrix(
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

    Supports any number of classes with dynamic (N+1) x (N+1) layout where N
    is the number of classes. The extra row shows precision per class, the
    extra column shows recall per class, and the corner shows overall
    accuracy.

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
        Labels for classes. If None, uses ['1', '2', '3', ...] based on
        unique classes
    colors : dict or None, optional
        Color scheme dictionary with keys: 'correct', 'incorrect', 'summary'
        If None, uses MATLAB-style colors
    font_sizes : dict or None, optional
        Font sizes dictionary with keys: 'text', 'title', 'axis_labels',
        'tick_labels'. If None, uses default sizes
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
        If y_true and y_pred have different lengths
    """
    # Validate inputs
    if len(y_true) != len(y_pred):
        msg = "y_true and y_pred must have the same length"
        raise ValueError(msg)

    # Get raw confusion matrix
    cm_raw = confusion_matrix(y_true, y_pred)

    # Determine number of classes
    n_classes = cm_raw.shape[0]

    # Set default parameters
    if class_labels is None:
        class_labels = [str(i + 1) for i in range(n_classes)]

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

    # Calculate per-class metrics
    precision = np.zeros(n_classes)
    recall = np.zeros(n_classes)

    for i in range(n_classes):
        # Precision: TP / (TP + FP) = diagonal / column sum
        col_sum = cm_raw[:, i].sum()
        precision[i] = cm_raw[i, i] / col_sum if col_sum > 0 else 0

        # Recall: TP / (TP + FN) = diagonal / row sum
        row_sum = cm_raw[i, :].sum()
        recall[i] = cm_raw[i, i] / row_sum if row_sum > 0 else 0

    # Overall accuracy
    overall_accuracy = np.trace(cm_raw) / cm_raw.sum()

    # Set up the plot area for (N+1) x (N+1) grid
    ax.set_xlim(-0.5, n_classes + 0.5)
    ax.set_ylim(-0.5, n_classes + 0.5)
    ax.invert_yaxis()

    # Draw colored rectangles for main confusion matrix (N x N)
    for i in range(n_classes):
        for j in range(n_classes):
            # Choose color: diagonal (correct) vs off-diagonal (incorrect)
            color = colors["correct"] if i == j else colors["incorrect"]
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="black",
                    linewidth=1,
                )
            )

    # Draw summary rectangles for precision (bottom row)
    for j in range(n_classes):
        ax.add_patch(
            Rectangle(
                (j - 0.5, n_classes - 0.5),
                1,
                1,
                facecolor=colors["summary"],
                edgecolor="black",
                linewidth=1,
            )
        )

    # Draw summary rectangles for recall (right column)
    for i in range(n_classes):
        ax.add_patch(
            Rectangle(
                (n_classes - 0.5, i - 0.5),
                1,
                1,
                facecolor=colors["summary"],
                edgecolor="black",
                linewidth=1,
            )
        )

    # Draw overall accuracy rectangle (bottom-right corner)
    ax.add_patch(
        Rectangle(
            (n_classes - 0.5, n_classes - 0.5),
            1,
            1,
            facecolor=colors["summary"],
            edgecolor="black",
            linewidth=1,
        )
    )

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

    # Create all text objects
    text_objects = []

    # Main confusion matrix cell values (N x N)
    for i in range(n_classes):
        for j in range(n_classes):
            count = cm_raw[i, j]
            total = cm_raw[i, :].sum()  # Row total for percentage calculation
            text_objects.append(
                ax.text(
                    j,
                    i,
                    format_cell_text(count, total),
                    va="center",
                    color="black",
                )
            )

    # Precision values (bottom row)
    for j in range(n_classes):
        # Precision with success/error rate display
        text_objects.append(
            ax.text(
                j, n_classes, f"{precision[j]:.1%}", va="bottom", color="green"
            )
        )
        text_objects.append(
            ax.text(
                j,
                n_classes,
                f"{(1 - precision[j]):.1%}",
                va="top",
                color="red",
            )
        )

    # Recall values (right column)
    for i in range(n_classes):
        # Recall with success/error rate display
        text_objects.append(
            ax.text(
                n_classes, i, f"{recall[i]:.1%}", va="bottom", color="green"
            )
        )
        text_objects.append(
            ax.text(
                n_classes, i, f"{(1 - recall[i]):.1%}", va="top", color="red"
            )
        )

    # Overall accuracy (bottom-right corner)
    text_objects.append(
        ax.text(
            n_classes,
            n_classes,
            f"{overall_accuracy:.1%}",
            va="bottom",
            color="green",
        )
    )
    text_objects.append(
        ax.text(
            n_classes,
            n_classes,
            f"{(1 - overall_accuracy):.1%}",
            va="top",
            color="red",
        )
    )

    # Set common text formatting for all text objects
    for text_obj in text_objects:
        text_obj.set_ha("center")
        text_obj.set_fontsize(font_sizes["text"])
        text_obj.set_fontweight("bold")

    # Set up title and axis labels
    ax.set_title(title)
    ax.set_xlabel("Target Class")
    ax.set_ylabel("Output Class")

    # Create tick positions and labels
    tick_positions = [*list(range(n_classes)), n_classes]
    x_labels = [*class_labels, "Recall"]
    y_labels = [*class_labels, "Precision"]

    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(x_labels)
    ax.set_yticklabels(y_labels, rotation=90, va="center")

    # Adjust axis label positions to center on the N x N matrix
    # Coordinate system: X and Y both range from -0.5 to (n_classes + 0.5)
    # Center of N x N matrix is at (n_classes-1)/2
    # Normalize to [0,1]: (position - (-0.5)) / (total_range)
    center_pos = (n_classes - 1) / 2
    total_range = n_classes + 1  # From -0.5 to (n_classes + 0.5)

    x_normalized = (center_pos - (-0.5)) / total_range
    y_normalized = 1 - ((center_pos - (-0.5)) / total_range)  # Inverted axis

    ax.xaxis.set_label_coords(x_normalized, -0.12)
    ax.yaxis.set_label_coords(-0.12, y_normalized)

    # Set font sizes
    ax.title.set_fontsize(font_sizes["title"])
    ax.tick_params(
        axis="both", which="major", labelsize=font_sizes["tick_labels"],
    )
    ax.xaxis.label.set_fontsize(font_sizes["axis_labels"])
    ax.yaxis.label.set_fontsize(font_sizes["axis_labels"])

    return ax


def plot_ml_confusion_matrices(
    y_true_train,
    y_pred_train,
    y_true_val,
    y_pred_val,
    y_true_test,
    y_pred_test,
    axes,
    class_labels=None,
):
    """Plot confusion matrices for machine learning results to provided axes.

    Takes individual train/validation/test results and plots them to a 2x2
    subplot layout with Training/Validation/Test/All matrices. Each confusion
    matrix supports any number of classes (2x2, 3x3, 4x4, etc.).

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
    axes : array-like of matplotlib.axes.Axes
        2x2 array of axes objects to plot to (e.g., from plt.subplots(2, 2))
    class_labels : list or None, optional
        Labels for classes (e.g., ['Benign', 'Malignant'] for 2-class or
        ['A', 'B', 'C'] for 3-class problems). If None, uses ['1', '2', ...]

    Returns:
    --------
    array-like
        The axes objects that were plotted to

    Example:
    --------
    # Create figure and axes
    fig, axes = plt.subplots(2, 2, figsize=(8, 8))

    # Plot to the provided axes
    plot_ml_confusion_matrices(
        t_train, y_train_pred,    # Training results
        t_val, y_val_pred,        # Validation results
        t_test, y_test_pred,      # Test results
        axes=axes,
        class_labels=['Class A', 'Class B', 'Class C']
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

    # Flatten axes array for easy indexing
    axes_flat = axes.flatten()

    # Create each confusion matrix using the core function
    for i, ((y_true, y_pred), title) in enumerate(zip(datasets, titles)):
        plot_confusion_matrix(
            y_true,
            y_pred,
            axes_flat[i],
            title,
            class_labels=class_labels,
        )

    return axes
