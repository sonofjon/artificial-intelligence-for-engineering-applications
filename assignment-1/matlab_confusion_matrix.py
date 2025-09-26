"""
MATLAB-style Confusion Matrix Visualization Module

This module provides functions to create confusion matrices that match MATLAB's
appearance and functionality, including precision/recall summaries and dual-color
percentage displays.

Author: Engineers 4.0
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import confusion_matrix


def plot_matlab_style_confusion_matrix(y_true, y_pred, ax, title="Confusion Matrix", 
                                     class_labels=None, colors=None, font_sizes=None,
                                     show_percentages=True, show_counts=True):
    """
    Create a MATLAB-style confusion matrix with precision/recall summaries.
    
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
        Font sizes dictionary with keys: 'text', 'title', 'labels'
        If None, uses default sizes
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
        If y_true and y_pred have different lengths or if not binary classification
    """
    
    # Validate inputs
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    
    # Get raw confusion matrix
    cm_raw = confusion_matrix(y_true, y_pred)
    
    # Check if binary classification
    if cm_raw.shape != (2, 2):
        raise ValueError("Currently only supports binary classification (2x2 confusion matrix)")
    
    # Set default parameters
    if class_labels is None:
        class_labels = ['1', '2']
    
    if colors is None:
        colors = {
            'correct': '#90EE90',     # Light green for correct predictions
            'incorrect': '#FFB6C1',   # Light pink for incorrect predictions  
            'summary': '#E6E6FA'      # Light lavender for precision/recall cells
        }
    
    if font_sizes is None:
        font_sizes = {
            'text': 8,
            'title': 12,
            'labels': 10
        }
    
    # Calculate metrics
    tn, fp, fn, tp = cm_raw.ravel()
    
    # Calculate precision, recall, and accuracy for each class
    # For binary classification with classes 0 and 1:
    recall_class0 = tn / (tn + fn) if (tn + fn) > 0 else 0      # Class 0 recall
    recall_class1 = tp / (tp + fn) if (tp + fn) > 0 else 0      # Class 1 recall
    
    precision_class0 = tn / (tn + fp) if (tn + fp) > 0 else 0   # Class 0 precision  
    precision_class1 = tp / (tp + fp) if (tp + fp) > 0 else 0   # Class 1 precision
    
    overall_accuracy = (tp + tn) / (tp + tn + fp + fn)
    
    # Set up the plot area for 3x3 grid
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 2.5)
    ax.invert_yaxis()
    
    # Draw colored rectangles for the 3x3 grid
    # Main confusion matrix cells (2x2)
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, facecolor=colors['correct'], 
                          edgecolor='black', linewidth=1))     # tn
    ax.add_patch(Rectangle((0.5, -0.5), 1, 1, facecolor=colors['incorrect'], 
                          edgecolor='black', linewidth=1))     # fp
    ax.add_patch(Rectangle((-0.5, 0.5), 1, 1, facecolor=colors['incorrect'], 
                          edgecolor='black', linewidth=1))     # fn
    ax.add_patch(Rectangle((0.5, 0.5), 1, 1, facecolor=colors['correct'], 
                          edgecolor='black', linewidth=1))     # tp
    
    # Summary cells (precision/recall/accuracy)
    ax.add_patch(Rectangle((1.5, -0.5), 1, 1, facecolor=colors['summary'], 
                          edgecolor='black', linewidth=1))     # recall class 0
    ax.add_patch(Rectangle((1.5, 0.5), 1, 1, facecolor=colors['summary'], 
                          edgecolor='black', linewidth=1))     # recall class 1
    ax.add_patch(Rectangle((-0.5, 1.5), 1, 1, facecolor=colors['summary'], 
                          edgecolor='black', linewidth=1))     # precision class 0
    ax.add_patch(Rectangle((0.5, 1.5), 1, 1, facecolor=colors['summary'], 
                          edgecolor='black', linewidth=1))     # precision class 1
    ax.add_patch(Rectangle((1.5, 1.5), 1, 1, facecolor=colors['summary'], 
                          edgecolor='black', linewidth=1))     # overall accuracy
    
    # Create text content based on options
    def format_cell_text(count, total):
        """Format text for confusion matrix cells based on display options."""
        if show_counts and show_percentages:
            return f'{count}\n{count/total:.1%}'
        elif show_counts:
            return str(count)
        elif show_percentages:
            return f'{count/total:.1%}'
        else:
            return str(count)  # Default to counts if both are False
    
    # Create all text objects first (minimal parameters)
    text_objects = []
    
    # Main confusion matrix cell values
    text_objects.append(ax.text(0, 0, format_cell_text(tn, tn+fp), va="center", color='black'))
    text_objects.append(ax.text(1, 0, format_cell_text(fp, tn+fp), va="center", color='black'))
    text_objects.append(ax.text(0, 1, format_cell_text(fn, fn+tp), va="center", color='black'))  
    text_objects.append(ax.text(1, 1, format_cell_text(tp, fn+tp), va="center", color='black'))
    
    # Precision/Recall with separate colors for success/error rates
    # Recall for class 0 (stacked green success rate on bottom, red error rate on top)
    text_objects.append(ax.text(2, 0, f'{recall_class0:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 0, f'{(1-recall_class0):.1%}', va="top", color='red'))
    
    # Recall for class 1
    text_objects.append(ax.text(2, 1, f'{recall_class1:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 1, f'{(1-recall_class1):.1%}', va="top", color='red'))
    
    # Precision for class 0
    text_objects.append(ax.text(0, 2, f'{precision_class0:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(0, 2, f'{(1-precision_class0):.1%}', va="top", color='red'))
    
    # Precision for class 1
    text_objects.append(ax.text(1, 2, f'{precision_class1:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(1, 2, f'{(1-precision_class1):.1%}', va="top", color='red'))
    
    # Overall accuracy (stacked success/error rates)
    text_objects.append(ax.text(2, 2, f'{overall_accuracy:.1%}', va="bottom", color='green'))
    text_objects.append(ax.text(2, 2, f'{(1-overall_accuracy):.1%}', va="top", color='red'))
    
    # Set common text formatting for all text objects
    for text_obj in text_objects:
        text_obj.set_ha("center")
        text_obj.set_fontsize(font_sizes['text'])
        text_obj.set_fontweight('bold')
    
    # Set up axis labels and ticks
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 1, 2]) 
    ax.set_xticklabels([class_labels[0], class_labels[1], ''])
    ax.set_yticklabels([class_labels[0], class_labels[1], ''])
    ax.set_xlabel('Target Class')
    ax.set_ylabel('Output Class')
    ax.set_title(title)
    
    # Set title font size separately
    ax.title.set_fontsize(font_sizes['title'])
    
    # Set all other axis font sizes
    ax.tick_params(axis='both', which='major', labelsize=font_sizes['labels'])
    for item in ([ax.xaxis.label, ax.yaxis.label] + ax.get_xticklabels() + ax.get_yticklabels()):
        item.set_fontsize(font_sizes['labels'])
    
    return ax


def create_confusion_matrix_figure(datasets, titles, figsize=(6, 6), save_path=None):
    """
    Create a figure with multiple MATLAB-style confusion matrices.
    
    Parameters:
    -----------
    datasets : list of tuples
        List of (y_true, y_pred) tuples for each confusion matrix
    titles : list of str
        Titles for each confusion matrix subplot
    figsize : tuple, optional
        Figure size (width, height) in inches (default: (6, 6))
    save_path : str or None, optional
        If provided, saves the figure to this path (supports PDF, PNG, etc.)
        
    Returns:
    --------
    tuple
        (fig, axes) - matplotlib figure and axes objects
    """
    
    n_plots = len(datasets)
    if n_plots != len(titles):
        raise ValueError("Number of datasets must match number of titles")
    
    # Determine subplot layout
    if n_plots <= 4:
        rows, cols = 2, 2
    elif n_plots <= 6:
        rows, cols = 2, 3  
    elif n_plots <= 9:
        rows, cols = 3, 3
    else:
        raise ValueError("Maximum 9 confusion matrices supported")
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    
    # Handle single subplot case
    if n_plots == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Create each confusion matrix
    for i, ((y_true, y_pred), title) in enumerate(zip(datasets, titles)):
        plot_matlab_style_confusion_matrix(y_true, y_pred, axes[i], title)
    
    # Hide unused subplots
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        print(f'Confusion matrices saved as \'{save_path}\'')
    
    return fig, axes


# Example usage and convenience functions
def quick_binary_confusion_matrix(y_true, y_pred, title="Confusion Matrix", 
                                 class_names=None, save_path=None):
    """
    Quick function to create a single MATLAB-style confusion matrix.
    
    Parameters:
    -----------
    y_true : array-like
        True class labels
    y_pred : array-like
        Predicted class labels  
    title : str, optional
        Title for the plot
    class_names : list or None, optional
        Names for the classes (e.g., ['Benign', 'Malignant'])
    save_path : str or None, optional
        If provided, saves the figure to this path
        
    Returns:
    --------
    tuple
        (fig, ax) - matplotlib figure and axes objects
    """
    
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    
    plot_matlab_style_confusion_matrix(y_true, y_pred, ax, title, 
                                     class_labels=class_names)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, format='pdf', bbox_inches='tight')
        print(f'Confusion matrix saved as \'{save_path}\'')
    
    return fig, ax