# Assignment 2 Report: ANN Regression on Auto MPG Dataset

## Introduction

This report analyzes the performance of artificial neural networks (ANNs)
for predicting Miles Per Gallon (MPG) using the Auto MPG dataset. The
dataset contains 398 cars with 7 technical features (cylinders,
displacement, horsepower, weight, acceleration, model year, and origin) to
predict the continuous MPG values ranging from 9.0 to 46.6. We tested
different neural network architectures and solvers using scikit-learn's
MLPRegressor to see what works best for predicting MPG.

## Results & Analysis

### Question 1: Effect of Network Architecture

#### Effect of Increasing Hidden Layer Size

We conducted systematic experiments testing architectures from single layers
(5-30 neurons) to complex 4-layer networks, using SGD, Adam, and LBFGS
solvers with proper cross-validation methodology.

**Key Findings (Fixed α=0.0001, 20-fold ShuffleSplit CV):**
- Optimal architecture is moderate-sized: (20, 15) achieves best performance
  (86.9% R²)
- Single layers competitive: (15,) achieves 85.9% R² with LBFGS solver
- Complex networks show diminishing returns: 4-layer architectures rank
  lower despite higher parameter counts
- Regularization strength (α) had minimal impact: testing α values from
  0.0001 to 0.1 showed negligible performance differences, indicating the
  model isn't overfitting and the dataset has strong signal

**Top Architecture Results:**
- (20, 15): CV R² = 86.9% ± 2.4% (SGD solver)
- (15, 20, 10): CV R² = 86.8% ± 2.5% (SGD solver)
- (30, 20): CV R² = 86.6% ± 2.4% (SGD solver)

**Solver-Specific Insights:**
- SGD shows consistent performance across architecture complexity with
  minimal overfitting (gaps 0.034-0.042)
- Adam handles complex 4-layer networks better than SGD but with slightly
  higher variance
- LBFGS excels with single layers but shows higher overfitting tendency (gap
  0.056 vs 0.035-0.042 for others)

### Question 2: Quantifying Regression Performance

We used multiple metrics to evaluate the regression models:

#### Primary Performance Metrics

1. **R² Score (Coefficient of Determination)**: Proportion of variance in
   MPG explained by the model (0-100%)
2. **Mean Squared Error (MSE)**: Average squared prediction errors in (MPG)²
   units
3. **Mean Absolute Error (MAE)**: Average absolute prediction errors in MPG
   units

#### Statistical Robustness Assessment

We ran 20 different random train/test splits with ShuffleSplit
cross-validation to avoid getting misleading results from one particular
data split.

**Optimal Model Performance (SGD, (20,15), α=0.0001):**
- Cross-validation R²: 86.9% ± 2.4%
- Training R²: 90.8% (healthy 3.9% generalization gap)

**Robustness Analysis:**
- **Performance is highly stable**: Standard deviation of only ±2.4% across
  20 random splits
- **Minimal overfitting**: Train-validation gaps consistently 3.4-4.6%
  across top models
- **Tight performance clustering**: Top 20 models span only 0.856-0.869 R²
  (1.3% range)

**Performance Plateau:**

All top 20 configurations achieve statistically equivalent performance (R² =
85.6%-86.9%), indicating the MPG prediction task has reached its fundamental
accuracy limit with neural networks given the available features.

## Optimal Model Configurations

Here are three good configurations depending on what you need:

### Maximum Performance: SGD + (20, 15)
- **Architecture**: 2 hidden layers (20, 15 neurons)
- **Solver**: SGD with default parameters
- **Cross-validation R²**: 86.9% ± 2.4%
- **When to use**: If you want the highest accuracy

### Simplicity + Performance: LBFGS + (15,)
- **Architecture**: Single hidden layer (15 neurons)
- **Solver**: LBFGS optimizer
- **Cross-validation R²**: 85.9% ± 2.7%
- **Advantages**: 136 parameters vs 491, faster convergence
- **When to use**: If you want a simple, fast model

### Ultra-Simple: LBFGS + (7, 5)
- **Architecture**: 2 hidden layers (7, 5 neurons)
- **Solver**: LBFGS optimizer
- **Cross-validation R²**: 85.6% ± 3.3%
- **Advantages**: Only 61 parameters, minimal computational overhead
- **When to use**: If you need the smallest possible model

## Key Insights

1. **Best Architecture**: The (20, 15) two-layer network achieved
   optimal performance (86.9% R²) for this dataset

2. **Solver Performance**: SGD achieved the best results on this Auto MPG
   dataset, outperforming Adam and LBFGS for most architectures

3. **Simplicity vs Complexity**: Single layer networks (15 neurons) achieved
   85.9% R² - outperforming many complex 4-layer architectures while using
   far fewer parameters

## Conclusion

The experiments show that neural networks can predict MPG quite well (87%
R²). The key findings indicate that moderate complexity architectures work
best - simple 2-layer networks outperform both overly simple single layers
and complex 4+ layer architectures.

The most practical insight is that performance differences between
reasonable architectures are minimal (85.6%-86.9% R²), so you can choose
simpler models without losing much accuracy. For this automotive dataset,
the relationship between car specifications and fuel efficiency appears
well-captured by basic 2-layer networks - more complexity doesn't help.

---

*Report generated from experimental results using scikit-learn MLPRegressor
on the Auto MPG dataset (398 samples, 7-8 features, continuous regression
target).*
