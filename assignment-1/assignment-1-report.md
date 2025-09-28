# Assignment 1 Report: ANN Classification on Auto MPG Dataset

## Introduction

This report analyzes the performance of artificial neural networks (ANNs)
for classifying car origins using the Auto MPG dataset. The dataset contains
398 cars with 7 technical features (MPG, cylinders, displacement,
horsepower, weight, acceleration, and model year) to predict whether each
car is American, European, or Japanese. We implemented neural networks with
different architectures and training methods using scikit-learn's
MLPClassifier to investigate the effects of network design choices on
classification performance.

## Results & Analysis

### Question 1: Effect of Network Architecture

#### Effect of Increasing Neurons in Hidden Layer

We tested single hidden layer networks with varying numbers of neurons: 5,
7, 10, 15, 20, and 30.

**Key Findings (LBFGS solver, α=0.0001):**
- Performance peaks at small networks: optimal at 7 neurons (75.2% accuracy)
- Clear overfitting with larger networks: performance degrades beyond 7
  neurons
- Large networks show overfitting: 30 neurons shows high train-test gap

**Controlled Results:**
- 5 neurons: Cross-validation accuracy = 70.8% ± 4.3%
- 7 neurons: Cross-validation accuracy = 75.2% ± 4.4% (optimal)
- 10 neurons: Cross-validation accuracy = 69.9% ± 13.6%
- 15 neurons: Cross-validation accuracy = 64.0% ± 10.8%
- 20 neurons: Cross-validation accuracy = 68.1% ± 9.3%
- 30 neurons: Cross-validation accuracy = 69.1% ± 14.7% (overfitting)

#### Effect of Increasing Number of Hidden Layers

We compared networks with 1, 2, 3, and 4 hidden layers using controlled
experiments with fixed total neurons (20).

**Key Findings (LBFGS solver, α=0.0001):**
- Shallow networks perform best: 1-2 layers achieve optimal performance
  (76.3% accuracy)
- Deeper networks show moderate performance decline: 3+ layers drop to
  66-68% accuracy
- American cars (majority) maintain high performance (~89% recall) across
  architectures
- European cars consistently hurt by increased depth: 55.9% → 17.4% recall
  (1→4 layers)
- Japanese cars largely unaffected by depth: recall varies between 50-68%
  with no clear trend

**Controlled Results with Per-Class Effects:**
- 1 layer (20): 76.3% overall, European 55.9% recall, Japanese 52.1% recall
- 2 layers (10,10): 76.1% overall, European 56.5% recall, Japanese 52.9% recall
- 3 layers (7,7,6): 66.2% overall, European 18.7% recall, Japanese 67.9% recall
- 4 layers (5,5,5,5): 68.7% overall, European 17.4% recall, Japanese 50.4% recall

### Question 2: Quantifying ANN Performance

We used multiple metrics and statistical approaches to reliably assess
neural network performance:

#### Primary Performance Metrics

1. **Accuracy**: Overall percentage of correctly classified cars across all
   three origins
2. **Precision**: For each car origin, how often our predictions were
   correct
3. **Recall**: For each car origin, how many we successfully identified
4. **F1-Score**: Balanced measure combining precision and recall

#### Statistical Robustness Assessment

To ensure reliable results, we conducted uncertainty analysis using 20
different random train/test splits on our optimal LBFGS model (7 neurons,
single layer). This prevents overoptimistic results from a single "lucky"
train/test division. The statistical analysis (mean ± standard deviation,
confidence intervals) shows whether performance differences between models
are meaningful or just random variation.

**Overall Performance:**
- Mean accuracy: 75.2% ± 5.3%
- 95% confidence interval: 65.8% - 84.2%
- Range: 65.0% - 85.0%

**Per-Class Performance:**
- American cars: Precision 89.4% ± 5.5%, Recall 89.2% ± 4.9%
- European cars: Precision 55.8% ± 18.4%, Recall 51.9% ± 19.7%
- Japanese cars: Precision 50.9% ± 9.6%, Recall 52.1% ± 12.6%

**Robustness Conclusions:**
- The results show **moderate robustness** with reasonable standard
  deviations (5.3% for overall accuracy)
- **American car classification is highly robust** with low variability
  (±4.9-5.5% standard deviations)
- **European and Japanese car classifications show high variability**
  (±18.4-19.7% standard deviations), indicating less reliable performance
  that depends significantly on the specific train/test split
- The 95% confidence interval spans 18.4 percentage points (65.8%-84.2%),
  suggesting results can vary substantially depending on data splitting

### Question 3: Why Normalize Data?

Data normalization is essential for neural network training due to the
drastically different scales of input features:

#### Feature Scale Disparities

**Raw feature ranges in our dataset:**
- Weight: approximately 1,500 - 5,000 pounds
- Acceleration: approximately 8 - 25 seconds
- MPG: approximately 9 - 47 miles per gallon
- Cylinders: 3 - 8 cylinders

#### Impact on Neural Network Training

Without normalization:
- Features with larger scales (like weight) dominate the learning process
- Training converges slowly or fails to find optimal solutions
- Gradient-based optimization becomes inefficient

#### Our Normalization Approach

We used MinMaxScaler to transform all features to the range [0, 1]:
```
normalized_value = (original_value - min_value) / (max_value - min_value)
```

This ensures:
- All features contribute equally to the learning process
- Faster and more stable training convergence
- Better gradient flow during backpropagation

## Optimal Model Configuration

Based on our systematic analysis of LBFGS neural networks, the best
performing configuration was:

- **Architecture**: Single hidden layer with 7 neurons
- **Solver**: LBFGS optimizer
- **Regularization**: α = 0.0001
- **Cross-validation accuracy**: 75.2% ± 4.4%

However, it's important to note that even this optimal configuration shows
significant limitations in multi-class performance, with reliable
classification only for American cars (89.2% recall) while European and
Japanese cars remain poorly classified (~52% recall each). This suggests
that the available technical features may be insufficient for distinguishing
between all three car origins effectively.

## Conclusion

Our controlled experiments using LBFGS neural networks on the Auto MPG
dataset reveal three key insights:

1. **The optimal model fundamentally struggles with multi-class
   classification**: Despite achieving 75.2% overall accuracy, even our best
   configuration (7 neurons, single layer) only performs reliably on
   American cars (89.2% recall). European and Japanese cars show poor
   classification performance (~52% recall each), indicating that the
   technical features may not sufficiently distinguish between these
   minority classes.

2. **Optimal architecture is small and shallow**: LBFGS shows clear
   inverted-U pattern for neuron count (optimal at 7 neurons) and moderate
   performance decline with deeper networks (76% → 66-68% when going from 2
   to 3+ layers). The optimizer works best with simple architectures on
   small datasets.

3. **Layer depth primarily affects European car detection**: American cars
   maintain stable high performance (~89% recall across all depths), while
   deeper networks consistently hurt European car detection (55.9% → 17.4%
   recall from 1→4 layers) and Japanese cars remain largely unaffected
   (50-68% recall range). However, the minority classes (European and
   Japanese) show consistently poor performance across all architectures.

---

*Report generated from experimental results using scikit-learn MLPClassifier on the Auto MPG dataset (398 samples, 7 features, 3-class classification).*
