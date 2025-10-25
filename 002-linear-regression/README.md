# Tutorial 002: Linear Regression

## What You'll Learn

This tutorial introduces the fundamentals of training a neural network using the simplest possible example: linear regression.

**Topics Covered:**
1. **Generating Training Data** - Creating synthetic data for a known function
2. **Model Parameters** - Weight and bias initialization
3. **Forward Pass** - Computing predictions from inputs
4. **Loss Function** - Mean Squared Error (MSE) to measure prediction quality
5. **Gradients** - Computing derivatives manually to understand backpropagation
6. **Gradient Descent** - Updating parameters to minimize loss
7. **Training Loop** - Iterating to improve the model

## The Problem

We want to learn the linear relationship: **y = 2x + 3**

Our model has the form: **y = w * x + b**

The goal is to train the model to discover that **w ≈ 2.0** and **b ≈ 3.0**.

## Prerequisites

- Completed Tutorial 001 (Tensor Basics)
- Understanding of basic algebra
- Xcode 16+ and Metal Toolchain installed

## Running the Tutorial

```bash
cd 002-linear-regression
./run
```

Or open in Xcode:
```bash
open Package.swift
# Press Cmd+R to run
```

## Visualization Output

This tutorial generates beautiful visualizations showing how the model learns:

- **`output/training.gif`** - Animated GIF showing the regression line converging to the true function
- **`output/loss_curve.png`** - Loss over training epochs
- **`output/epoch_*.png`** - Individual frames (saved every 50 epochs)

The visualizations show:
- Green dots: training data points
- Red line: current learned model (y = w*x + b)
- Blue dashed line: true function (y = 2x + 3)

Watch as the red line gradually aligns with the blue line!

**Tip:** Open `output/training.gif` in a browser or image viewer to see the animated training process!

## Key Concepts Explained

### Forward Pass
Compute predictions by applying the model to inputs:
```swift
predictions = matmul(xData, w) + b
```

### Loss Function (MSE)
Measures how far our predictions are from the true values:
```swift
loss = mean(square(predictions - yData))
```

Lower loss = better predictions!

### Gradients
Tell us how to adjust parameters to reduce loss. We compute them manually here:
```swift
dw = matmul(xData.T, errors) * (2.0 / numSamples)
db = mean(errors) * 2.0
```

In later tutorials, MLX will compute these automatically using `grad()`.

### Gradient Descent
Update parameters in the direction that reduces loss:
```swift
w = w - dw * learningRate
b = b - db * learningRate
```

### Learning Rate
Controls how big our update steps are:
- Too large: might overshoot and diverge
- Too small: slow convergence
- We use 0.01 here (a reasonable default)

### Epoch
One complete pass through all training data. We train for 100 epochs.

## Expected Output

You should see the loss decrease and parameters converge to the true values:

```
Epoch 0/100: Loss = 45.2, w = -0.3, b = 0.1
Epoch 10/100: Loss = 12.8, w = 1.2, b = 1.5
Epoch 20/100: Loss = 3.5, w = 1.7, b = 2.3
...
Epoch 90/100: Loss = 0.2, w = 2.01, b = 2.98

Final Results:
  w = 2.01 (true: 2.0)
  b = 2.98 (true: 3.0)
```

## Exercises for Learners

1. **Change the learning rate** - Try 0.001 and 0.1. What happens?
2. **More training data** - Increase `numSamples` to 1000. Does it converge faster?
3. **Different function** - Change the true relationship to `y = 5x - 2`
4. **Add noise** - Increase the noise multiplier from 0.5 to 2.0. What happens to the final parameters?

## What's Next?

**Tutorial 003: XOR Neural Network** - We'll build a 2-layer network to solve a problem that linear models can't handle: the XOR function. This demonstrates why "deep" learning exists!

## Mathematical Background

### Mean Squared Error (MSE)
```
MSE = (1/n) * Σ(prediction - actual)²
```

### Gradients for Linear Regression
```
∂Loss/∂w = (2/n) * Σ(error * x)
∂Loss/∂b = (2/n) * Σ(error)
```

Where `error = prediction - actual`

### Gradient Descent Update Rule
```
w_new = w_old - learning_rate * ∂Loss/∂w
b_new = b_old - learning_rate * ∂Loss/∂b
```
