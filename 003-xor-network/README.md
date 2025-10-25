# Tutorial 003: XOR Neural Network

## What You'll Learn

This tutorial demonstrates why neural networks need hidden layers by solving the classic XOR problem - a problem that **cannot** be solved by linear models.

**Topics Covered:**
1. **The XOR Problem** - Understanding non-linear separability
2. **Neural Network Architecture** - Input → Hidden → Output layers
3. **Activation Functions** - Sigmoid for non-linearity
4. **Backpropagation** - Gradient flow through multiple layers
5. **Binary Classification** - Using Binary Cross-Entropy loss
6. **Decision Boundaries** - Visualizing what the network learned

## The XOR Problem

XOR (exclusive OR) is a logical operation that returns true only when inputs differ:

| X1 | X2 | XOR |
|----|----|-----|
| 0  | 0  | 0   |
| 0  | 1  | 1   |
| 1  | 0  | 1   |
| 1  | 1  | 0   |

### Why XOR is Special

**Linear models can't solve XOR!**

Try to draw a single straight line that separates the 1s from the 0s - it's impossible. This is called "not linearly separable."

```
X2
^
1 |  [1]    [0]
  |
0 |  [0]    [1]
  +-----------> X1
    0       1
```

No single line can separate [1] from [0] for all four points!

### The Solution: A Hidden Layer

A neural network with a hidden layer can:
1. **Transform** the input space into a new representation (hidden layer)
2. **Combine** those features to solve XOR (output layer)

This is the fundamental insight of deep learning: layers transform data into representations that ARE linearly separable.

## Prerequisites

- Completed Tutorial 001 (Tensor Basics)
- Completed Tutorial 002 (Linear Regression)
- Understanding of gradient descent

## Running the Tutorial

```bash
cd 003-xor-network
../001-tensor-basics/mlx-run
```

Or open in Xcode:
```bash
open Package.swift
# Press Cmd+R to run
```

## Network Architecture

```
Input Layer (2 neurons)
    ↓
Hidden Layer (4 neurons) + Sigmoid
    ↓
Output Layer (1 neuron) + Sigmoid
```

**Why 4 hidden neurons?**
- Provides enough capacity to learn XOR's non-linear pattern
- Not too many to cause overfitting on this tiny dataset
- Rule of thumb: Start with 2-3x the input size for small problems

## Visualization Output

This tutorial generates visualizations showing how the network learns to separate XOR:

- **`output/training.gif`** - Animated decision boundary evolution
- **`output/loss_curve.png`** - Loss over training epochs
- **`output/epoch_*.png`** - Individual frames (saved every 500 epochs)

The decision boundary visualization shows:
- **Red regions**: Network predicts 1 (True)
- **Blue regions**: Network predicts 0 (False)
- **Red circles**: Data points labeled 1
- **Black circles**: Data points labeled 0

Watch as the network learns to create curved decision boundaries!

## Key Concepts Explained

### Sigmoid Activation Function

```swift
sigmoid(x) = 1 / (1 + e^(-x))
```

**Properties:**
- Range: (0, 1) - perfect for probabilities
- Smooth and differentiable everywhere
- Introduces non-linearity (critical for learning XOR)

**Why we need it:** Without non-linear activation, multiple layers collapse into a single linear transformation. Activation functions let networks learn complex patterns.

### Binary Cross-Entropy Loss

```swift
loss = -mean(y * log(prediction) + (1 - y) * log(1 - prediction))
```

**Better than MSE for classification because:**
- Heavily penalizes confident wrong predictions
- Gradients don't vanish when far from target
- Natural fit for sigmoid outputs (probabilities)

### Backpropagation

Gradients flow backward through the network:

1. **Output layer**: How much did output contribute to loss?
2. **Hidden layer**: How much did each hidden neuron contribute?

The chain rule connects these layers:
```
∂Loss/∂w1 = ∂Loss/∂a2 × ∂a2/∂z2 × ∂z2/∂a1 × ∂a1/∂z1 × ∂z1/∂w1
```

MLX will automate this in later tutorials using `grad()`, but here we compute it manually to understand the mechanics.

## Expected Output

You should see the loss decrease dramatically in the first few thousand epochs:

```
Epoch 0/10000: Loss = 0.7234
Epoch 500/10000: Loss = 0.3421
Epoch 1000/10000: Loss = 0.1205
...
Epoch 9500/10000: Loss = 0.0087

Testing the Trained Network:
0 XOR 0 = 0 (predicted: 0.0234 ≈ 0)
0 XOR 1 = 1 (predicted: 0.9801 ≈ 1)
1 XOR 0 = 1 (predicted: 0.9789 ≈ 1)
1 XOR 1 = 0 (predicted: 0.0156 ≈ 0)
```

Perfect classification! All predictions are close to the correct values.

## Exercises for Learners

1. **Reduce hidden neurons** - Try 2 instead of 4. Can it still learn XOR?
2. **Change learning rate** - Try 0.1 and 1.0. What happens to convergence?
3. **Remove activation** - Comment out sigmoid in hidden layer. Can it learn XOR now?
4. **More epochs** - Train for 20,000 epochs. Does loss keep decreasing?
5. **Add more data** - Add noise around the 4 XOR points. Does it still work?

## What's Next?

**Tutorial 004: Text Classification** - We'll move from toy problems to real NLP! Learn about:
- Word embeddings
- Text preprocessing
- Sentiment analysis
- Working with real datasets

## Mathematical Details

### Forward Pass

**Hidden layer:**
```
z1 = X @ w1 + b1
a1 = sigmoid(z1)
```

**Output layer:**
```
z2 = a1 @ w2 + b2
a2 = sigmoid(z2)
```

### Backward Pass

**Output layer gradients:**
```
dz2 = a2 - y
dw2 = (a1.T @ dz2) / n
db2 = mean(dz2)
```

**Hidden layer gradients:**
```
da1 = dz2 @ w2.T
dz1 = da1 * sigmoid'(z1)
dw1 = (X.T @ dz1) / n
db1 = mean(dz1)
```

**Where:**
- `@` = matrix multiplication
- `*` = element-wise multiplication
- `sigmoid'(z) = sigmoid(z) * (1 - sigmoid(z))`

## Why This Matters

XOR demonstrates the fundamental limitation of linear models and the power of neural networks:

- **Linear models** (like Tutorial 002) can only learn linear relationships
- **Neural networks** (with hidden layers) can learn arbitrary non-linear patterns
- **Deep learning** extends this to many layers for even more complex patterns

This same principle scales to:
- Image recognition (pixels → features → objects)
- Language understanding (words → context → meaning)
- Game playing (board states → strategies → moves)

Every modern AI system relies on this insight: **layers create representations**.
