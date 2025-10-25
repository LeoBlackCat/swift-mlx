# Tutorial 001: Tensor Basics

## What You'll Learn

This tutorial covers the absolute fundamentals of MLX:

1. **Creating Tensors** - From scalars to matrices, zeros, ones, and random values
2. **Tensor Properties** - Shape, dtype, dimensions, and size
3. **Basic Operations** - Addition, multiplication, and scalar operations
4. **Matrix Operations** - Matrix multiplication and transpose
5. **Reshaping** - Changing tensor dimensions without copying data
6. **Lazy Evaluation** - MLX's key performance feature
7. **Practical Example** - Computing dot products
8. **Aggregations** - Sum, mean, max, and axis-based operations

## Prerequisites

- macOS 14+
- Xcode 16+
- Apple Silicon Mac (M1/M2/M3/M4)
- Metal Toolchain (see setup below)

## Setup

First time only - install Metal Toolchain:
```bash
xcodebuild -downloadComponent MetalToolchain
```

## Running the Tutorial

**Option 1: Simple Script (Recommended)**
```bash
cd 001-tensor-basics
./run
```

**Option 2: Xcode (Easier for exploration)**
```bash
cd 001-tensor-basics
open Package.swift  # Opens in Xcode
# Then press Cmd+R to run
```

**Note:** `swift run` doesn't work with MLX because it can't compile Metal shaders. You must use `xcodebuild` or Xcode. The `./run` script handles this automatically.

## Key Concepts

### What is a Tensor?

A tensor is a multi-dimensional array of numbers. Think of it as:
- **Scalar** (0D): A single number (e.g., `42`)
- **Vector** (1D): An array of numbers (e.g., `[1, 2, 3]`)
- **Matrix** (2D): A table of numbers (e.g., `[[1, 2], [3, 4]]`)
- **Higher dimensions**: 3D, 4D, and beyond

### Lazy Evaluation

MLX uses **lazy evaluation** - it doesn't compute results immediately. Instead, it builds a computation graph and only evaluates when you need the result (like printing or calling `eval()`). This allows MLX to optimize and fuse operations for better performance.

### Why MLX?

- Built specifically for Apple Silicon
- Unified memory architecture (CPU/GPU share memory)
- Lazy evaluation for performance
- NumPy-like API that's familiar to ML practitioners
- Native Swift integration

## What's Next?

In Tutorial 002, we'll build a simple neural network from scratch using these tensor operations to understand training loops and gradient descent.
