import MLX
import Foundation

@main
struct XORNetwork {
    static func main() {
        print("=== XOR Neural Network Tutorial ===\n")

        // MARK: - 1. The XOR Problem
        print("1. The XOR Problem")
        print("------------------")
        print("XOR (exclusive OR) returns true only when inputs differ:")
        print("  0 XOR 0 = 0")
        print("  0 XOR 1 = 1")
        print("  1 XOR 0 = 1")
        print("  1 XOR 1 = 0")
        print()
        print("Why XOR matters: It's NOT linearly separable!")
        print("You can't draw a single line to separate 1s from 0s.")
        print("This requires a neural network with at least one hidden layer.")
        print()

        // MARK: - 2. Training Data
        print("2. Training Data")
        print("----------------")

        // XOR truth table
        let xData = MLXArray([
            Float(0.0), Float(0.0),  // Input: [0, 0]
            Float(0.0), Float(1.0),  // Input: [0, 1]
            Float(1.0), Float(0.0),  // Input: [1, 0]
            Float(1.0), Float(1.0)   // Input: [1, 1]
        ], [4, 2])

        let yData = MLXArray([
            Float(0.0),  // Output: 0
            Float(1.0),  // Output: 1
            Float(1.0),  // Output: 1
            Float(0.0)   // Output: 0
        ], [4, 1])

        print("Inputs (X):")
        print(xData)
        print()
        print("Expected Outputs (Y):")
        print(yData)
        print()

        // MARK: - 3. Network Architecture
        print("3. Network Architecture")
        print("-----------------------")
        print("Input Layer:  2 neurons (x1, x2)")
        print("Hidden Layer: 4 neurons (with sigmoid activation)")
        print("Output Layer: 1 neuron (with sigmoid activation)")
        print()
        print("Why 4 hidden neurons? Enough capacity to learn XOR's")
        print("non-linear pattern without overfitting this tiny dataset.")
        print()

        // Initialize weights and biases
        // Hidden layer: 2 inputs -> 4 neurons
        var w1 = MLXRandom.uniform(low: -1, high: 1, [2, 4])
        var b1 = MLXArray.zeros([4])

        // Output layer: 4 inputs -> 1 neuron
        var w2 = MLXRandom.uniform(low: -1, high: 1, [4, 1])
        var b2 = MLXArray.zeros([1])

        print("Initial parameters:")
        print("  w1 shape: \(w1.shape)")
        print("  b1 shape: \(b1.shape)")
        print("  w2 shape: \(w2.shape)")
        print("  b2 shape: \(b2.shape)")
        print()

        // MARK: - 4. Activation Function
        print("4. Activation Function: Sigmoid")
        print("--------------------------------")
        print("sigmoid(x) = 1 / (1 + e^(-x))")
        print("Range: (0, 1)")
        print("Used for: binary classification and hidden layer activation")
        print()

        func sigmoid(_ x: MLXArray) -> MLXArray {
            return 1.0 / (1.0 + exp(-x))
        }

        func sigmoidDerivative(_ x: MLXArray) -> MLXArray {
            let s = sigmoid(x)
            return s * (1.0 - s)
        }

        // MARK: - 5. Training Loop
        print("5. Training")
        print("-----------")

        let learningRate = Float(0.5)
        let epochs = 10000

        // Prepare visualization
        var lossHistory: [Float] = []
        var imagePaths: [String] = []
        let outputDir = FileManager.default.currentDirectoryPath + "/output"
        try? FileManager.default.createDirectory(atPath: outputDir, withIntermediateDirectories: true)

        for epoch in 0..<epochs {
            // Forward pass
            // Hidden layer
            let z1 = matmul(xData, w1) + b1
            let a1 = sigmoid(z1)

            // Output layer
            let z2 = matmul(a1, w2) + b2
            let a2 = sigmoid(z2)

            // Compute loss (Binary Cross-Entropy)
            let epsilon = Float(1e-7)  // Prevent log(0)
            let loss = -mean(yData * log(a2 + epsilon) + (1.0 - yData) * log(1.0 - a2 + epsilon))

            // Backpropagation
            // Output layer gradients
            let dz2 = a2 - yData
            let dw2 = matmul(a1.T, dz2) / Float(4)
            let db2 = mean(dz2, axes: [0])

            // Hidden layer gradients
            let da1 = matmul(dz2, w2.T)
            let dz1 = da1 * sigmoidDerivative(z1)
            let dw1 = matmul(xData.T, dz1) / Float(4)
            let db1 = mean(dz1, axes: [0])

            // Update parameters
            w1 = w1 - dw1 * learningRate
            b1 = b1 - db1 * learningRate
            w2 = w2 - dw2 * learningRate
            b2 = b2 - db2 * learningRate

            // Force evaluation
            eval(w1, b1, w2, b2, loss)

            // Record loss
            let lossValue = loss.item(Float.self)
            lossHistory.append(lossValue)

            // Save visualization every 500 epochs
            if epoch % 500 == 0 || epoch == epochs - 1 {
                let imagePath = "\(outputDir)/epoch_\(String(format: "%05d", epoch)).png"
                imagePaths.append(imagePath)

                Visualizer.drawDecisionBoundary(
                    w1: w1,
                    b1: b1,
                    w2: w2,
                    b2: b2,
                    sigmoid: sigmoid,
                    epoch: epoch,
                    loss: lossValue,
                    outputPath: imagePath,
                    flipY: true
                )

                print("Epoch \(epoch)/\(epochs): Loss = \(String(format: "%.4f", lossValue))")
            }
        }

        // Save loss curve
        print("\nGenerating loss curve...")
        Visualizer.drawLossPlot(lossHistory: lossHistory, outputPath: "\(outputDir)/loss_curve.png")

        // Create animated GIF
        print("Creating animated GIF...")
        Visualizer.createGIF(from: imagePaths, outputPath: "\(outputDir)/training.gif", delay: 0.2)
        print("✓ Visualization saved to: \(outputDir)/")
        print("  - training.gif (animated)")
        print("  - loss_curve.png")
        print()

        // MARK: - 6. Test the Network
        print("6. Testing the Trained Network")
        print("-------------------------------")

        for i in 0..<4 {
            let input = xData[i].expandedDimensions(axis: 0)

            // Forward pass
            let z1 = matmul(input, w1) + b1
            let a1 = sigmoid(z1)
            let z2 = matmul(a1, w2) + b2
            let prediction = sigmoid(z2)

            let x1 = xData[i, 0].item(Float.self)
            let x2 = xData[i, 1].item(Float.self)
            let expected = yData[i].item(Float.self)
            let predicted = prediction.item(Float.self)
            let rounded = predicted > 0.5 ? 1 : 0

            print("\(Int(x1)) XOR \(Int(x2)) = \(Int(expected)) (predicted: \(String(format: "%.4f", predicted)) ≈ \(rounded))")
        }
        print()

        // MARK: - 7. Understanding the Hidden Layer
        print("7. Understanding the Hidden Layer")
        print("---------------------------------")
        print("The hidden layer learned to create features that ARE linearly separable.")
        print("Each hidden neuron learns a different 'view' of the input space.")
        print("The output layer then combines these views to solve XOR.")
        print()
        print("This is the key insight: Deep learning transforms non-linearly")
        print("separable problems into linearly separable ones through layers.")
        print()

        // MARK: - 8. Key Concepts
        print("8. Key Concepts")
        print("---------------")
        print("• Non-linear Activation: Enables learning non-linear patterns")
        print("• Hidden Layer: Transforms input into learnable features")
        print("• Backpropagation: Propagates error backward through layers")
        print("• Binary Cross-Entropy: Loss function for binary classification")
        print("• Decision Boundary: The learned separator in input space")
        print()

        print("=== Tutorial Complete! ===")
        print()
        print("Next: Tutorial 004 will tackle text classification with embeddings")
    }
}
