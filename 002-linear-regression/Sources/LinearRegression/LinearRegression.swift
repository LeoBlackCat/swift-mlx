import MLX
import Foundation

@main
struct LinearRegression {
    static func main() {
        print("=== Linear Regression Tutorial ===\n")

        // MARK: - 1. Generate Training Data
        print("1. Generating Training Data")
        print("---------------------------")
        print("We'll learn the function: y = 2x + 3")
        print()

        // Create training data: y = 2x + 3 + noise
        let numSamples = 100
        let xData = MLXRandom.uniform(low: 0, high: 10, [numSamples, 1])

        // True relationship: y = 2x + 3
        let trueW = Float(2.0)
        let trueB = Float(3.0)
        let yData = xData * trueW + trueB + MLXRandom.normal([numSamples, 1]) * 0.5

        print("Generated \(numSamples) samples")
        print("First 5 samples:")
        print("X: \(xData[0..<5])")
        print("Y: \(yData[0..<5])")
        print()

        // MARK: - 2. Initialize Parameters
        print("2. Initialize Model Parameters")
        print("-------------------------------")
        print("Our model: y = w * x + b")
        print()

        // Initialize weight and bias randomly
        var w = MLXRandom.uniform(low: -1, high: 1, [1, 1])
        var b = MLXArray.zeros([1])

        print("Initial w: \(w.item(Float.self))")
        print("Initial b: \(b.item(Float.self))")
        print()
        print("(True values are w=\(trueW), b=\(trueB))")
        print()

        // MARK: - 3. Training Loop
        print("3. Training (with visualization)")
        print("----------------------------------")

        let learningRate = Float(0.01)
        let epochs = 3000

        // Prepare visualization
        var lossHistory: [Float] = []
        var imagePaths: [String] = []
        let outputDir = FileManager.default.currentDirectoryPath + "/output"
        try? FileManager.default.createDirectory(atPath: outputDir, withIntermediateDirectories: true)

        // Extract data for plotting
        let xPlotData = (0..<numSamples).map { xData[$0].item(Float.self) }
        let yPlotData = (0..<numSamples).map { yData[$0].item(Float.self) }

        for epoch in 0..<epochs {
            // Forward pass: predictions = w * x + b
            let predictions = matmul(xData, w) + b

            // Compute loss (Mean Squared Error)
            let errors = predictions - yData
            let loss = mean(square(errors))

            // Compute gradients manually
            // dLoss/dw = 2/n * sum(error * x)
            // dLoss/db = 2/n * sum(error)
            let dw = matmul(xData.T, errors) * (2.0 / Float(numSamples))
            let db = mean(errors) * 2.0

            // Update parameters using gradient descent
            w = w - dw * learningRate
            b = b - db * learningRate

            // Force evaluation
            eval(w, b, loss)

            // Record loss
            let lossValue = loss.item(Float.self)
            lossHistory.append(lossValue)

            // Save visualization every 50 epochs
            if epoch % 50 == 0 || epoch == epochs - 1 {
                let imagePath = "\(outputDir)/epoch_\(String(format: "%04d", epoch)).png"
                imagePaths.append(imagePath)

                // Generate 4 versions with different flips
                Visualizer.drawRegressionPlot(
                    xData: xPlotData,
                    yData: yPlotData,
                    w: w.item(Float.self),
                    b: b.item(Float.self),
                    epoch: epoch,
                    loss: lossValue,
                    outputPath: imagePath,
                    flipX: false,
                    flipY: true
                )

                if epoch == 0 {
                    // Create 4 test versions at epoch 0
                    Visualizer.drawRegressionPlot(
                        xData: xPlotData, yData: yPlotData,
                        w: w.item(Float.self), b: b.item(Float.self),
                        epoch: epoch, loss: lossValue,
                        outputPath: "\(outputDir)/test_noflip.png",
                        flipX: false, flipY: false
                    )
                    Visualizer.drawRegressionPlot(
                        xData: xPlotData, yData: yPlotData,
                        w: w.item(Float.self), b: b.item(Float.self),
                        epoch: epoch, loss: lossValue,
                        outputPath: "\(outputDir)/test_flipX.png",
                        flipX: true, flipY: false
                    )
                    Visualizer.drawRegressionPlot(
                        xData: xPlotData, yData: yPlotData,
                        w: w.item(Float.self), b: b.item(Float.self),
                        epoch: epoch, loss: lossValue,
                        outputPath: "\(outputDir)/test_flipY.png",
                        flipX: false, flipY: true
                    )
                    Visualizer.drawRegressionPlot(
                        xData: xPlotData, yData: yPlotData,
                        w: w.item(Float.self), b: b.item(Float.self),
                        epoch: epoch, loss: lossValue,
                        outputPath: "\(outputDir)/test_flipXY.png",
                        flipX: true, flipY: true
                    )
                }

                print("Epoch \(epoch)/\(epochs): Loss = \(lossValue), w = \(w.item(Float.self)), b = \(b.item(Float.self))")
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

        // MARK: - 4. Final Results
        print("4. Final Results")
        print("----------------")
        print("Learned parameters:")
        print("  w = \(w.item(Float.self)) (true: 2.0)")
        print("  b = \(b.item(Float.self)) (true: 3.0)")
        print()

        // MARK: - 5. Make Predictions
        print("5. Making Predictions")
        print("---------------------")

        let testX = MLXArray([Float(5.0)], [1, 1])
        let testPrediction = matmul(testX, w) + b
        let trueValue = testX.item(Float.self) * trueW + trueB

        print("Test input: x = 5.0")
        print("Predicted: y = \(testPrediction.item(Float.self))")
        print("True value: y = \(trueValue)")
        print()

        // MARK: - 6. Understanding the Components
        print("6. Key Concepts")
        print("---------------")
        print("• Forward Pass: Compute predictions from inputs")
        print("• Loss Function: Measures how wrong our predictions are (MSE)")
        print("• Gradients: Tell us how to adjust parameters to reduce loss")
        print("• Learning Rate: Controls how big our update steps are")
        print("• Epoch: One pass through all training data")
        print()

        print("=== Tutorial Complete! ===")
        print()
        print("Next: Tutorial 003 will tackle XOR with a 2-layer network")
    }
}
