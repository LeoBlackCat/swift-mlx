import Foundation
import CoreGraphics
import CoreText
import AppKit
import ImageIO
import UniformTypeIdentifiers
import MLX

struct Visualizer {
    static func drawDecisionBoundary(
        w1: MLXArray,
        b1: MLXArray,
        w2: MLXArray,
        b2: MLXArray,
        sigmoid: (MLXArray) -> MLXArray,
        epoch: Int,
        loss: Float,
        outputPath: String,
        flipY: Bool = false
    ) {
        let width = 800
        let height = 600
        let padding: CGFloat = 60

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return }

        // White background
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))

        let plotWidth = CGFloat(width) - 2 * padding
        let plotHeight = CGFloat(height) - 2 * padding

        // Helper to convert normalized coordinates to screen coordinates
        func toScreen(x: Float, y: Float) -> CGPoint {
            let screenX = padding + plotWidth * CGFloat(x)
            let screenY = CGFloat(height) - padding - (plotHeight * CGFloat(y))
            return CGPoint(x: screenX, y: screenY)
        }

        // Draw decision boundary heatmap
        let resolution = 100
        for i in 0..<resolution {
            for j in 0..<resolution {
                let x = Float(i) / Float(resolution - 1)
                let y = Float(j) / Float(resolution - 1)

                // Run through network
                let input = MLXArray([x, y], [1, 2])
                let z1 = matmul(input, w1) + b1
                let a1 = sigmoid(z1)
                let z2 = matmul(a1, w2) + b2
                let output = sigmoid(z2)

                let prediction = output.item(Float.self)

                // Color based on prediction (0 = blue, 1 = red)
                let red = CGFloat(prediction)
                let blue = CGFloat(1.0 - prediction)
                context.setFillColor(CGColor(red: red, green: 0, blue: blue, alpha: 0.3))

                let point = toScreen(x: x, y: y)
                let cellSize = plotWidth / CGFloat(resolution)
                context.fill(CGRect(x: point.x, y: point.y - cellSize, width: cellSize, height: cellSize))
            }
        }

        // Draw axes
        context.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        context.setLineWidth(2)

        // Y axis
        context.move(to: CGPoint(x: padding, y: padding))
        context.addLine(to: CGPoint(x: padding, y: CGFloat(height) - padding))
        context.strokePath()

        // X axis
        context.move(to: CGPoint(x: padding, y: CGFloat(height) - padding))
        context.addLine(to: CGPoint(x: CGFloat(width) - padding, y: CGFloat(height) - padding))
        context.strokePath()

        // Draw XOR data points
        let xorData: [(Float, Float, Int)] = [
            (0.0, 0.0, 0),  // Black circle
            (0.0, 1.0, 1),  // Red circle
            (1.0, 0.0, 1),  // Red circle
            (1.0, 1.0, 0)   // Black circle
        ]

        for (x, y, label) in xorData {
            let point = toScreen(x: x, y: y)

            // Draw outer circle
            if label == 1 {
                context.setStrokeColor(CGColor(red: 1, green: 0, blue: 0, alpha: 1))
                context.setLineWidth(3)
            } else {
                context.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
                context.setLineWidth(3)
            }
            context.strokeEllipse(in: CGRect(x: point.x - 8, y: point.y - 8, width: 16, height: 16))

            // Fill inner circle
            if label == 1 {
                context.setFillColor(CGColor(red: 1, green: 0, blue: 0, alpha: 0.7))
            } else {
                context.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.7))
            }
            context.fillEllipse(in: CGRect(x: point.x - 5, y: point.y - 5, width: 10, height: 10))
        }

        // Draw title
        let title = "Epoch \(epoch) - Loss: \(String(format: "%.4f", loss))"
        drawText(context: context, text: title, x: CGFloat(width) / 2, y: 30, fontSize: 20, centered: true)

        // Draw axis labels
        drawText(context: context, text: "X1", x: CGFloat(width) - 20, y: CGFloat(height) - padding + 25, fontSize: 14, centered: false)
        drawText(context: context, text: "X2", x: padding - 25, y: 30, fontSize: 14, centered: false)

        // Draw legend
        drawText(context: context, text: "Red regions: Network predicts 1 (True)",
                x: CGFloat(width) / 2, y: CGFloat(height) - 20, fontSize: 14, centered: true)
        drawText(context: context, text: "Blue regions: Network predicts 0 (False)",
                x: CGFloat(width) / 2, y: CGFloat(height) - 5, fontSize: 14, centered: true)

        // Save image
        if var image = context.makeImage() {
            if flipY {
                image = flipImageVertically(image)
            }
            savePNG(image: image, path: outputPath)
        }
    }

    static func drawLossPlot(lossHistory: [Float], outputPath: String) {
        let width = 800
        let height = 600
        let padding: CGFloat = 60

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: 8,
            bytesPerRow: width * 4,
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return }

        // White background
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: width, height: height))

        guard let maxLoss = lossHistory.max(), let minLoss = lossHistory.min() else { return }

        let plotWidth = CGFloat(width) - 2 * padding
        let plotHeight = CGFloat(height) - 2 * padding

        // Draw axes
        context.setStrokeColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        context.setLineWidth(2)

        context.move(to: CGPoint(x: padding, y: padding))
        context.addLine(to: CGPoint(x: padding, y: CGFloat(height) - padding))
        context.strokePath()

        context.move(to: CGPoint(x: padding, y: CGFloat(height) - padding))
        context.addLine(to: CGPoint(x: CGFloat(width) - padding, y: CGFloat(height) - padding))
        context.strokePath()

        // Draw loss curve
        context.setStrokeColor(CGColor(red: 0, green: 0.5, blue: 1, alpha: 1))
        context.setLineWidth(2)

        for i in 0..<lossHistory.count {
            let x = padding + (CGFloat(i) / CGFloat(lossHistory.count - 1)) * plotWidth
            let normalizedLoss = (lossHistory[i] - minLoss) / (maxLoss - minLoss)
            let y = CGFloat(height) - padding - plotHeight * CGFloat(normalizedLoss)

            if i == 0 {
                context.move(to: CGPoint(x: x, y: y))
            } else {
                context.addLine(to: CGPoint(x: x, y: y))
            }
        }
        context.strokePath()

        // Draw title
        drawText(context: context, text: "Training Loss Over Time", x: CGFloat(width) / 2, y: 30, fontSize: 20, centered: true)

        // Draw axis labels
        drawText(context: context, text: "Epochs", x: CGFloat(width) / 2, y: CGFloat(height) - 20, fontSize: 14, centered: true)
        drawText(context: context, text: "Loss", x: 20, y: CGFloat(height) / 2, fontSize: 14, centered: false)

        // Save image with flip
        if var image = context.makeImage() {
            image = flipImageVertically(image)
            savePNG(image: image, path: outputPath)
        }
    }

    private static func drawText(context: CGContext, text: String, x: CGFloat, y: CGFloat, fontSize: CGFloat, centered: Bool) {
        let attributes: [NSAttributedString.Key: Any] = [
            .font: NSFont.systemFont(ofSize: fontSize),
            .foregroundColor: NSColor.black
        ]
        let attributedString = NSAttributedString(string: text, attributes: attributes)
        let line = CTLineCreateWithAttributedString(attributedString)

        var xPos = x
        if centered {
            let bounds = CTLineGetBoundsWithOptions(line, [])
            xPos = x - bounds.width / 2
        }

        context.textMatrix = .identity
        context.translateBy(x: xPos, y: y)
        context.scaleBy(x: 1, y: -1)
        CTLineDraw(line, context)
        context.scaleBy(x: 1, y: -1)
        context.translateBy(x: -xPos, y: -y)
    }

    private static func savePNG(image: CGImage, path: String) {
        let url = URL(fileURLWithPath: path)
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            print("Failed to create image destination")
            return
        }
        CGImageDestinationAddImage(destination, image, nil)
        CGImageDestinationFinalize(destination)
    }

    private static func flipImageVertically(_ image: CGImage) -> CGImage {
        let width = image.width
        let height = image.height

        guard let context = CGContext(
            data: nil,
            width: width,
            height: height,
            bitsPerComponent: image.bitsPerComponent,
            bytesPerRow: 0,
            space: image.colorSpace ?? CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: image.bitmapInfo.rawValue
        ) else {
            return image
        }

        context.translateBy(x: 0, y: CGFloat(height))
        context.scaleBy(x: 1.0, y: -1.0)
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))

        return context.makeImage() ?? image
    }

    static func createGIF(from imagePaths: [String], outputPath: String, delay: TimeInterval = 0.1) {
        let fileProperties: [String: Any] = [
            kCGImagePropertyGIFDictionary as String: [
                kCGImagePropertyGIFLoopCount as String: 0
            ]
        ]

        let frameProperties: [String: Any] = [
            kCGImagePropertyGIFDictionary as String: [
                kCGImagePropertyGIFDelayTime as String: delay
            ]
        ]

        let url = URL(fileURLWithPath: outputPath)
        guard let destination = CGImageDestinationCreateWithURL(
            url as CFURL,
            UTType.gif.identifier as CFString,
            imagePaths.count,
            nil
        ) else {
            print("Failed to create GIF destination")
            return
        }

        CGImageDestinationSetProperties(destination, fileProperties as CFDictionary)

        for imagePath in imagePaths {
            guard let imageSource = CGImageSourceCreateWithURL(URL(fileURLWithPath: imagePath) as CFURL, nil),
                  let image = CGImageSourceCreateImageAtIndex(imageSource, 0, nil) else {
                continue
            }
            CGImageDestinationAddImage(destination, image, frameProperties as CFDictionary)
        }

        if !CGImageDestinationFinalize(destination) {
            print("Failed to finalize GIF")
        }
    }
}
