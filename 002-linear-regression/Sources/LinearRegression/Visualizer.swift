import Foundation
import CoreGraphics
import CoreText
import AppKit
import ImageIO
import UniformTypeIdentifiers

struct Visualizer {
    static func drawRegressionPlot(
        xData: [Float],
        yData: [Float],
        w: Float,
        b: Float,
        epoch: Int,
        loss: Float,
        outputPath: String,
        flipX: Bool = false,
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

        // Find data bounds
        let xMin: Float = 0
        let xMax: Float = 10
        let yMin: Float = 0
        let yMax: Float = 25

        let plotWidth = CGFloat(width) - 2 * padding
        let plotHeight = CGFloat(height) - 2 * padding

        // Helper to convert data coordinates to screen coordinates
        func toScreen(x: Float, y: Float) -> CGPoint {
            let normalizedX = CGFloat((x - xMin) / (xMax - xMin))
            let normalizedY = CGFloat((y - yMin) / (yMax - yMin))

            let screenX: CGFloat
            let screenY: CGFloat

            if flipX {
                screenX = CGFloat(width) - padding - (plotWidth * normalizedX)
            } else {
                screenX = padding + plotWidth * normalizedX
            }

            if flipY {
                screenY = padding + plotHeight * normalizedY
            } else {
                screenY = CGFloat(height) - padding - (plotHeight * normalizedY)
            }

            return CGPoint(x: screenX, y: screenY)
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

        // Draw regression line
        context.setStrokeColor(CGColor(red: 1, green: 0, blue: 0, alpha: 0.8))
        context.setLineWidth(3)

        let y1 = w * xMin + b
        let y2 = w * xMax + b
        let p1 = toScreen(x: xMin, y: y1)
        let p2 = toScreen(x: xMax, y: y2)

        context.move(to: p1)
        context.addLine(to: p2)
        context.strokePath()

        // Draw true line (y = 2x + 3) in blue
        context.setStrokeColor(CGColor(red: 0, green: 0, blue: 1, alpha: 0.4))
        context.setLineWidth(2)
        context.setLineDash(phase: 0, lengths: [5, 5])

        let trueY1: Float = 2 * xMin + 3
        let trueY2: Float = 2 * xMax + 3
        let trueP1 = toScreen(x: xMin, y: trueY1)
        let trueP2 = toScreen(x: xMax, y: trueY2)

        context.move(to: trueP1)
        context.addLine(to: trueP2)
        context.strokePath()
        context.setLineDash(phase: 0, lengths: [])

        // Draw data points
        context.setFillColor(CGColor(red: 0, green: 0.5, blue: 0, alpha: 0.6))
        for i in 0..<xData.count {
            let point = toScreen(x: xData[i], y: yData[i])
            context.fillEllipse(in: CGRect(x: point.x - 3, y: point.y - 3, width: 6, height: 6))
        }

        // Draw title
        let title = "Epoch \(epoch) - Loss: \(String(format: "%.4f", loss))"
        drawText(context: context, text: title, x: CGFloat(width) / 2, y: 30, fontSize: 20, centered: true)

        // Draw legend
        drawText(context: context, text: "Red: Current (w=\(String(format: "%.2f", w)), b=\(String(format: "%.2f", b)))",
                x: CGFloat(width) / 2, y: CGFloat(height) - 20, fontSize: 14, centered: true)
        drawText(context: context, text: "Blue: True (w=2.0, b=3.0)",
                x: CGFloat(width) / 2, y: CGFloat(height) - 5, fontSize: 14, centered: true)

        // Save image with flips
        if var image = context.makeImage() {
            if flipY {
                image = flipImageVertically(image)
            }
            if flipX {
                image = flipImageHorizontally(image)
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
            let y = padding + plotHeight * CGFloat(normalizedLoss)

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

        // Save image
        if let image = context.makeImage() {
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

    private static func flipImageHorizontally(_ image: CGImage) -> CGImage {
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

        context.translateBy(x: CGFloat(width), y: 0)
        context.scaleBy(x: -1.0, y: 1.0)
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
