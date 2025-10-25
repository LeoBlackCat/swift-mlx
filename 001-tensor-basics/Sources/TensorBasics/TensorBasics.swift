import MLX
import Foundation

@main
struct TensorBasics {
    static func main() {
        print("=== MLX Tensor Basics Tutorial ===\n")

        // MARK: - 1. Creating Tensors
        print("1. Creating Tensors")
        print("-------------------")

        // From arrays
        let scalar = MLXArray(Float(42))
        print("Scalar: \(scalar)")

        let vector = MLXArray([Float(1), Float(2), Float(3), Float(4), Float(5)])
        print("Vector: \(vector)")

        // Matrix: flatten the data and specify shape
        let matrix = MLXArray([Float(1), Float(2), Float(3), Float(4), Float(5), Float(6)], [2, 3])
        print("Matrix (2x3): \(matrix)")

        // Special tensors
        let zeros = MLXArray.zeros([2, 3])
        print("Zeros (2x3): \(zeros)")

        let ones = MLXArray.ones([3, 2])
        print("Ones (3x2): \(ones)")

        let randn = MLXRandom.normal([2, 2])
        print("Random normal (2x2): \(randn)")

        print()

        // MARK: - 2. Tensor Properties
        print("2. Tensor Properties")
        print("--------------------")
        print("Matrix shape: \(matrix.shape)")
        print("Matrix dtype: \(matrix.dtype)")
        print("Matrix ndim: \(matrix.ndim)")
        print("Matrix size: \(matrix.size)")
        print()

        // MARK: - 3. Basic Operations
        print("3. Basic Operations")
        print("-------------------")

        let a = MLXArray([Float(1), Float(2), Float(3), Float(4)])
        let b = MLXArray([Float(5), Float(6), Float(7), Float(8)])

        print("a: \(a)")
        print("b: \(b)")
        print("a + b: \(a + b)")
        print("a * b (element-wise): \(a * b)")
        print("a * 10 (scalar multiply): \(a * 10)")
        print()

        // MARK: - 4. Matrix Operations
        print("4. Matrix Operations")
        print("--------------------")

        let m1 = MLXArray([Float(1.0), Float(2.0), Float(3.0), Float(4.0)], [2, 2])
        let m2 = MLXArray([Float(5.0), Float(6.0), Float(7.0), Float(8.0)], [2, 2])

        print("Matrix 1:\n\(m1)")
        print("Matrix 2:\n\(m2)")
        print("Matrix multiply (m1 @ m2):\n\(matmul(m1, m2))")
        print("Transpose of m1:\n\(m1.T)")
        print()

        // MARK: - 5. Reshaping
        print("5. Reshaping")
        print("------------")

        let original = MLXArray([Float(1), Float(2), Float(3), Float(4), Float(5), Float(6)])
        print("Original (6,): \(original)")

        let reshaped = original.reshaped([2, 3])
        print("Reshaped to (2, 3):\n\(reshaped)")

        let reshaped2 = original.reshaped([3, 2])
        print("Reshaped to (3, 2):\n\(reshaped2)")
        print()

        // MARK: - 6. Lazy Evaluation
        print("6. Lazy Evaluation (MLX's superpower!)")
        print("---------------------------------------")
        print("MLX doesn't compute results immediately.")
        print("It builds a computation graph and evaluates when needed.\n")

        let x = MLXArray([Float(1), Float(2), Float(3)])
        print("x: \(x)")
        let y = MLXArray([Float(4), Float(5), Float(6)])
        print("y: \(y)")
        let z = x + y  // Not computed yet!

        print("z = x + y (lazy, not computed)")
        print("Now evaluating z...")
        eval(z)  // Forces computation
        print("z after eval(): \(z)")
        print()

        // MARK: - 7. Practical Example: Dot Product
        print("7. Practical Example: Vector Dot Product")
        print("-----------------------------------------")

        let v1 = MLXArray([Float(1.0), Float(2.0), Float(3.0)])
        let v2 = MLXArray([Float(4.0), Float(5.0), Float(6.0)])

        // Manual dot product: sum of element-wise multiplication
        let dotProduct = sum(v1 * v2)

        print("v1: \(v1)")
        print("v2: \(v2)")
        print("Dot product (v1 · v2): \(dotProduct)")

        let result = v1[0]*v2[0] + v1[1]*v2[1] + v1[2]*v2[2]
        print("Expected: \(v1[0].item(Float.self))*\(v2[0].item(Float.self)) + \(v1[1].item(Float.self))*\(v2[1].item(Float.self)) + \(v1[2].item(Float.self))*\(v2[2].item(Float.self)) = \(result.item(Float.self))")
        print()

        // MARK: - 8. Aggregation Operations
        print("8. Aggregation Operations")
        print("-------------------------")

        let data = MLXArray([Float(1), Float(2), Float(3), Float(4), Float(5), Float(6)], [2, 3])
        print("Data:\n\(data)")
        print("Sum of all elements: \(sum(data))")
        print("Mean: \(mean(data))")
        print("Max: \(max(data))")
        print("Sum along axis 0 (columns): \(sum(data, axis: 0))")
        print("Sum along axis 1 (rows): \(sum(data, axis: 1))")
        print()

        print("=== Tutorial Complete! ===")
    }
}
