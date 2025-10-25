// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "XORNetwork",
    platforms: [
        .macOS(.v14)
    ],
    dependencies: [
        .package(url: "https://github.com/ml-explore/mlx-swift", from: "0.29.1")
    ],
    targets: [
        .executableTarget(
            name: "XORNetwork",
            dependencies: [
                .product(name: "MLX", package: "mlx-swift"),
                .product(name: "MLXNN", package: "mlx-swift")
            ]
        ),
    ]
)
