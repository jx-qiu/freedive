// swift-tools-version: 5.10
import PackageDescription

let package = Package(
    name: "Skydive",
    platforms: [.macOS(.v14)],
    targets: [
        .executableTarget(name: "SkydiveClient", path: "Client"),
        .testTarget(name: "SkydiveTests", dependencies: ["SkydiveClient"], path: "Tests"),
    ]
)
