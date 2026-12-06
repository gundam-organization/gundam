kernel void additive_destinations(
    device const Backends::DeviceIndex* offsets [[buffer(0)]],
    device const Backends::DeviceIndex* indices [[buffer(1)]],
    device const Backends::DeviceAdditiveEdge* edges [[buffer(2)]],
    device const Backends::ObservableScalar* coefficients [[buffer(3)]],
    device const Backends::ObservableScalar* sums [[buffer(4)]],
    device const Backends::ObservableScalar* squares [[buffer(5)]],
    device Backends::ObservableScalar* prediction [[buffer(6)]],
    device Backends::ObservableScalar* predictionSquares [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
  Backends::AdditiveSemantics::gatherDestination(i, offsets, indices, edges, coefficients, sums, squares,
                                                prediction, predictionSquares);
}

kernel void additive_pullback(
    device const Backends::DeviceIndex* offsets [[buffer(0)]],
    device const Backends::DeviceAdditiveEdge* edges [[buffer(1)]],
    device const Backends::ObservableScalar* coefficients [[buffer(2)]],
    device const Backends::ObservableScalar* sums [[buffer(3)]],
    device const Backends::ObservableScalar* squares [[buffer(4)]],
    device const Backends::GradientSemantics::DialEvaluation<Backends::ObservableScalar>* scales [[buffer(5)]],
    device Backends::GradientSemantics::DialEvaluation<Backends::ObservableScalar>* sourceScales [[buffer(6)]],
    device Backends::ObservableScalar* adjoints [[buffer(7)]],
    uint i [[thread_position_in_grid]]) {
  Backends::AdditiveSemantics::pullbackSource(i, offsets, edges, coefficients, sums, squares, scales,
                                            sourceScales, adjoints);
}
