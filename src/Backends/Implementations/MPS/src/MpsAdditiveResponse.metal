kernel void additive_destinations(
    device const Backends::DeviceIndex* offsets [[buffer(0)]],
    device const Backends::DeviceIndex* indices [[buffer(1)]],
    device const Backends::DeviceAdditiveEdge* edges [[buffer(2)]],
    device const Backends::ObservableScalar* coefficients [[buffer(3)]],
    device const Backends::ObservableScalar* sums [[buffer(4)]],
    device const Backends::ObservableScalar* squares [[buffer(5)]],
    device Backends::ObservableScalar* prediction [[buffer(6)]],
    device Backends::ObservableScalar* predictionSquares [[buffer(7)]],
    uint bin [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]]) {
  using Backends::ObservableScalar;
  const auto moments = Backends::AdditiveSemantics::gatherDestination(
      bin, lane, width, offsets, indices, edges, coefficients, sums, squares);
  auto sum = moments.sum, square = moments.square;
  for( uint stride = width / 2; stride; stride /= 2 ){
    const ObservableScalar otherSum(simd_shuffle_down(sum.high, stride), simd_shuffle_down(sum.low, stride));
    const ObservableScalar otherSquare(simd_shuffle_down(square.high, stride), simd_shuffle_down(square.low, stride));
    if( lane + stride < width ){ sum += otherSum; square += otherSquare; }
  }
  if( lane == 0 ){
    prediction[bin] = sums[bin] + sum;
    predictionSquares[bin] = squares[bin] + square;
  }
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
