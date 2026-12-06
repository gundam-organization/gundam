#ifndef GUNDAM_ADDITIVE_RESPONSE_SOURCE_H
#define GUNDAM_ADDITIVE_RESPONSE_SOURCE_H

#include <memory>
#include <vector>

class DialBase;

// Immutable once bound. Both propagation engines share the curve payloads.
struct AdditiveResponseSource {
  struct Curve {
    int parameterIndex;
    int destination;
    std::shared_ptr<const DialBase> dial;
  };
  int origin{-1};
  std::vector<Curve> curves;
  std::vector<int> destinations;
  std::vector<int> parameterIndices;
};

struct AdditiveResponseMigration {
  static constexpr double epsilon{1e-4};
  double Y{1.};
  double sumU{1.};
  std::vector<double> sumRByParameter;
  std::vector<double> diagonalRByParameter;
  std::vector<double> uByDestination;

  void evaluate(const AdditiveResponseSource& source_, const std::vector<double>& responses_,
                std::size_t parameterCount_);
};

#endif
