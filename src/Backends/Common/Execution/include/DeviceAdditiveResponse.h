#ifndef GUNDAM_DEVICE_ADDITIVE_RESPONSE_H
#define GUNDAM_DEVICE_ADDITIVE_RESPONSE_H

#include "AdditiveResponseSource.h"
#include "DevicePropagationTypes.h"
#include "EngineView.h"

namespace GenericToolbox { class ParallelWorker; }

namespace Backends {
  // Source moments follow the ordinary and outside bins. The final histogram
  // is gathered by destination, while its pullback is gathered by source.
  struct DeviceAdditiveResponse {
    static int momentCount(const PropagationView& model_, std::size_t sourceOffset_);
    static int momentBin(const EventView& event_, int sourceOffset_) {
      return event_.additiveResponseSource < 0 ? event_.globalBinIndex : sourceOffset_ + event_.additiveResponseSource;
    }

    void build(const PropagationView& model_, int sourceOffset_);
    [[nodiscard]] bool empty() const { return edges.empty(); }
    bool updateCoefficients(const std::vector<double>& parameters_, GenericToolbox::ParallelWorker* workers_ = nullptr);
    void validateGradient() const;
    void accumulateGradient(const std::vector<double>& adjoints_, std::vector<double>& gradient_);

    std::vector<DeviceIndex> sourceOffsets, destinationOffsets, destinationEdges;
    std::vector<DeviceAdditiveEdge> edges;
    std::vector<double> coefficients;

  private:
    const PropagationView* _model_{nullptr};
    std::vector<double> _parameters_, _gradientParameters_, _responses_, _slopes_;
    std::vector<std::size_t> _curveOffsets_;
    AdditiveResponseMigration _migration_;
  };
}
#endif
