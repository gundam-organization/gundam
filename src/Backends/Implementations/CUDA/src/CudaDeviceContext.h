#ifndef GUNDAM_CUDA_DEVICE_CONTEXT_H
#define GUNDAM_CUDA_DEVICE_CONTEXT_H

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace Backends {
  struct CudaWeightModel;
  struct EngineView;
  struct PropagationView;
  struct PropagationInputs;
  struct EventState;
  struct LikelihoodView;
  struct BackendTimingSummary;
  struct BackendResourceUsage;
  struct BackendDeviceView;

  // Private runtime boundary, compiled by nvcc without ROOT headers.
  class CudaDeviceContext {
  public:
    explicit CudaDeviceContext(int deviceIndex_);
    ~CudaDeviceContext();
    CudaDeviceContext(const CudaDeviceContext&) = delete;
    CudaDeviceContext& operator=(const CudaDeviceContext&) = delete;

    [[nodiscard]] const std::string& getDeviceName() const;
    void build(const CudaWeightModel& model_, const PropagationView& original_, const LikelihoodView& likelihood_, unsigned int likelihoodBlockSize_, int eventWeightMode_ = 0, double eventWeightSparseFraction_ = 0.25);
    void propagate(const PropagationInputs& inputs_, bool recomputeResponses_, bool reusePrediction_, BackendTimingSummary& timing_);
    double readLikelihood();
    void updateDataHistograms(const LikelihoodView& likelihood_);
    [[nodiscard]] bool hasGradientBuffers() const;
    void prepareGradient(const EngineView& view_);
    std::vector<double> readGradient(const EngineView& view_, const std::vector<double>& producerSlopes_, BackendTimingSummary& timing_);
    void readWeights(std::vector<double>& weights_);
    void readHistograms(std::vector<double>& sums_, std::vector<double>& sumSquares_,
                        std::vector<double>& outsideSums_, std::vector<double>& outsideSquares_);
    std::size_t readEventState(EventState& state_);
    void invalidate();
    [[nodiscard]] BackendDeviceView getDeviceView();
    [[nodiscard]] BackendResourceUsage getResourceUsage() const;

  private:
    void propagateImpl(const PropagationInputs& inputs_, bool recomputeResponses_, bool reusePrediction_,
                       BackendTimingSummary& timing_, bool factorBins_);
    struct Impl;
    std::unique_ptr<Impl> _impl_{};
  };
}

#endif // GUNDAM_CUDA_DEVICE_CONTEXT_H
