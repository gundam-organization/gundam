#include "CudaDeviceContext.h"
#include "CudaWeightModel.h"
#include "CudaDialPrograms.h"
#include "CudaBinning.h"
#include "LikelihoodModel.h"
#include "CudaGradientModel.h"
#include "CudaMigrationGradient.h"
#include "Semantics/BackendDeviceGradient.h"
#include "Semantics/BackendLikelihood.h"
#include "BackendTypes.h"
#include "PropagationInputs.h"
#include "EventStateCache.h"
#include "DeviceAdditiveResponse.h"
#include "GundamGlobals.h"
#include "Semantics/BackendAdditiveResponse.h"
#include "Semantics/BackendVariableResponse.h"

#include "GenericToolbox.Thread.h"

#include <cuda_runtime.h>
#include <thrust/sort.h>
#include <thrust/scan.h>
#include <thrust/system/cuda/execution_policy.h>

#include "Semantics/BackendDialSemanticsCore.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <climits>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace {
  constexpr unsigned int blockSize = Backends::cudaResponseBlockSize;
  constexpr unsigned int additiveWarpSize = 32;
  constexpr unsigned int additiveWarpsPerBlock = blockSize / additiveWarpSize;
  static_assert(blockSize % additiveWarpSize == 0);
  constexpr int invalidBinFactorization = 2;

  void checkCuda(cudaError_t status_, const char* operation_) {
    if( status_ != cudaSuccess ){
      throw std::runtime_error(std::string("CudaBackend: ") + operation_ + ": " + cudaGetErrorString(status_));
    }
  }

  class DeviceScope {
  public:
    explicit DeviceScope(int deviceIndex_) {
      checkCuda(cudaGetDevice(&_previousDevice_), "cudaGetDevice");
      checkCuda(cudaSetDevice(deviceIndex_), "cudaSetDevice");
    }
    ~DeviceScope() { cudaSetDevice(_previousDevice_); }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
  private:
    int _previousDevice_{0};
  };

  // Buffers are destroyed while their owning context's DeviceScope is active.
  template<typename T> struct DeviceBuffer {
    T* data{nullptr};
    std::size_t size{0};
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if( data ){ cudaFree(data); } }
    void allocate(std::size_t size_) {
      if( size_ > std::numeric_limits<std::size_t>::max() / sizeof(T) ){
        throw std::runtime_error("CudaBackend: buffer size overflow.");
      }
      size = size_;
      if( size ){ checkCuda(cudaMalloc(reinterpret_cast<void**>(&data), size * sizeof(T)), "cudaMalloc"); }
    }
    // Scratch/unpublished buffers: growing discards contents after synchronizing
    // their previous use. Callers write the complete active range afterward.
    void ensureCapacity(std::size_t size_) {
      if( size_ <= size ){ return; }
      DeviceBuffer replacement;
      replacement.allocate(size_);
      std::swap(data, replacement.data);
      std::swap(size, replacement.size);
    }
    void upload(const std::vector<T>& values_, cudaStream_t stream_) {
      allocate(values_.size());
      if( size ){ checkCuda(cudaMemcpyAsync(data, values_.data(), size * sizeof(T), cudaMemcpyHostToDevice, stream_), "model upload"); }
    }
    void read(std::vector<T>& values_, cudaStream_t stream_) const {
      values_.resize(size);
      if( size ){ checkCuda(cudaMemcpyAsync(values_.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost, stream_), "device readback"); }
    }
  };

  template<typename... Buffers>
  std::size_t allocatedBufferBytes(const Buffers&... buffers_) {
    return (std::size_t(0) + ... + (buffers_.size * sizeof(*buffers_.data)));
  }

  struct GradientBuffers {
    Backends::GradientWork<double> work{};
    bool resultValid{false};
    std::vector<double> resultParameters, resultProducerSlopes, result;
    DeviceBuffer<Backends::BackendDialDescriptor> dials;
    DeviceBuffer<Backends::BackendDialInputDescriptor> inputs, edges;
    DeviceBuffer<Backends::CudaGradientDirection> directions;
    DeviceBuffer<Backends::CudaFormulaProgram> formulas;
    DeviceBuffer<Backends::FormulaInstruction> instructions;
    DeviceBuffer<Backends::FormulaInput> formulaInputs;
    DeviceBuffer<Backends::CompositeProgram> composites;
    DeviceBuffer<Backends::CompositeInstruction> nodes;
    DeviceBuffer<Backends::BackendTableTerm> terms;
    DeviceBuffer<Backends::ExternalWeightBlockDescriptor> blocks;
    DeviceBuffer<Backends::CudaGradient::Dual> scratch;
    DeviceBuffer<double> constants, producerSlopes;
    DeviceBuffer<Backends::DeviceIndex> inputOffsets, eventOffsets;
    Backends::CudaGradient::View view(const double* payloads_) const {
      return {dials.data,inputs.data,payloads_,formulas.data,instructions.data,constants.data,
        formulaInputs.data,composites.data,nodes.data,edges.data,terms.data,blocks.data};
    }
    DeviceBuffer<Backends::GradientEvent<double>> events;
    DeviceBuffer<Backends::EventView> originalEvents;
    DeviceBuffer<Backends::BackendVariableResponseDescriptor> targets;
    DeviceBuffer<std::uint32_t> variableDials;
    DeviceBuffer<Backends::LikelihoodBin<double>> bins;
    DeviceBuffer<double> contributions, total;
    DeviceBuffer<Backends::GradientSemantics::DialEvaluation<double>> responses, scales;
    DeviceBuffer<Backends::DeviceIndex> indices, offsets, occurrences;
  };

  struct WeightBuffers {
    std::unique_ptr<GradientBuffers> gradient;
    Backends::DeviceAdditiveResponse additive;
    GenericToolbox::ParallelWorker additiveWorkers;
    DeviceBuffer<Backends::DeviceAdditiveEdge> additiveEdges;
    DeviceBuffer<Backends::DeviceIndex> additiveSourceOffsets, additiveDestinationOffsets, additiveDestinationEdges;
    DeviceBuffer<double> additiveCoefficients, additiveSums, additiveSquares, additiveAdjoints;
    DeviceBuffer<Backends::GradientSemantics::DialEvaluation<double>> additiveScales;
    DeviceBuffer<Backends::LikelihoodBin<double>> likelihoodBins;
    DeviceBuffer<double> likelihoodPartials, likelihoodTotal;
    unsigned int likelihoodBlockSize{256};
    DeviceBuffer<Backends::BackendEventWeightDescriptor> events;
    DeviceBuffer<Backends::BackendDialDescriptor> dials, compactDialPolicies;
    DeviceBuffer<std::uint32_t> compactDialFields;
    std::size_t dialCount{0};
    Backends::CudaEventUpdateIndex eventUpdateIndex;
    Backends::CudaEventSelectionCache eventSelectionCache;
    DeviceBuffer<std::uint32_t> selectedEventGroups;
    int eventWeightMode{0};
    double eventWeightSparseFraction{0.25};
    DeviceBuffer<Backends::BackendDialInputDescriptor> inputs;
    DeviceBuffer<double> payloads, parameters, responses, previousInputs, previousSecondInputs, weights, sums, sumSquares;
    DeviceBuffer<double> fullWeights, residualSums, residualSquares;
    DeviceBuffer<std::uint32_t> binFactors, binFactorOffsets, factoredDialMask;
    Backends::BinFactorDependencies binFactorDependencies;
    bool predictionFactored{false}, fullWeightsValid{false};
    DeviceBuffer<std::uint32_t> dialIndices, parameterDialIndices;
    DeviceBuffer<Backends::CudaResponseUpdate> responseUpdates, externalResponseUpdates;
    DeviceBuffer<Backends::BackendTableTerm> tableTerms;
    DeviceBuffer<Backends::ExternalWeightBlockDescriptor> externalBlocks;
    DeviceBuffer<double> externalWeights;
    DeviceBuffer<Backends::CudaFormulaProgram> formulaPrograms;
    DeviceBuffer<Backends::FormulaInstruction> formulaInstructions;
    DeviceBuffer<double> formulaConstants, programScratch;
    DeviceBuffer<Backends::FormulaInput> formulaInputs;
    DeviceBuffer<Backends::NativeCompositeTemplate> compositePrograms;
    DeviceBuffer<Backends::NativeCompositeInstance> compositeInstances;
    DeviceBuffer<Backends::DeviceCompositeOutputRange> compositeOutputRanges;
    DeviceBuffer<Backends::DeviceCompositeOutput> compositeOutputs;
    DeviceBuffer<std::size_t> compositeNodeData;
    DeviceBuffer<Backends::CompositeInstruction> compositeInstructions;
    DeviceBuffer<Backends::BackendDialInputDescriptor> compositeInputs;
    DeviceBuffer<std::size_t> programScratchOffsets;
    Backends::CudaProgramView programView() const {
      return {formulaPrograms.data, formulaInstructions.data, formulaConstants.data, formulaInputs.data,
              compositePrograms.data, compositeInstructions.data, compositeInputs.data, inputs.data,
              payloads.data, programScratchOffsets.data, programScratch.data, compositeInstances.data, compositeNodeData.data,
              compositeOutputRanges.data, compositeOutputs.data};
    }
    std::vector<Backends::CudaExternalGroup> externalGroups{};
    std::vector<std::uint64_t> externalGenerations{}, currentExternalGenerations{};
    Backends::CudaResponseUpdatePlan externalUpdatePlan{};
    std::size_t externalDialCount{0};
    std::vector<std::size_t> parameterDialOffsets{};
    std::vector<std::uint32_t> programDispatchIndices{};
    std::vector<Backends::CudaSurfaceGroup> surfaceGroups{};
    std::vector<Backends::CudaMultiInputGroup> multiInputGroups{};
    std::size_t surfaceOffset{0};
    std::vector<double> previousParameters{};
    Backends::CudaResponseUpdatePlan updatePlan{};
    DeviceBuffer<std::size_t> binOffsets, binEvents;
    DeviceBuffer<int> error;
    DeviceBuffer<Backends::EventView> stateEvents;
    DeviceBuffer<Backends::CudaBinningSample> samples;
    DeviceBuffer<Backends::BinningBin> bins;
    DeviceBuffer<Backends::BinningInterval> intervals;
    DeviceBuffer<Backends::CudaBinningNode> binningNodes;
    DeviceBuffer<Backends::CudaBinningBound> binningBounds;
    DeviceBuffer<Backends::BackendVariableResponseDescriptor> variableResponses;
    DeviceBuffer<std::uint32_t> variableDialIndices;
    DeviceBuffer<double> variables, nextVariables, hostVariables;
    DeviceBuffer<std::uint8_t> hostEdits;
    DeviceBuffer<int> stateBins, nextStateBins, histogramKeys, changedSamples;
    DeviceBuffer<unsigned long long> stateCounters;
    std::size_t cachedContributionCount{0};
    std::vector<std::uint8_t> hostEditFlags{}, changedSampleFlags{};
    std::vector<int> sampleChanges{};
    Backends::EventStateCache stateCache{};
    // EventStateCache borrows the original model owned by CudaBackend.
    const Backends::PropagationView* originalModel{nullptr};
    DeviceBuffer<std::size_t> contributionCounts, contributionOffsets, nextContributionOffsets;
    DeviceBuffer<Backends::CudaBinningResult> binningResults;
    DeviceBuffer<Backends::CudaBinContribution> contributions, nextContributions, sortedContributions;
    std::size_t contributionCount{0}, histogramBins{0};
    bool hasSmoothedBinning{false};
    bool hasEventState{false};
    bool onlyFastPrograms{false};
    bool cachePrimed{false};
    bool hasReweightCap{false};
    bool interleavedEventDials{false};
    double maxReweight{0};
  };

  unsigned int gridSize(std::size_t size_) {
    return static_cast<unsigned int>(std::min<std::size_t>((size_ - 1) / blockSize + 1, 65535));
  }

  template<bool surfaces_, int programMode_, typename DialView>
  __device__ void evaluateResponse(std::size_t i, DialView dials_,
                                  const Backends::BackendDialInputDescriptor* inputs_, const double* payloads_,
                                  const double* parameters_, double* responses_, double* previousInputs_,
                                  bool reuse_, int* error_, double* previousSecondInputs_, std::size_t surfaceOffset_, Backends::CudaProgramView programs_) {
    using namespace Backends;
    const auto& dial = dials_[i];
    // External/table dials are evaluated by their generation-dependent kernel.
    if( dial.type == BackendDialType::ExternalWeight or dial.type == BackendDialType::Tabulated
        or dial.type == BackendDialType::Kriged ){ return; }
    if constexpr( programMode_ == 1 ){
      if( dial.type == BackendDialType::Composite and programs_.compositeOutputRanges != nullptr ){
        const auto range = programs_.compositeOutputRanges[i];
        if( range.first != DeviceIndex(-1) ){
          if( range.count == 0 ){ return; }
          auto* scratch = programs_.scratch + programs_.scratchOffsets[i];
          const bool valid = evaluateCudaCompositeNodes(programs_, dial, parameters_, scratch);
          for( DeviceIndex j = 0; j < range.count; ++j ){
            const auto output = programs_.compositeOutputs[range.first + j];
            const double response = valid ? Semantics::clampDialResponse(dials_[output.dial], scratch[output.slot]) : NAN;
            if( not ::isfinite(response) ){ atomicExch(error_, 1); }
            responses_[output.dial] = ::isfinite(response) ? response : 0.;
          }
          return;
        }
      }
    }
    if constexpr( programMode_ != 0 ){
      if( dial.type == BackendDialType::Formula or dial.type == BackendDialType::Composite ){
        const double response = [&](){
          if constexpr( programMode_ == 2 ){ return evaluateCudaFastProgram(programs_, dial, parameters_); }
          else{ return evaluateCudaProgram(programs_, dial, i, parameters_); }
        }();
        if( not ::isfinite(response) ){ atomicExch(error_, 1); }
        responses_[i] = ::isfinite(response) ? response : 0.;
        return;
      }
    }
    double input = 0.;
    if( dial.type != BackendDialType::Shift ){
      const auto& descriptor = inputs_[dial.firstInput];
      input = Semantics::transformDialInput(descriptor, parameters_[descriptor.parameterIndex]);
    }
    if constexpr( surfaces_ ){
      if( i >= surfaceOffset_ ){
        const auto& second = inputs_[dial.firstInput + 1];
        const double y = Semantics::transformDialInput(second, parameters_[second.parameterIndex]);
        if( not ::isfinite(input) or not ::isfinite(y) ){
          responses_[i] = 0.; atomicExch(error_, 1); return;
        }
        const auto slot = i - surfaceOffset_;
        if( reuse_ and previousInputs_[i] == input and previousSecondInputs_[slot] == y ){ return; }
        const double response = Semantics::clampDialResponse(dial, GundamDeviceMath::EvaluateSurface(
            input, y, payloads_ + dial.payloadOffset, dial.type == BackendDialType::Bicubic, dial.allowExtrapolation));
        if( not ::isfinite(response) ){ atomicExch(error_, 1); }
        responses_[i] = ::isfinite(response) ? response : 0.;
        previousInputs_[i] = input;
        previousSecondInputs_[slot] = y;
        return;
      }
    }
    if( not ::isfinite(input) ){ responses_[i] = 0.; atomicExch(error_, 1); return; }
    if( reuse_ and previousInputs_[i] == input ){ return; }
    const double* payload = dial.payloadSize == 0 ? nullptr : payloads_ + dial.payloadOffset;
    // These interpolation routines select a uniform segment through an int.
    if( dial.type == BackendDialType::CompactSpline or dial.type == BackendDialType::MonotonicSpline
        or dial.type == BackendDialType::UniformSpline ){
      const auto knots = dial.type == BackendDialType::UniformSpline ? (dial.payloadSize - 2) / 2 : dial.payloadSize - 2;
      const double x = dial.allowExtrapolation ? input
          : Semantics::clampValue(input, payload[0], payload[0] + payload[1] * double(knots - 1));
      const double position = (x - payload[0]) / payload[1];
      // UniformSpline also forms 2*ix+7 before clamping the segment index.
      const double limit = dial.type == BackendDialType::UniformSpline ? 1073741800. : 2147483000.;
      if( not ::isfinite(position) or ::fabs(position) > limit ){
        responses_[i] = 0.; atomicExch(error_, 1); return;
      }
    }
    const double response = Semantics::evalDialResponseFromInput(dial, input, payload);
    if( not ::isfinite(response) ){ atomicExch(error_, 1); }
    responses_[i] = ::isfinite(response) ? response : 0.;
    previousInputs_[i] = input;
  }

  template<bool surfaces_, int programMode_, typename DialView>
  __global__ void evaluateResponses(DialView dials_, std::size_t count_,
                                    const Backends::BackendDialInputDescriptor* inputs_, const double* payloads_,
                                    const double* parameters_, double* responses_, double* previousInputs_,
                                    bool reuse_, int* error_, double* previousSecondInputs_, std::size_t surfaceOffset_, Backends::CudaProgramView programs_) {
    for( std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count_; i += std::size_t(blockDim.x) * gridDim.x ){
      evaluateResponse<surfaces_, programMode_>(i, dials_, inputs_, payloads_, parameters_, responses_, previousInputs_, reuse_, error_,
                                  previousSecondInputs_, surfaceOffset_, programs_);
    }
  }

  template<bool surfaces_, int programMode_, typename DialView>
  __global__ void evaluateSelectedResponses(const Backends::CudaResponseUpdate* updates_,
      std::size_t rangeCount_, std::size_t blockCount_, const std::uint32_t* indices_,
      DialView dials_, const Backends::BackendDialInputDescriptor* inputs_,
      const double* payloads_, const double* parameters_, double* responses_, double* previousInputs_, int* error_,
      double* previousSecondInputs_, std::size_t surfaceOffset_, Backends::CudaProgramView programs_) {
    __shared__ std::size_t first, end;
    __shared__ bool direct;
    for( std::size_t block = blockIdx.x; block < blockCount_; block += gridDim.x ){
      if( threadIdx.x == 0 ){
        // One binary search per block, rather than per dial/thread.
        std::size_t low = 0, high = rangeCount_;
        while( low + 1 < high ){
          const auto mid = low + (high - low) / 2;
          if( updates_[mid].firstBlock <= block ){ low = mid; }
          else{ high = mid; }
        }
        const auto range = updates_[low];
        if constexpr( programMode_ != 0 ){ direct = range.direct; }
        first = range.firstDial + (block - range.firstBlock) * blockSize;
        end = range.endDial;
      }
      __syncthreads();
      const auto index = first + threadIdx.x;
      if( index < end ){
        std::size_t dial;
        if constexpr( programMode_ != 0 ){ dial = direct ? index : indices_[index]; }
        else{ dial = indices_[index]; }
        evaluateResponse<surfaces_, programMode_>(dial, dials_, inputs_, payloads_, parameters_, responses_, previousInputs_, true, error_,
                                    previousSecondInputs_, surfaceOffset_, programs_);
      }
      __syncthreads(); // Shared bounds must survive until every thread finished.
    }
  }

  __global__ void evaluateExternalResponses(const Backends::CudaResponseUpdate* updates_,
      std::size_t rangeCount_, std::size_t blockCount_, const std::uint32_t* indices_,
      const Backends::BackendDialDescriptor* dials_, const Backends::ExternalWeightBlockDescriptor* blocks_,
      const Backends::BackendTableTerm* terms_, const double* values_, double* responses_, int* error_) {
    __shared__ std::size_t first, end;
    for( std::size_t block = blockIdx.x; block < blockCount_; block += gridDim.x ){
      if( threadIdx.x == 0 ){
        std::size_t low = 0, high = rangeCount_;
        while( low + 1 < high ){
          const auto mid = low + (high - low) / 2;
          if( updates_[mid].firstBlock <= block ){ low = mid; }
          else{ high = mid; }
        }
        const auto range = updates_[low];
        first = range.firstDial + (block - range.firstBlock) * blockSize;
        end = range.endDial;
      }
      __syncthreads();
      const auto index = first + threadIdx.x;
      if( index < end ){
        const auto slot = indices_[index];
        const auto& dial = dials_[slot];
        const auto* values = (dial.type == Backends::BackendDialType::ExternalWeight or dial.tableTermCount)
            ? values_ + blocks_[dial.externalBlockIndex].offset : nullptr;
        double response = 0.;
        if( dial.type == Backends::BackendDialType::ExternalWeight ){
          response = values[dial.externalWeightIndex];
        }
        else{
          // Preserve the native table term order, including signed/repeated terms.
          for( std::size_t j = 0; j < dial.tableTermCount; ++j ){
            const auto& term = terms_[dial.firstTableTerm + j];
            response += term.coefficient * values[term.index];
          }
        }
        response = Backends::Semantics::clampDialResponse(dial, response);
        if( not ::isfinite(response) ){ atomicExch(error_, 1); }
        responses_[slot] = ::isfinite(response) ? response : 0.;
      }
      __syncthreads();
    }
  }

  struct CachedResponses {
    const double* values;
    __host__ __device__ double operator()(std::size_t dial_) const { return values[dial_]; }
  };

  // All lanes participate, including threads with no events. Keep diagnostic
  // counters off the inner bin-search loop and aggregate before global atomics.
  __device__ void addWarpCounter(unsigned long long* counter_, unsigned long long value_) {
    for( int offset = 16; offset; offset /= 2 ){
      value_ += __shfl_down_sync(0xffffffffu, value_, offset);
    }
    if( (threadIdx.x & 31) == 0 and value_ ){ atomicAdd(counter_, value_); }
  }

  __global__ void updateEventState(const Backends::EventView* events_, std::size_t count_,
      const Backends::CudaBinningSample* samples_, std::size_t sampleCount_,
      const Backends::BinningBin* bins_, const Backends::BinningInterval* intervals_,
      const Backends::CudaBinningNode* nodes_, const Backends::CudaBinningBound* bounds_,
      const Backends::BackendVariableResponseDescriptor* targets_, const std::uint32_t* indices_,
      const double* responses_, double* variables_, const double* hostValues_, const std::uint8_t* hostEdits_,
      int* stateBins_, int* keys_, std::size_t* eventSlots_, int* changedSamples_, unsigned long long* counters_,
      int sourceOffset_, int momentCount_, bool updateVariables_, bool force_, bool first_, int* error_) {
    using namespace Backends;
    unsigned long long candidates = 0, rebinned = 0, contributions = 0;
    for( std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count_; i += std::size_t(blockDim.x) * gridDim.x ){
      const auto& event = events_[i];
      const auto slot = event.resultIndex;
      int localBin = event.binIndex, globalBin = event.globalBinIndex;
      if( event.samplePosition < sampleCount_ ){
        const auto& sample = samples_[event.samplePosition];
        bool changed = false;
        if( sample.readHostVariables or force_ ){
          for( std::size_t j = event.firstVariable; j < event.firstVariable + event.variableCount; ++j ){
            if( hostEdits_[j] ){
              changed |= j - event.firstVariable < sample.variableCount and variables_[j] != hostValues_[j];
              variables_[j] = hostValues_[j];
            }
          }
        }
        if( updateVariables_ ){
          for( std::size_t j = event.firstVariableResponse; j < event.firstVariableResponse + event.variableResponseCount; ++j ){
            const auto& target = targets_[j];
            const double value = Semantics::evalVariableResponse(target, indices_, CachedResponses{responses_});
            if( not ::isfinite(value) ){ atomicExch(error_, 1); }
            changed |= target.variableIndex - event.firstVariable < sample.variableCount
                and variables_[target.variableIndex] != value;
            variables_[target.variableIndex] = value;
          }
        }
        if( sample.isDynamic or sample.isSmoothed ){
          localBin = stateBins_[slot];
          if( first_ or force_ or changed or sample.readHostVariables ){
            const double* values = event.variableCount ? variables_ + event.firstVariable : nullptr;
            localBin = Semantics::findCudaBin(sample, bins_, intervals_, values,
                candidates, nodes_, bounds_);
            atomicExch(changedSamples_ + event.samplePosition, 1);
            ++rebinned;
          }
          globalBin = localBin < 0 ? -1 : sample.binOffset + localBin;
          if( localBin >= 0 and not sample.isSmoothed ){ ++contributions; }
        }
      }
      stateBins_[slot] = localBin;
      // Reinitialize in original event order before the stable sort. This keeps
      // each histogram's reduction deterministic, independently of result slots.
      if( keys_ ){
        if( event.additiveResponseSource >= 0 ){ globalBin = sourceOffset_ + event.additiveResponseSource; }
        keys_[i] = globalBin < 0 ? momentCount_ : globalBin;
        eventSlots_[i] = slot;
      }
    }
    addWarpCounter(counters_, rebinned);
    addWarpCounter(counters_ + 1, candidates);
    addWarpCounter(counters_ + 2, contributions);
  }

  __global__ void findBinOffsets(const int* keys_, std::size_t count_, std::size_t* offsets_, std::size_t bins_) {
    for( std::size_t bin = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         bin <= bins_; bin += std::size_t(blockDim.x) * gridDim.x ){
      std::size_t low = 0, high = count_;
      while( low < high ){
        const auto mid = low + (high - low) / 2;
        if( keys_[mid] < int(bin) ){ low = mid + 1; }
        else{ high = mid; }
      }
      offsets_[bin] = low;
    }
  }

  __global__ void countContributions(const Backends::EventView* events_, std::size_t count_,
      const Backends::CudaBinningSample* samples_, std::size_t sampleCount_, const Backends::BinningBin* bins_,
      const Backends::BinningInterval* intervals_, const Backends::CudaBinningNode* nodes_,
      const Backends::CudaBinningBound* bounds_, const double* variables_, const int* stateBins_,
      Backends::CudaBinningResult* results_, std::size_t* counts_, unsigned long long* counters_, int* error_) {
    unsigned long long contributions = 0;
    for( std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count_; i += std::size_t(blockDim.x) * gridDim.x ){
      const auto& event = events_[i];
      std::size_t count = event.globalBinIndex >= 0 ? 1 : 0;
      if( event.samplePosition < sampleCount_ ){
        const auto& sample = samples_[event.samplePosition];
        if( sample.isSmoothed ){
          const auto result = Backends::Semantics::analyzeCudaBinning(sample, bins_, intervals_,
              event.variableCount ? variables_ + event.firstVariable : nullptr, nodes_, bounds_);
          results_[i] = result;
          count = result.isValid ? result.count : 0;
          if( not result.isValid ){ atomicExch(error_, 1); }
          contributions += count;
        }
        else if( sample.isDynamic ){ count = stateBins_[event.resultIndex] >= 0 ? 1 : 0; }
      }
      counts_[i] = event.additiveResponseSource >= 0 ? 1 : count;
    }
    addWarpCounter(counters_ + 2, contributions);
  }

  __global__ void writeContributions(const Backends::EventView* events_, std::size_t count_,
      const Backends::CudaBinningSample* samples_, std::size_t sampleCount_, const Backends::BinningBin* bins_,
      const Backends::BinningInterval* intervals_, const Backends::CudaBinningNode* nodes_,
      const Backends::CudaBinningBound* bounds_, const double* variables_, const int* stateBins_,
      const Backends::CudaBinningResult* results_, const std::size_t* offsets_,
      Backends::CudaBinContribution* contributions_, int histogramBins_, int sourceOffset_, int* error_) {
    for( std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count_; i += std::size_t(blockDim.x) * gridDim.x ){
      const auto first = offsets_[i], count = offsets_[i + 1] - first;
      if( count == 0 ){ continue; }
      const auto& event = events_[i];
      if( event.additiveResponseSource >= 0 ){
        contributions_[first] = {event.resultIndex, sourceOffset_ + event.additiveResponseSource, 1.};
        continue;
      }
      int bin = event.globalBinIndex;
      if( event.samplePosition < sampleCount_ ){
        const auto& sample = samples_[event.samplePosition];
        if( sample.isSmoothed ){
          if( not Backends::Semantics::writeCudaBinning(sample, bins_, intervals_,
              event.variableCount ? variables_ + event.firstVariable : nullptr, results_[i], event.resultIndex,
              histogramBins_ + int(event.samplePosition), contributions_ + first, count, nodes_, bounds_) ){ atomicExch(error_, 1); }
          continue;
        }
        if( sample.isDynamic ){ bin = sample.binOffset + stateBins_[event.resultIndex]; }
      }
      contributions_[first] = {event.resultIndex, bin, 1.};
    }
  }

  __global__ void gatherAdditiveDestinations(Backends::DeviceIndex count_,
      const Backends::DeviceIndex* offsets_, const Backends::DeviceIndex* indices_,
      const Backends::DeviceAdditiveEdge* edges_, const double* coefficients_,
      const double* sums_, const double* squares_, double* prediction_, double* predictionSquares_) {
    const auto bin = blockIdx.x * additiveWarpsPerBlock + threadIdx.x / additiveWarpSize;
    if( bin >= count_ ){ return; } // The entire warp takes this branch.
    const auto lane = threadIdx.x % additiveWarpSize;
    auto moments = Backends::AdditiveSemantics::gatherDestination(
        bin, lane, additiveWarpSize, offsets_, indices_, edges_, coefficients_, sums_, squares_);
    for( unsigned int offset = additiveWarpSize / 2; offset; offset /= 2 ){
      moments.sum += __shfl_down_sync(0xffffffffu, moments.sum, offset);
      moments.square += __shfl_down_sync(0xffffffffu, moments.square, offset);
    }
    if( lane == 0 ){
      prediction_[bin] = sums_[bin] + moments.sum;
      predictionSquares_[bin] = squares_[bin] + moments.square;
    }
  }

  __global__ void pullbackAdditiveSources(Backends::DeviceIndex count_,
      const Backends::DeviceIndex* offsets_, const Backends::DeviceAdditiveEdge* edges_,
      const double* coefficients_, const double* sums_, const double* squares_,
      const Backends::GradientSemantics::DialEvaluation<double>* scales_,
      Backends::GradientSemantics::DialEvaluation<double>* sourceScales_, double* adjoints_) {
    const auto source = Backends::DeviceIndex(blockIdx.x * blockDim.x + threadIdx.x);
    if( source < count_ ){
      Backends::AdditiveSemantics::pullbackSource(source, offsets_, edges_, coefficients_, sums_, squares_,
                                                scales_, sourceScales_, adjoints_);
    }
  }

  struct ContributionLess {
    __host__ __device__ bool operator()(const Backends::CudaBinContribution& first_, const Backends::CudaBinContribution& second_) const {
      return first_.bin < second_.bin;
    }
  };

  __global__ void findContributionOffsets(const Backends::CudaBinContribution* contributions_, std::size_t count_,
      std::size_t* offsets_, std::size_t bins_) {
    for( std::size_t bin = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         bin <= bins_; bin += std::size_t(blockDim.x) * gridDim.x ){
      std::size_t low = 0, high = count_;
      while( low < high ){
        const auto mid = low + (high - low) / 2;
        if( contributions_[mid].bin < int(bin) ){ low = mid + 1; }
        else{ high = mid; }
      }
      offsets_[bin] = low;
    }
  }

  template<bool interleaved_, bool selected_, bool factored_>
  __global__ void reweightEvents(const Backends::BackendEventWeightDescriptor* events_, std::size_t count_,
                                 const std::uint32_t* indices_, const double* responses_, double* weights_,
                                 bool capped_, double cap_, int* error_,
                                 const std::uint32_t* groups_, std::size_t groupCount_, const std::uint32_t* factorMask_) {
    const auto workCount = selected_ ? groupCount_ * 32 : count_;
    for( std::size_t slot = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         slot < workCount; slot += std::size_t(blockDim.x) * gridDim.x ){
      const std::size_t i = selected_ ? std::size_t(groups_[slot / 32]) * 32 + slot % 32 : slot;
      if( i >= count_ ){ continue; }
      const auto& event = events_[i];
      double response = 1.;
      for( std::size_t j = 0; j < event.dialCount; ++j ){
        const auto dial = indices_[event.firstDial + j * (interleaved_ ? 32 : 1)];
        if constexpr( factored_ ){
          if( factorMask_[dial / 32] & (std::uint32_t(1) << (dial % 32)) ){ continue; }
        }
        response *= responses_[dial];
      }
      if( capped_ and response > cap_ ){ response = cap_; }
      weights_[i] = event.baseWeight * response;
      if( not ::isfinite(weights_[i]) ){ atomicMax(error_, factored_ ? invalidBinFactorization : 1); }
    }
  }

  template<bool factored_, bool interleaved_>
  void launchEventWeights(const WeightBuffers& b_, double* weights_, cudaStream_t stream_,
                          const std::uint32_t* groups_ = nullptr, std::size_t groupCount_ = 0) {
    if( groups_ ){
      if( groupCount_ == 0 ){ return; }
      reweightEvents<interleaved_, true, factored_><<<gridSize(groupCount_ * 32), blockSize, 0, stream_>>>(
          b_.events.data, b_.events.size, b_.dialIndices.data, b_.responses.data, weights_,
          b_.hasReweightCap, b_.maxReweight, b_.error.data, groups_, groupCount_, b_.factoredDialMask.data);
    }
    else if( b_.events.size ){
      reweightEvents<interleaved_, false, factored_><<<gridSize(b_.events.size), blockSize, 0, stream_>>>(
          b_.events.data, b_.events.size, b_.dialIndices.data, b_.responses.data, weights_,
          b_.hasReweightCap, b_.maxReweight, b_.error.data, nullptr, 0, b_.factoredDialMask.data);
    }
    checkCuda(cudaGetLastError(), "event weight kernel launch");
  }

  // The resident residual weights remain available for sparse updates even
  // after a caller requests the full event weights.
  const DeviceBuffer<double>& materializeWeights(WeightBuffers& b_, cudaStream_t stream_) {
    if( not b_.predictionFactored ){ return b_.weights; }
    if( not b_.fullWeightsValid and b_.events.size ){
      b_.fullWeights.ensureCapacity(b_.events.size);
      checkCuda(cudaMemsetAsync(b_.error.data, 0, sizeof(int), stream_), "reset event weight error");
      if( b_.interleavedEventDials ){ launchEventWeights<false, true>(b_, b_.fullWeights.data, stream_); }
      else{ launchEventWeights<false, false>(b_, b_.fullWeights.data, stream_); }
      int error = 0;
      checkCuda(cudaMemcpyAsync(&error, b_.error.data, sizeof(int), cudaMemcpyDeviceToHost, stream_), "event weight validation");
      checkCuda(cudaStreamSynchronize(stream_), "full event weights completion");
      if( error ){ throw std::runtime_error("CudaBackend: nonfinite event weight."); }
      b_.fullWeightsValid = true;
    }
    return b_.fullWeights;
  }

  __global__ void applyBinFactors(std::size_t count_, const std::uint32_t* offsets_, const std::uint32_t* dials_,
      const double* responses_, const double* residualSums_, const double* residualSquares_,
      double* sums_, double* squares_, int* error_) {
    for( std::size_t bin = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         bin < count_; bin += std::size_t(blockDim.x) * gridDim.x ){
      double factor = 1.;
      for( auto i = offsets_[bin]; i < offsets_[bin + 1]; ++i ){
        const double response = responses_[dials_[i]];
        const double product = factor * response;
        if( product == 0. and factor != 0. and response != 0. ){ atomicMax(error_, invalidBinFactorization); }
        factor = product;
      }
      const double sum = residualSums_[bin] * factor;
      const double square = (residualSquares_[bin] * factor) * factor;
      if( not ::isfinite(sum) or not ::isfinite(square) or (factor != 0. and square == 0. and sum != 0.) ){
        atomicMax(error_, invalidBinFactorization);
      }
      sums_[bin] = sum;
      squares_[bin] = square;
    }
  }

  __global__ void evaluateLikelihoodBins(const Backends::LikelihoodBin<double>* bins_, std::size_t count_,
      const double* sums_, const double* squares_, double* partials_) {
    __shared__ double values[256];
    const auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    double value = 0.;
    if( index < count_ ){
      const auto bin = bins_[index];
      if( !bin.ignored ){
        const double error = sqrt(squares_[bin.globalBin]);
        const double variance = bin.options.useNominalVariance ? bin.nominalVariance : error * error;
        value = Backends::LikelihoodSemantics::evaluate<Backends::LikelihoodSemantics::DoubleMath>(
            bin.data, sums_[bin.globalBin], variance, bin.options);
      }
    }
    values[threadIdx.x] = value;
    __syncthreads();
    for( unsigned stride = blockDim.x / 2; stride; stride /= 2 ){
      if( threadIdx.x < stride ){ values[threadIdx.x] += values[threadIdx.x + stride]; }
      __syncthreads();
    }
    if( threadIdx.x == 0 ){ partials_[blockIdx.x] = values[0]; }
  }
  __global__ void finishLikelihood(const double* partials_, std::size_t count_, double* total_) {
    __shared__ double values[256];
    double total = 0.;
    for( std::size_t i = threadIdx.x; i < count_; i += blockDim.x ){ total += partials_[i]; }
    values[threadIdx.x] = total;
    __syncthreads();
    for( unsigned stride = blockDim.x / 2; stride; stride /= 2 ){
      if( threadIdx.x < stride ){ values[threadIdx.x] += values[threadIdx.x + stride]; }
      __syncthreads();
    }
    if( threadIdx.x == 0 ){ *total_ = values[0]; }
  }

  template<bool fractional_>
  __global__ void reduceHistograms(const std::size_t* offsets_, const std::size_t* events_,
                                   std::size_t bins_, const double* weights_, double* sums_,
                                   double* squares_, int* error_, const Backends::CudaBinContribution* contributions_,
                                   int errorCode_) {
    __shared__ double sum[blockSize];
    __shared__ double square[blockSize];
    // No floating-point atomics: each bin has one deterministic reduction tree.
    for( std::size_t bin = blockIdx.x; bin < bins_; bin += gridDim.x ){
      double value = 0., valueSquared = 0.;
      for( std::size_t j = offsets_[bin] + threadIdx.x; j < offsets_[bin + 1]; j += blockDim.x ){
        double weight;
        if constexpr( fractional_ ){
          const auto& contribution = contributions_[j];
          weight = weights_[contribution.event] * contribution.fraction;
        }
        else{ weight = weights_[events_[j]]; }
        value += weight;
        valueSquared += weight * weight;
      }
      sum[threadIdx.x] = value;
      square[threadIdx.x] = valueSquared;
      __syncthreads();
      for( unsigned int stride = blockSize / 2; stride != 0; stride /= 2 ){
        if( threadIdx.x < stride ){
          sum[threadIdx.x] += sum[threadIdx.x + stride];
          square[threadIdx.x] += square[threadIdx.x + stride];
        }
        __syncthreads();
      }
      if( threadIdx.x == 0 ){
        sums_[bin] = sum[0];
        squares_[bin] = square[0];
        if( not ::isfinite(sum[0]) or not ::isfinite(square[0]) ){ atomicMax(error_, errorCode_); }
      }
      __syncthreads();
    }
  }
}

namespace {
  __global__ void gradientDials(Backends::CudaGradient::View view_, const Backends::CudaGradientDirection* directions_,
      const double* parameters_, const double* external_, const double* producerSlopes_,
      Backends::CudaGradient::Dual* scratch_, Backends::GradientSemantics::DialEvaluation<double>* out_, unsigned count_) {
    auto i = blockIdx.x*blockDim.x + threadIdx.x;
    if( i >= count_ ) return;
    auto d = directions_[i];
    auto value = Backends::CudaGradient::evaluate(view_,d.dial,d.input,parameters_,external_,
        d.external == UINT_MAX ? 0. : producerSlopes_[d.external],scratch_+d.scratch,scratch_+d.stack,d.outputSlot);
    out_[i] = {value.value,value.slope};
  }
  __global__ void gradientBins(const Backends::LikelihoodBin<double>* bins_, const double* sums_, const double* squares_,
      Backends::GradientSemantics::DialEvaluation<double>* out_, unsigned count_) {
    auto i = blockIdx.x*blockDim.x + threadIdx.x;
    if( i < count_ ) out_[i] = Backends::GradientSemantics::binScales<Backends::LikelihoodSemantics::DoubleMath>(bins_[i], sums_[i], squares_[i]);
  }
  __global__ void gradientEvents(const Backends::GradientEvent<double>* events_, Backends::GradientWork<double> work_,
      Backends::CudaGradient::EventGradientView view_,
      const Backends::GradientSemantics::DialEvaluation<double>* responses_,
      const Backends::GradientSemantics::DialEvaluation<double>* scales_, const double* weights_, double* out_) {
    auto i = blockIdx.x*blockDim.x + threadIdx.x;
    if( i < work_.events ) Backends::CudaGradient::eventGradient(i,view_,events_[i],work_,responses_,scales_,weights_,out_);
  }
  __global__ void gradientReduce(const Backends::DeviceIndex* offsets_, const Backends::DeviceIndex* occurrences_,
      const double* contributions_, double* out_) {
    __shared__ double values[128];
    double value = 0.;
    for( auto i = offsets_[blockIdx.x]+threadIdx.x; i < offsets_[blockIdx.x+1]; i += 128 ) value += contributions_[occurrences_[i]];
    values[threadIdx.x] = value;
    __syncthreads();
    for( unsigned stride = 64; stride; stride /= 2 ){
      if( threadIdx.x < stride ) values[threadIdx.x] += values[threadIdx.x+stride];
      __syncthreads();
    }
    if( threadIdx.x == 0 ) out_[blockIdx.x] = values[0];
  }
}

struct Backends::CudaDeviceContext::Impl {
  int deviceIndex{0};
  std::string deviceName{};
  cudaStream_t stream{nullptr};
  std::array<cudaEvent_t, 8> stages{};
  std::unique_ptr<WeightBuffers> buffers{};

  ~Impl() {
    int previousDevice = 0;
    if( cudaGetDevice(&previousDevice) != cudaSuccess or cudaSetDevice(deviceIndex) != cudaSuccess ){ return; }
    if( stream ){ cudaStreamSynchronize(stream); }
    buffers.reset();
    for( auto event : stages ){ if( event ){ cudaEventDestroy(event); } }
    if( stream ){ cudaStreamDestroy(stream); }
    cudaSetDevice(previousDevice);
  }
};

Backends::CudaDeviceContext::CudaDeviceContext(int deviceIndex_) : _impl_(std::make_unique<Impl>()) {
  int deviceCount = 0;
  checkCuda(cudaGetDeviceCount(&deviceCount), "cudaGetDeviceCount (run inside a GPU allocation)");
  if( deviceCount == 0 ){ throw std::runtime_error("CudaBackend: no CUDA device visible. Run inside a GPU allocation."); }
  if( deviceIndex_ < 0 or deviceIndex_ >= deviceCount ){
    throw std::runtime_error("CudaBackend: deviceIndex " + std::to_string(deviceIndex_)
                             + " is outside the visible device range [0, " + std::to_string(deviceCount) + ").");
  }
  _impl_->deviceIndex = deviceIndex_;
  DeviceScope scope(deviceIndex_);
  cudaDeviceProp properties{};
  checkCuda(cudaGetDeviceProperties(&properties, deviceIndex_), "cudaGetDeviceProperties");
  _impl_->deviceName = properties.name;
  checkCuda(cudaStreamCreateWithFlags(&_impl_->stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
  for( auto& event : _impl_->stages ){ checkCuda(cudaEventCreate(&event), "cudaEventCreate"); }
}

Backends::CudaDeviceContext::~CudaDeviceContext() = default;
const std::string& Backends::CudaDeviceContext::getDeviceName() const { return _impl_->deviceName; }

void Backends::CudaDeviceContext::build(const CudaWeightModel& model_, const PropagationView& original_, const LikelihoodView& likelihood_, unsigned int likelihoodBlockSize_, int eventWeightMode_, double eventWeightSparseFraction_) {
  DeviceScope scope(_impl_->deviceIndex);
  _impl_->buffers.reset();
  auto buffers = std::make_unique<WeightBuffers>();
  auto& b = *buffers;
  try{
    b.events.upload(model_.events, _impl_->stream);
    b.dialCount = model_.dials.size();
    b.eventUpdateIndex = model_.eventUpdateIndex;
    b.eventWeightMode = eventWeightMode_;
    b.eventWeightSparseFraction = eventWeightSparseFraction_;
    if( b.eventUpdateIndex.available() ){
      b.selectedEventGroups.allocate(b.eventUpdateIndex.groupCount);
      b.eventSelectionCache.bind(b.eventUpdateIndex);
    }
    if( model_.compactDialFields.empty() ){ b.dials.upload(model_.dials, _impl_->stream); }
    else{
      b.compactDialFields.upload(model_.compactDialFields, _impl_->stream);
      b.compactDialPolicies.upload(model_.compactDialPolicies, _impl_->stream);
    }
    b.inputs.upload(model_.inputs, _impl_->stream);
    b.payloads.upload(model_.payloads, _impl_->stream);
    b.formulaPrograms.upload(model_.formulaPrograms, _impl_->stream);
    b.formulaInstructions.upload(model_.formulaInstructions, _impl_->stream);
    b.formulaConstants.upload(model_.formulaConstants, _impl_->stream);
    b.formulaInputs.upload(model_.formulaInputs, _impl_->stream);
    b.compositePrograms.upload(model_.compositePrograms, _impl_->stream);
    b.compositeInstances.upload(model_.compositeInstances, _impl_->stream);
    b.compositeOutputRanges.upload(model_.compositeOutputRanges, _impl_->stream);
    b.compositeOutputs.upload(model_.compositeOutputs, _impl_->stream);
    b.compositeNodeData.upload(model_.compositeNodeData, _impl_->stream);
    b.compositeInstructions.upload(model_.compositeInstructions, _impl_->stream);
    b.compositeInputs.upload(model_.compositeInputs, _impl_->stream);
    b.programScratchOffsets.upload(model_.programScratchOffsets, _impl_->stream);
    b.programScratch.allocate(model_.programScratchSize);
    b.dialIndices.upload(model_.eventDialIndices, _impl_->stream);
    b.parameterDialIndices.upload(model_.parameterDialIndices, _impl_->stream);
    b.externalGroups = model_.externalGroups;
    b.externalDialCount = model_.externalDialCount;
    b.externalGenerations.assign(model_.externalWeightBlocks.size(), 0);
    b.currentExternalGenerations.resize(model_.externalWeightBlocks.size());
    b.externalUpdatePlan.ranges.reserve(b.externalGroups.size());
    b.externalResponseUpdates.allocate(b.externalGroups.size());
    b.externalBlocks.upload(model_.externalWeightBlocks, _impl_->stream);
    b.tableTerms.upload(model_.tableTerms, _impl_->stream);
    b.externalWeights.allocate(model_.externalWeightCount);
    b.parameterDialOffsets = model_.parameterDialOffsets;
    if( not model_.formulaPrograms.empty() or not model_.compositePrograms.empty() ){ b.programDispatchIndices = model_.parameterDialIndices; }
    b.previousParameters.resize(model_.parameterCount);
    b.surfaceGroups = model_.surfaceGroups;
    b.multiInputGroups = model_.multiInputGroups;
    b.surfaceOffset = model_.surfaceOffset;
    b.updatePlan.ranges.reserve(model_.parameterCount + b.surfaceGroups.size() + b.multiInputGroups.size());
    b.responseUpdates.allocate(model_.parameterCount + b.surfaceGroups.size() + b.multiInputGroups.size());
    b.histogramBins = original_.totalBins;
    b.hasSmoothedBinning = model_.hasSmoothedBinning;
    const auto histogramCount = b.histogramBins + (b.hasSmoothedBinning ? model_.samples.size() : 0);
    const auto momentCount = DeviceAdditiveResponse::momentCount(original_, histogramCount);
    const auto& stream = _impl_->stream;
    if( b.hasSmoothedBinning ){ b.binOffsets.allocate(std::size_t(momentCount) + 1); }
    else{ b.binOffsets.upload(model_.binOffsets, stream); }
    b.additive.build(original_, int(histogramCount));
    if( not b.additive.empty() ){
      b.additiveWorkers.setNThreads(std::max(1, GundamGlobals::getNbCpuThreads()));
      b.additiveSums.allocate(momentCount);
      b.additiveSquares.allocate(momentCount);
      b.additiveEdges.upload(b.additive.edges, stream);
      b.additiveSourceOffsets.upload(b.additive.sourceOffsets, stream);
      b.additiveDestinationOffsets.upload(b.additive.destinationOffsets, stream);
      b.additiveDestinationEdges.upload(b.additive.destinationEdges, stream);
      b.additiveCoefficients.allocate(b.additive.edges.size());
    }
    b.hasEventState = model_.hasEventState;
    b.onlyFastPrograms = model_.onlyFastPrograms;
    if( b.hasEventState ){
      b.originalModel = &original_;
      b.stateCache.build(original_);
      b.stateEvents.upload(model_.stateEvents, _impl_->stream);
      b.samples.upload(model_.samples, _impl_->stream);
      b.bins.upload(model_.bins, _impl_->stream);
      b.intervals.upload(model_.intervals, _impl_->stream);
      b.binningNodes.upload(model_.binningNodes, _impl_->stream);
      b.binningBounds.upload(model_.binningBounds, _impl_->stream);
      b.variableResponses.upload(model_.variableResponses, _impl_->stream);
      b.variableDialIndices.upload(model_.variableDialIndices, _impl_->stream);
      b.variables.upload(model_.variableValues, _impl_->stream);
      b.nextVariables.allocate(model_.variableValues.size());
      b.hostVariables.allocate(model_.variableValues.size());
      b.hostEdits.allocate(model_.variableValues.size());
      b.hostEditFlags.resize(model_.variableValues.size());
      b.stateBins.allocate(model_.events.size());
      b.nextStateBins.allocate(model_.events.size());
      if( b.stateBins.size ){ checkCuda(cudaMemsetAsync(b.stateBins.data, 0xff, b.stateBins.size * sizeof(int), _impl_->stream), "initialize event bins"); }
      if( b.hasSmoothedBinning ){
        b.contributionCounts.allocate(model_.events.size() + 1);
        b.contributionOffsets.allocate(model_.events.size() + 1);
        b.nextContributionOffsets.allocate(model_.events.size() + 1);
        b.binningResults.allocate(model_.events.size());
      }
      else{
        b.histogramKeys.allocate(model_.events.size());
        b.binEvents.allocate(model_.events.size());
      }
      b.changedSamples.allocate(model_.samples.size());
      b.sampleChanges.resize(model_.samples.size());
      b.changedSampleFlags.resize(model_.samples.size());
      b.stateCounters.allocate(3);
    }
    else{ b.binEvents.upload(model_.binEvents, _impl_->stream); }
    b.parameters.allocate(model_.parameterCount);
    b.responses.allocate(model_.dials.size());
    b.previousInputs.allocate(model_.dials.size());
    b.previousSecondInputs.allocate(model_.dials.size() - model_.surfaceOffset);
    b.weights.allocate(model_.events.size());
    b.sums.allocate(histogramCount);
    b.sumSquares.allocate(b.sums.size);
    if( not model_.binFactors.dials.empty() ){
      b.binFactorDependencies = model_.binFactorDependencies;
      b.binFactors.upload(model_.binFactors.dials, _impl_->stream);
      b.binFactorOffsets.upload(model_.binFactors.offsets, _impl_->stream);
      b.factoredDialMask.upload(model_.factoredDialMask, _impl_->stream);
      b.residualSums.allocate(histogramCount);
      b.residualSquares.allocate(histogramCount);
    }
    b.error.allocate(1);
    const auto likelihoodBins = packLikelihood<double>(likelihood_, original_.totalBins);
    b.likelihoodBins.upload(likelihoodBins, _impl_->stream);
    if( likelihoodBlockSize_ != 32 and likelihoodBlockSize_ != 64 and likelihoodBlockSize_ != 128 and likelihoodBlockSize_ != 256 ){
      throw std::runtime_error("CUDA likelihood block size is invalid.");
    }
    b.likelihoodBlockSize = likelihoodBlockSize_;
    b.likelihoodPartials.allocate((likelihoodBins.size() + likelihoodBlockSize_ - 1) / likelihoodBlockSize_);
    const std::vector<double> initialLikelihood{0.};
    b.likelihoodTotal.upload(initialLikelihood, _impl_->stream);
    b.hasReweightCap = model_.hasReweightCap;
    b.maxReweight = model_.maxReweight;
    b.interleavedEventDials = model_.eventDialStride == 32;
    checkCuda(cudaStreamSynchronize(_impl_->stream), "model upload completion");
  }
  catch(...){ cudaStreamSynchronize(_impl_->stream); throw; }
  _impl_->buffers = std::move(buffers);
}

void Backends::CudaDeviceContext::propagate(const PropagationInputs& inputs_, bool recomputeResponses_,
                                           bool reusePrediction_, BackendTimingSummary& timing_) {
  const bool factorBins = _impl_->buffers and _impl_->buffers->binFactors.size != 0;
  propagateImpl(inputs_, recomputeResponses_, reusePrediction_, timing_, factorBins);
}

void Backends::CudaDeviceContext::propagateImpl(const PropagationInputs& inputs_, bool recomputeResponses_,
                                              bool reusePrediction_, BackendTimingSummary& timing_, bool factorBins_) {
  DeviceScope scope(_impl_->deviceIndex);
  if( not _impl_->buffers ){ throw std::runtime_error("CudaBackend device model has not been built."); }
  auto& b = *_impl_->buffers;
  const auto& parameters_ = inputs_.parameters.values;
  const auto& externalWeights_ = inputs_.externalWeights;
  if( parameters_.size() != b.parameters.size ){ throw std::runtime_error("CUDA parameter count mismatch."); }
  if( externalWeights_.size() != b.externalGenerations.size() ){ throw std::runtime_error("CUDA external block count mismatch."); }
  int error = 0;
  std::array<unsigned long long, 3> stateCounters{};
  std::size_t stagedContributionCount = 0;
  const auto stream = _impl_->stream;
  auto record = [&](std::size_t i_){ checkCuda(cudaEventRecord(_impl_->stages[i_], stream), "cudaEventRecord"); };
  try{
    const bool reuse = b.cachePrimed and not recomputeResponses_;
    if( b.hasEventState ){ b.stateCache.prepare(inputs_); }
    const bool updateState = b.hasEventState and b.stateCache.needsUpdate(inputs_);
    const auto preparationStart = std::chrono::steady_clock::now();
    if( reuse ){ b.updatePlan.select(b.parameterDialOffsets, b.previousParameters, parameters_, b.surfaceGroups, b.multiInputGroups, b.programDispatchIndices); }
    for( std::size_t i = 0; i < externalWeights_.size(); ++i ){
      b.currentExternalGenerations[i] = externalWeights_[i].generation;
    }
    b.externalUpdatePlan.selectExternal(b.externalGroups, b.externalGenerations, b.currentExternalGenerations, not reuse);
    // Dense updates retain the original contiguous traversal. Sparse dispatch
    // avoids a full dial scan and uploads only one range per changed parameter.
    const bool directPrograms = not b.programDispatchIndices.empty() and not b.updatePlan.ranges.empty()
        and std::all_of(b.updatePlan.ranges.begin(), b.updatePlan.ranges.end(), [](const auto& range_){ return range_.direct; });
    const bool sparse = reuse and (b.updatePlan.dialCount <= (b.dialCount - b.externalDialCount) / 2
        or (directPrograms and b.updatePlan.dialCount < b.dialCount - b.externalDialCount));
    const auto candidates = sparse ? b.updatePlan.dialCount : b.dialCount - b.externalDialCount;
    const bool residualsValid = reuse and b.predictionFactored and not inputs_.forceBinningUpdate;
    const bool additiveChanged = b.additive.updateCoefficients(parameters_, &b.additiveWorkers);
    const bool rebuildPrediction = not reusePrediction_ or not reuse or updateState or (factorBins_ and not residualsValid)
        or inputs_.forceBinningUpdate or candidates != 0 or b.externalUpdatePlan.dialCount != 0;
    const bool updatePrediction = rebuildPrediction or additiveChanged;
    bool rebuildHistograms = rebuildPrediction;
    const auto momentCount = b.additive.empty() ? b.sums.size : b.additiveSums.size;
    if( factorBins_ and residualsValid and updatePrediction ){
      const auto& dependencies = b.binFactorDependencies;
      const bool changedParameter = std::any_of(dependencies.weightParameters.begin(), dependencies.weightParameters.end(),
          [&](std::size_t i_){ return dependencies.residualParameters[i_] and b.previousParameters[i_] != parameters_[i_]; });
      const bool changedBlock = std::any_of(dependencies.weightExternalBlocks.begin(), dependencies.weightExternalBlocks.end(),
          [&](std::size_t i_){ return dependencies.residualExternalBlocks[i_] and b.externalGenerations[i_] != b.currentExternalGenerations[i_]; });
      rebuildHistograms = changedParameter or changedBlock;
    }
    if( updatePrediction and b.gradient ){ b.gradient->resultValid = false; }
    bool sparseEvents = false;
    const auto selectionStart = std::chrono::steady_clock::now();
    if( b.eventUpdateIndex.available() and reuse and reusePrediction_ and not updateState
        and (not factorBins_ or (residualsValid and rebuildHistograms))
        and not inputs_.forceBinningUpdate and (b.eventWeightMode == 1 or sparse) ){
      const auto maxGroups = b.eventWeightMode == 1 ? b.eventUpdateIndex.groupCount
          : std::size_t(b.eventWeightSparseFraction * double(b.eventUpdateIndex.groupCount));
      b.eventSelectionCache.select(b.previousParameters, parameters_, maxGroups);
      timing_.eventSelectionCacheHit = b.eventSelectionCache.wasHit() ? 1 : 0;
      if( b.eventSelectionCache.result().complete ){
        timing_.eventWeightCoverageKnown = 1;
        timing_.eventWeightCandidateCount = b.eventSelectionCache.result().affectedEvents;
        timing_.eventWeightGroupCount = b.eventSelectionCache.result().groups.size();
        sparseEvents = b.eventWeightMode == 2 and b.eventSelectionCache.result().groups.size() < b.eventUpdateIndex.groupCount;
      }
    }
    if( b.eventUpdateIndex.available() ){
      timing_.eventSelectionSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - selectionStart).count();
    }
    if( rebuildHistograms ){
      timing_.eventWeightsRecomputedCount = b.events.size;
      if( sparseEvents ){
        timing_.sparseEventWeightsUsed = 1;
        timing_.eventWeightsRecomputedCount = b.eventSelectionCache.result().groups.size() * 32;
        const auto tail = b.events.size % 32;
        if( tail and not b.eventSelectionCache.result().groups.empty() and b.eventSelectionCache.result().groups.back() == b.events.size / 32 ){
          timing_.eventWeightsRecomputedCount -= 32 - tail;
        }
      }
    }
    timing_.cacheCandidateCount = candidates + b.externalUpdatePlan.dialCount;
    timing_.cachePreparationSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - preparationStart).count();
    record(0);
    if( not b.additive.empty() and (additiveChanged or not b.cachePrimed) ){
      checkCuda(cudaMemcpyAsync(b.additiveCoefficients.data, b.additive.coefficients.data(),
          b.additiveCoefficients.size * sizeof(double), cudaMemcpyHostToDevice, stream), "Additive RF coefficient upload");
    }
    if( sparseEvents and rebuildHistograms and not b.eventSelectionCache.result().groups.empty() ){
      checkCuda(cudaMemcpyAsync(b.selectedEventGroups.data, b.eventSelectionCache.result().groups.data(),
          b.eventSelectionCache.result().groups.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream), "selected event groups upload");
    }
    if( sparse and not b.updatePlan.ranges.empty() ){
      checkCuda(cudaMemcpyAsync(b.responseUpdates.data, b.updatePlan.ranges.data(),
          b.updatePlan.ranges.size() * sizeof(CudaResponseUpdate), cudaMemcpyHostToDevice, stream), "response update ranges");
    }
    if( not b.externalUpdatePlan.ranges.empty() ){
      checkCuda(cudaMemcpyAsync(b.externalResponseUpdates.data, b.externalUpdatePlan.ranges.data(),
          b.externalUpdatePlan.ranges.size() * sizeof(CudaResponseUpdate), cudaMemcpyHostToDevice, stream), "external response ranges");
    }
    const auto externalUploadStart = std::chrono::steady_clock::now();
    for( std::size_t i = 0; i < externalWeights_.size(); ++i ){
      const auto& block = externalWeights_[i];
      if( b.cachePrimed and b.externalGenerations[i] == block.generation ){ continue; }
      if( block.count ){
        const void* source = block.values;
        if( block.deviceValues ){
          const auto description = block.deviceValues->describe();
          if( description.transport != "cuda-ipc" or description.dtype != "float64"
              or description.count != block.count ){
            throw std::runtime_error("Invalid CUDA PythonWorker weight buffer.");
          }
          source = block.deviceValues->nativeHandle();
          cudaPointerAttributes attributes{};
          checkCuda(cudaPointerGetAttributes(&attributes, source), "worker weight pointer");
          int device = 0;
          checkCuda(cudaGetDevice(&device), "worker weight device");
          if( attributes.type != cudaMemoryTypeDevice or attributes.device != device ){
            throw std::runtime_error("CUDA PythonWorker weights belong to another device.");
          }
        }
        checkCuda(cudaMemcpyAsync(b.externalWeights.data + block.destinationOffset, source,
            block.count * sizeof(double), block.deviceValues ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
            stream), "external weight copy");
      }
      if( not block.deviceValues ){
        timing_.externalWeightUploadBytes += block.count * sizeof(double);
        ++timing_.externalWeightUploadBlocks;
      }
    }
    timing_.externalWeightUploadSeconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - externalUploadStart).count();
    checkCuda(cudaMemsetAsync(b.error.data, 0, sizeof(int), stream), "reset execution error");
    if( b.parameters.size ){
      checkCuda(cudaMemcpyAsync(b.parameters.data, parameters_.data(), b.parameters.size * sizeof(double),
                                cudaMemcpyHostToDevice, stream), "parameter upload");
    }
    record(1);
    auto launchResponses = [&](auto surfaceTag_, auto directTag_, auto dialView_){
      constexpr bool withSurfaces = decltype(surfaceTag_)::value;
      constexpr int programMode = decltype(directTag_)::value;
      if( sparse and candidates ){
        const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(b.updatePlan.blockCount, 65535));
        evaluateSelectedResponses<withSurfaces, programMode><<<blocks, blockSize, 0, stream>>>(b.responseUpdates.data,
            b.updatePlan.ranges.size(), b.updatePlan.blockCount, b.parameterDialIndices.data,
            dialView_, b.inputs.data, b.payloads.data, b.parameters.data,
            b.responses.data, b.previousInputs.data, b.error.data, b.previousSecondInputs.data, b.surfaceOffset, b.programView());
        checkCuda(cudaGetLastError(), "selected dial response kernel launch");
      }
      else if( not sparse and candidates ){
        evaluateResponses<withSurfaces, programMode><<<gridSize(b.dialCount), blockSize, 0, stream>>>(dialView_, b.dialCount,
            b.inputs.data, b.payloads.data, b.parameters.data, b.responses.data, b.previousInputs.data,
            reuse, b.error.data, b.previousSecondInputs.data, b.surfaceOffset, b.programView());
        checkCuda(cudaGetLastError(), "dial response kernel launch");
      }
    };
    auto launch = [&](auto directTag_){
      if( b.surfaceOffset < b.dialCount ){ launchResponses(std::true_type{}, directTag_, CudaGenericDialView{b.dials.data}); }
      else{ launchResponses(std::false_type{}, directTag_, CudaGenericDialView{b.dials.data}); }
    };
    if( b.compactDialFields.size ){
      launchResponses(std::false_type{}, std::integral_constant<int, 0>{},
          CudaCompactDialView{b.compactDialFields.data, b.compactDialPolicies.data, b.dialCount});
    }
    else if( b.onlyFastPrograms ){ launch(std::integral_constant<int, 2>{}); }
    else if( b.formulaPrograms.size or b.compositePrograms.size ){ launch(std::integral_constant<int, 1>{}); }
    else{ launch(std::integral_constant<int, 0>{}); }
    if( b.externalUpdatePlan.dialCount ){
      const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(b.externalUpdatePlan.blockCount, 65535));
      evaluateExternalResponses<<<blocks, blockSize, 0, stream>>>(b.externalResponseUpdates.data,
          b.externalUpdatePlan.ranges.size(), b.externalUpdatePlan.blockCount, b.parameterDialIndices.data,
          b.dials.data, b.externalBlocks.data, b.tableTerms.data, b.externalWeights.data, b.responses.data, b.error.data);
      checkCuda(cudaGetLastError(), "external/table response kernel launch");
    }
    record(2);
    if( rebuildHistograms and b.events.size ){
      const auto* groups = sparseEvents ? b.selectedEventGroups.data : nullptr;
      const auto count = sparseEvents ? b.eventSelectionCache.result().groups.size() : 0;
      auto launchWeights = [&](auto factoredTag_){
        constexpr bool factored = decltype(factoredTag_)::value;
        if( b.interleavedEventDials ){ launchEventWeights<factored, true>(b, b.weights.data, stream, groups, count); }
        else{ launchEventWeights<factored, false>(b, b.weights.data, stream, groups, count); }
      };
      if( factorBins_ ){ launchWeights(std::true_type{}); }
      else{ launchWeights(std::false_type{}); }
    }
    record(3);
    if( updateState ){
      // Publish observable state only after the whole propagation succeeds.
      if( b.variables.size ){
        checkCuda(cudaMemcpyAsync(b.nextVariables.data, b.variables.data, b.variables.size * sizeof(double),
                                  cudaMemcpyDeviceToDevice, stream), "stage observable values");
      }
      if( b.stateBins.size ){
        checkCuda(cudaMemcpyAsync(b.nextStateBins.data, b.stateBins.data, b.stateBins.size * sizeof(int),
                                  cudaMemcpyDeviceToDevice, stream), "stage event bins");
      }
      std::fill(b.hostEditFlags.begin(), b.hostEditFlags.end(), 0);
      if( not inputs_.hostVariables.empty() and (b.stateCache.hostVariablesChanged() or inputs_.forceBinningUpdate) ){
        for( std::size_t i = 0; i < b.hostEditFlags.size(); ++i ){
          b.hostEditFlags[i] = b.stateCache.hostVariableChanged(i, inputs_);
        }
        if( b.hostVariables.size ){
          checkCuda(cudaMemcpyAsync(b.hostVariables.data, inputs_.hostVariables.data(),
              b.hostVariables.size * sizeof(double), cudaMemcpyHostToDevice, stream), "host observable upload");
        }
      }
      if( b.hostEdits.size ){
        checkCuda(cudaMemcpyAsync(b.hostEdits.data, b.hostEditFlags.data(), b.hostEdits.size,
                                  cudaMemcpyHostToDevice, stream), "host observable edit mask");
      }
      if( b.changedSamples.size ){ checkCuda(cudaMemsetAsync(b.changedSamples.data, 0, b.changedSamples.size * sizeof(int), stream), "reset sample changes"); }
      checkCuda(cudaMemsetAsync(b.stateCounters.data, 0, 3 * sizeof(unsigned long long), stream), "reset state counters");
      if( b.events.size ){
        updateEventState<<<gridSize(b.events.size), blockSize, 0, stream>>>(b.stateEvents.data, b.events.size,
            b.samples.data, b.samples.size, b.bins.data, b.intervals.data,
            b.binningNodes.data, b.binningBounds.data, b.variableResponses.data,
            b.variableDialIndices.data, b.responses.data, b.nextVariables.data, b.hostVariables.data, b.hostEdits.data,
            b.nextStateBins.data, b.histogramKeys.data, b.binEvents.data, b.changedSamples.data, b.stateCounters.data,
            int(b.sums.size), int(momentCount), b.stateCache.variableInputsChanged(), inputs_.forceBinningUpdate, not b.cachePrimed, b.error.data);
        checkCuda(cudaGetLastError(), "observable response and strict binning kernel launch");
      }
    }
    record(4);
    if( updateState and b.hasSmoothedBinning ){
      if( b.events.size ){
        countContributions<<<gridSize(b.events.size), blockSize, 0, stream>>>(b.stateEvents.data, b.events.size,
            b.samples.data, b.samples.size, b.bins.data, b.intervals.data,
            b.binningNodes.data, b.binningBounds.data, b.nextVariables.data, b.nextStateBins.data,
            b.binningResults.data, b.contributionCounts.data, b.stateCounters.data, b.error.data);
        checkCuda(cudaGetLastError(), "fractional contribution count kernel launch");
      }
      checkCuda(cudaMemsetAsync(b.contributionCounts.data + b.events.size, 0, sizeof(std::size_t), stream), "contribution count sentinel");
      thrust::exclusive_scan(thrust::cuda::par.on(stream), b.contributionCounts.data,
          b.contributionCounts.data + b.events.size + 1, b.nextContributionOffsets.data);
      checkCuda(cudaMemcpyAsync(&stagedContributionCount, b.nextContributionOffsets.data + b.events.size,
                                sizeof(std::size_t), cudaMemcpyDeviceToHost, stream), "contribution extent readback");
      checkCuda(cudaMemcpyAsync(&error, b.error.data, sizeof(int), cudaMemcpyDeviceToHost, stream), "binning validation readback");
      checkCuda(cudaStreamSynchronize(stream), "contribution count completion");
      if( error ){ throw std::runtime_error("CudaBackend: invalid fractional binning response or nonfinite result."); }
      b.nextContributions.ensureCapacity(stagedContributionCount);
      b.sortedContributions.ensureCapacity(stagedContributionCount);
      if( b.events.size ){
        writeContributions<<<gridSize(b.events.size), blockSize, 0, stream>>>(b.stateEvents.data, b.events.size,
            b.samples.data, b.samples.size, b.bins.data, b.intervals.data,
            b.binningNodes.data, b.binningBounds.data, b.nextVariables.data, b.nextStateBins.data,
            b.binningResults.data, b.nextContributionOffsets.data, b.nextContributions.data, int(b.histogramBins), int(b.sums.size), b.error.data);
        checkCuda(cudaGetLastError(), "fractional contribution write kernel launch");
      }
      if( stagedContributionCount ){
        checkCuda(cudaMemcpyAsync(b.sortedContributions.data, b.nextContributions.data,
            stagedContributionCount * sizeof(CudaBinContribution), cudaMemcpyDeviceToDevice, stream), "contribution index staging");
        thrust::stable_sort(thrust::cuda::par.on(stream), b.sortedContributions.data,
            b.sortedContributions.data + stagedContributionCount, ContributionLess{});
      }
      findContributionOffsets<<<gridSize(momentCount + 1), blockSize, 0, stream>>>(
          b.sortedContributions.data, stagedContributionCount, b.binOffsets.data, momentCount);
      checkCuda(cudaGetLastError(), "fractional histogram index kernel launch");
    }
    else if( updateState ){
      if( b.events.size ){
        thrust::stable_sort_by_key(thrust::cuda::par.on(stream), b.histogramKeys.data,
            b.histogramKeys.data + b.events.size, b.binEvents.data);
      }
      findBinOffsets<<<gridSize(momentCount + 1), blockSize, 0, stream>>>(
          b.histogramKeys.data, b.events.size, b.binOffsets.data, momentCount);
      checkCuda(cudaGetLastError(), "dynamic histogram index kernel launch");
    }
    record(5);
    if( rebuildHistograms and momentCount ){
      auto* sums = b.additive.empty() ? b.sums.data : b.additiveSums.data;
      auto* squares = b.additive.empty() ? b.sumSquares.data : b.additiveSquares.data;
      const auto blocks = static_cast<unsigned int>(std::min<std::size_t>(momentCount, 65535));
      if( b.hasSmoothedBinning ){
        reduceHistograms<true><<<blocks, blockSize, 0, stream>>>(b.binOffsets.data, nullptr,
            momentCount, b.weights.data, sums, squares, b.error.data, b.sortedContributions.data, 1);
      }
      else{
        reduceHistograms<false><<<blocks, blockSize, 0, stream>>>(b.binOffsets.data, b.binEvents.data,
            momentCount, b.weights.data, factorBins_ ? b.residualSums.data : sums,
            factorBins_ ? b.residualSquares.data : squares, b.error.data, nullptr, factorBins_ ? invalidBinFactorization : 1);
      }
      checkCuda(cudaGetLastError(), "histogram kernel launch");
    }
    if( factorBins_ and updatePrediction ){
      applyBinFactors<<<gridSize(b.sums.size), blockSize, 0, stream>>>(b.sums.size, b.binFactorOffsets.data,
          b.binFactors.data, b.responses.data, b.residualSums.data, b.residualSquares.data,
          b.sums.data, b.sumSquares.data, b.error.data);
      checkCuda(cudaGetLastError(), "bin factor application kernel launch");
    }
    if( updatePrediction and not b.additive.empty() ){
      const auto blocks = (b.sums.size + additiveWarpsPerBlock - 1) / additiveWarpsPerBlock;
      gatherAdditiveDestinations<<<blocks, blockSize, 0, stream>>>(
          Backends::DeviceIndex(b.sums.size), b.additiveDestinationOffsets.data, b.additiveDestinationEdges.data,
          b.additiveEdges.data, b.additiveCoefficients.data, b.additiveSums.data, b.additiveSquares.data,
          b.sums.data, b.sumSquares.data);
      checkCuda(cudaGetLastError(), "Additive RF destination kernel launch");
    }
    record(6);
    if( updatePrediction and b.likelihoodBins.size ){
      evaluateLikelihoodBins<<<static_cast<unsigned>(b.likelihoodPartials.size), b.likelihoodBlockSize, 0, stream>>>(
          b.likelihoodBins.data, b.likelihoodBins.size, b.sums.data, b.sumSquares.data, b.likelihoodPartials.data);
      finishLikelihood<<<1, 256, 0, stream>>>(b.likelihoodPartials.data, b.likelihoodPartials.size, b.likelihoodTotal.data);
      checkCuda(cudaGetLastError(), "likelihood kernel launch");
    }
    record(7);
    checkCuda(cudaMemcpyAsync(&error, b.error.data, sizeof(int), cudaMemcpyDeviceToHost, stream), "execution error readback");
    if( updateState ){
      if( b.changedSamples.size ){
        checkCuda(cudaMemcpyAsync(b.sampleChanges.data(), b.changedSamples.data,
            b.sampleChanges.size() * sizeof(int), cudaMemcpyDeviceToHost, stream), "sample changes readback");
      }
      checkCuda(cudaMemcpyAsync(stateCounters.data(), b.stateCounters.data, 3 * sizeof(unsigned long long),
                                cudaMemcpyDeviceToHost, stream), "event state counters readback");
    }
    checkCuda(cudaStreamSynchronize(stream), "propagation completion");
    if( factorBins_ and error == invalidBinFactorization ){
      // Reassociation can overflow even when the original event products are
      // representable. Replay once in their original multiplication order.
      invalidate();
      timing_.eventSelectionSeconds = 0.;
      timing_.eventSelectionCacheHit = timing_.eventWeightCoverageKnown = timing_.eventWeightCandidateCount = 0;
      timing_.eventWeightGroupCount = timing_.sparseEventWeightsUsed = 0;
      propagateImpl(inputs_, recomputeResponses_, reusePrediction_, timing_, false);
      return;
    }
    if( error ){ throw std::runtime_error("CudaBackend: nonfinite or out-of-range numerical result."); }
    if( updateState ){
      for( std::size_t i = 0; i < b.sampleChanges.size(); ++i ){ b.changedSampleFlags[i] = b.sampleChanges[i] != 0; }
      b.stateCache.commit(inputs_, b.changedSampleFlags);
      std::swap(b.variables.data, b.nextVariables.data);
      std::swap(b.stateBins.data, b.nextStateBins.data);
      if( b.hasSmoothedBinning ){
        std::swap(b.contributions.data, b.nextContributions.data);
        std::swap(b.contributions.size, b.nextContributions.size);
        std::swap(b.contributionOffsets.data, b.nextContributionOffsets.data);
        b.contributionCount = stagedContributionCount;
      }
      timing_.rebinnedEventCount = stateCounters[0];
      timing_.binCandidateCount = stateCounters[1];
      b.cachedContributionCount = stateCounters[2];
    }
    std::copy(parameters_.begin(), parameters_.end(), b.previousParameters.begin());
    b.externalGenerations = b.currentExternalGenerations;
    b.cachePrimed = true;
    b.predictionFactored = factorBins_;
    if( rebuildHistograms or (factorBins_ and updatePrediction) ){ b.fullWeightsValid = false; }
    auto elapsed = [&](std::size_t first_, std::size_t last_){
      float milliseconds = 0.;
      checkCuda(cudaEventElapsedTime(&milliseconds, _impl_->stages[first_], _impl_->stages[last_]), "CUDA stage timing");
      return double(milliseconds) * 1.e-3;
    };
    timing_.binContributionCount = b.cachedContributionCount;
    timing_.contributionBufferBytes = (b.contributions.size + b.nextContributions.size + b.sortedContributions.size)
        * sizeof(CudaBinContribution);
    timing_.parameterUploadSeconds = elapsed(0, 1);
    timing_.cachedDialStageSeconds = elapsed(1, 2);
    timing_.eventWeightsStageSeconds = rebuildHistograms ? elapsed(2, 3) : 0.;
    timing_.variableStageSeconds = updateState ? elapsed(3, 4) : 0.;
    timing_.binningStageSeconds = updateState ? elapsed(4, 5) : 0.;
    timing_.histogramStageSeconds = updatePrediction ? elapsed(5, 6) : 0.;
    timing_.likelihoodDeviceSeconds = (updatePrediction and b.likelihoodBins.size != 0) ? elapsed(6, 7) : 0.;
    timing_.devicePropagationSeconds = elapsed(0, 7);
  }
  catch(...){ b.cachePrimed = false; b.stateCache.invalidate(); cudaStreamSynchronize(stream); throw; }
}

void Backends::CudaDeviceContext::updateDataHistograms(const LikelihoodView& likelihood_) {
  DeviceScope scope(_impl_->deviceIndex);
  auto& b = *_impl_->buffers;
  const auto bins = packLikelihood<double>(likelihood_, int(b.histogramBins));
  if( bins.size() != b.likelihoodBins.size ){
    throw std::runtime_error("Cannot change the CUDA likelihood layout during a data update.");
  }
  auto gradientBins = b.gradient ? CudaGradientModel::packBins(bins, b.gradient->bins.size)
                                 : std::vector<LikelihoodBin<double>>{};
  const auto stream = _impl_->stream;
  checkCuda(cudaStreamSynchronize(stream), "data histogram update synchronization");
  invalidate(); // Do not reuse a scalar likelihood computed with previous data.
  try{
    if( not bins.empty() ){
      checkCuda(cudaMemcpyAsync(b.likelihoodBins.data, bins.data(), bins.size()*sizeof(bins.front()),
                              cudaMemcpyHostToDevice, stream), "data histogram upload");
    }
    if( not gradientBins.empty() ){
      checkCuda(cudaMemcpyAsync(b.gradient->bins.data, gradientBins.data(), gradientBins.size()*sizeof(gradientBins.front()),
                              cudaMemcpyHostToDevice, stream), "gradient data histogram upload");
    }
    checkCuda(cudaStreamSynchronize(stream), "data histogram upload completion");
  }
  catch(...){ cudaStreamSynchronize(stream); throw; }
}

double Backends::CudaDeviceContext::readLikelihood() {
  DeviceScope scope(_impl_->deviceIndex);
  double total = 0.;
  checkCuda(cudaMemcpyAsync(&total, _impl_->buffers->likelihoodTotal.data, sizeof(double),
                            cudaMemcpyDeviceToHost, _impl_->stream), "likelihood total readback");
  checkCuda(cudaStreamSynchronize(_impl_->stream), "likelihood readback completion");
  if( std::isnan(total) ){ throw std::runtime_error("CudaBackend: invalid statistical likelihood."); }
  return total;
}

void Backends::CudaDeviceContext::readWeights(std::vector<double>& weights_) {
  DeviceScope scope(_impl_->deviceIndex);
  try{
    materializeWeights(*_impl_->buffers, _impl_->stream).read(weights_, _impl_->stream);
    checkCuda(cudaStreamSynchronize(_impl_->stream), "weight readback completion");
  }
  catch(...){ cudaStreamSynchronize(_impl_->stream); throw; }
}

void Backends::CudaDeviceContext::readHistograms(std::vector<double>& sums_, std::vector<double>& sumSquares_,
    std::vector<double>& outsideSums_, std::vector<double>& outsideSquares_) {
  DeviceScope scope(_impl_->deviceIndex);
  const auto& b = *_impl_->buffers;
  try{
    sums_.resize(b.histogramBins);
    sumSquares_.resize(b.histogramBins);
    outsideSums_.assign(b.samples.size, 0.);
    outsideSquares_.assign(b.samples.size, 0.);
    if( b.histogramBins ){
      checkCuda(cudaMemcpyAsync(sums_.data(), b.sums.data, b.histogramBins * sizeof(double),
                                cudaMemcpyDeviceToHost, _impl_->stream), "histogram readback");
      checkCuda(cudaMemcpyAsync(sumSquares_.data(), b.sumSquares.data, b.histogramBins * sizeof(double),
                                cudaMemcpyDeviceToHost, _impl_->stream), "histogram squares readback");
    }
    if( b.hasSmoothedBinning and b.samples.size ){
      checkCuda(cudaMemcpyAsync(outsideSums_.data(), b.sums.data + b.histogramBins, b.samples.size * sizeof(double),
                                cudaMemcpyDeviceToHost, _impl_->stream), "outside histogram readback");
      checkCuda(cudaMemcpyAsync(outsideSquares_.data(), b.sumSquares.data + b.histogramBins, b.samples.size * sizeof(double),
                                cudaMemcpyDeviceToHost, _impl_->stream), "outside histogram squares readback");
    }
    checkCuda(cudaStreamSynchronize(_impl_->stream), "histogram readback completion");
  }
  catch(...){ cudaStreamSynchronize(_impl_->stream); throw; }
}

std::size_t Backends::CudaDeviceContext::readEventState(EventState& state_) {
  DeviceScope scope(_impl_->deviceIndex);
  auto& b = *_impl_->buffers;
  std::vector<std::size_t> offsets;
  std::vector<CudaBinContribution> contributions;
  try{
    b.variables.read(state_.variables, _impl_->stream);
    b.stateBins.read(state_.bins, _impl_->stream);
    if( b.hasSmoothedBinning ){
      b.contributionOffsets.read(offsets, _impl_->stream);
      contributions.resize(b.contributionCount);
      if( b.contributionCount ){
        checkCuda(cudaMemcpyAsync(contributions.data(), b.contributions.data,
            b.contributionCount * sizeof(CudaBinContribution), cudaMemcpyDeviceToHost, _impl_->stream), "fractional event state readback");
      }
    }
    checkCuda(cudaStreamSynchronize(_impl_->stream), "event state readback completion");
    state_.contributions.assign(b.events.size, {});
    const auto& model = *b.originalModel;
    for( std::size_t i = 0; i < model.events.size(); ++i ){
      const auto& event = model.events[i];
      if( event.samplePosition >= model.samples.size() ){ continue; }
      const auto& sample = model.samples[event.samplePosition];
      if( not sample.useDynamicBinning and not sample.binning.isSmoothed ){ continue; }
      auto& target = state_.contributions[event.resultIndex];
      if( b.hasSmoothedBinning ){
        for( std::size_t j = offsets[i]; j < offsets[i + 1]; ++j ){
          const auto& source = contributions[j];
          target.push_back({source.bin >= int(b.histogramBins) ? -1 : source.bin - sample.binOffset, source.fraction});
        }
      }
      else if( state_.bins[event.resultIndex] >= 0 ){
        target.push_back({state_.bins[event.resultIndex], 1.});
      }
    }
    b.stateCache.publishRevisions(state_);
    return state_.variables.size() * sizeof(double) + state_.bins.size() * sizeof(int)
        + offsets.size() * sizeof(std::size_t) + contributions.size() * sizeof(CudaBinContribution);
  }
  catch(...){ cudaStreamSynchronize(_impl_->stream); throw; }
}

void Backends::CudaDeviceContext::invalidate() {
  if( _impl_->buffers ){
    _impl_->buffers->cachePrimed = false;
    _impl_->buffers->predictionFactored = _impl_->buffers->fullWeightsValid = false;
    if( _impl_->buffers->gradient ){ _impl_->buffers->gradient->resultValid = false; }
    _impl_->buffers->stateCache.invalidate();
  }
}

Backends::BackendDeviceView Backends::CudaDeviceContext::getDeviceView() {
  DeviceScope scope(_impl_->deviceIndex);
  BackendDeviceView out;
  out.device = _impl_.get();
  auto& b = *_impl_->buffers;
  const auto& weights = materializeWeights(b, _impl_->stream);
  out.eventWeights = weights.data;
  out.eventWeightsBytes = weights.size * sizeof(double);
  out.histSums = b.sums.data;
  out.histSumSquares = b.sumSquares.data;
  out.histogramBytes = b.histogramBins * sizeof(double);
  return out;
}

Backends::BackendResourceUsage Backends::CudaDeviceContext::getResourceUsage() const {
  BackendResourceUsage usage;
  if( not _impl_->buffers ){ return usage; }
  usage.available = true;
  usage.deviceName = _impl_->deviceName;
  const auto& b = *_impl_->buffers;
  usage.allocatedBytes = allocatedBufferBytes(
      b.likelihoodBins, b.likelihoodPartials, b.likelihoodTotal,
      b.additiveEdges, b.additiveSourceOffsets, b.additiveDestinationOffsets, b.additiveDestinationEdges,
      b.additiveCoefficients, b.additiveSums, b.additiveSquares, b.additiveAdjoints, b.additiveScales,
      b.formulaPrograms, b.formulaInstructions, b.formulaConstants, b.formulaInputs,
      b.compositePrograms, b.compositeInstances, b.compositeOutputRanges, b.compositeOutputs, b.compositeNodeData, b.compositeInstructions, b.compositeInputs, b.programScratchOffsets, b.programScratch,
      b.selectedEventGroups, b.events, b.dials, b.compactDialFields, b.compactDialPolicies, b.inputs, b.payloads, b.parameters,
      b.responses, b.previousInputs, b.previousSecondInputs, b.weights, b.sums,
      b.fullWeights, b.residualSums, b.residualSquares, b.binFactors, b.binFactorOffsets, b.factoredDialMask,
      b.sumSquares, b.dialIndices, b.parameterDialIndices, b.responseUpdates, b.externalResponseUpdates,
      b.tableTerms, b.externalBlocks, b.externalWeights, b.binOffsets, b.binEvents,
      b.error, b.stateEvents, b.samples, b.bins, b.intervals,
      b.binningNodes, b.binningBounds, b.variableResponses, b.variableDialIndices, b.variables,
      b.nextVariables, b.hostVariables, b.hostEdits, b.stateBins, b.nextStateBins,
      b.histogramKeys, b.changedSamples, b.stateCounters, b.contributionCounts, b.contributionOffsets,
      b.nextContributionOffsets, b.binningResults, b.contributions, b.nextContributions, b.sortedContributions);
  if( b.gradient ){
    const auto& g = *b.gradient;
    usage.allocatedBytes += allocatedBufferBytes(g.dials, g.events, g.bins, g.contributions, g.total,
                                               g.responses, g.scales, g.indices, g.offsets, g.occurrences, g.inputs, g.edges, g.directions,
                                               g.formulas, g.instructions, g.formulaInputs, g.composites, g.nodes, g.terms, g.blocks,
                                               g.scratch, g.constants, g.producerSlopes, g.inputOffsets, g.eventOffsets, g.originalEvents, g.targets, g.variableDials);
  }
  // Monitoring is best effort: a telemetry query must not abort a fit.
  try{
    DeviceScope scope(_impl_->deviceIndex);
    usage.hasDeviceMemoryInfo = cudaMemGetInfo(&usage.freeDeviceBytes, &usage.totalDeviceBytes) == cudaSuccess;
  }
  catch( const std::runtime_error& ){}
  return usage;
}

bool Backends::CudaDeviceContext::hasGradientBuffers() const {
  return bool(_impl_->buffers->gradient);
}

void Backends::CudaDeviceContext::prepareGradient(const EngineView& view_) {
  DeviceScope scope(_impl_->deviceIndex);
  auto& b = *_impl_->buffers;
  if( b.gradient ){ return; }
  const auto stream = _impl_->stream;
  b.additive.validateGradient();
  CudaGradientModel model;
  model.build(view_);
  auto pending = std::make_unique<GradientBuffers>();
  auto& g = *pending;
  g.work = model.work;
  const auto& original = view_.propagation;
  g.dials.upload(original.dials, stream);
  g.originalEvents.upload(original.events,stream); g.targets.upload(original.variableResponses,stream);
  g.variableDials.upload(original.variableDialIndices,stream);
  g.inputs.upload(original.dialInputs,stream); g.edges.upload(original.compositeInputs,stream);
  g.directions.upload(model.directions,stream); g.formulas.upload(model.formulas,stream);
  g.instructions.upload(model.instructions,stream); g.constants.upload(model.constants,stream);
  g.formulaInputs.upload(original.formulaInputs,stream); g.composites.upload(original.compositePrograms,stream);
  g.nodes.upload(original.compositeInstructions,stream); g.terms.upload(original.tableTerms,stream);
  g.blocks.upload(original.externalWeightBlocks,stream); g.scratch.allocate(std::max(std::size_t(1),model.scratchSize));
  g.inputOffsets.upload(model.inputOffsets,stream); g.eventOffsets.upload(model.eventOffsets,stream);
  g.producerSlopes.allocate(model.externalCount); g.events.upload(model.events, stream); g.bins.upload(model.bins, stream);
  g.indices.upload(model.indices, stream);
  g.offsets.upload(model.parameterOffsets, stream); g.occurrences.upload(model.parameterOccurrences, stream);
  g.responses.allocate(model.directions.size()); g.scales.allocate(model.bins.size());
  g.contributions.allocate(model.contributionCount); g.total.allocate(model.work.parameters);
  if( not b.additive.empty() ){
    b.additiveScales.allocate(b.additive.sourceOffsets.size() - 1);
    b.additiveAdjoints.allocate(b.additive.edges.size());
  }
  checkCuda(cudaStreamSynchronize(stream), "gradient model upload");
  b.gradient = std::move(pending);
}

std::vector<double> Backends::CudaDeviceContext::readGradient(const EngineView& view_, const std::vector<double>& producerSlopes_, BackendTimingSummary& timing_) {
  const auto wallStart = std::chrono::steady_clock::now();
  timing_.gradientWallSeconds = timing_.gradientModelPreparationSeconds = timing_.gradientDeviceSeconds = 0.;
  timing_.gradientProducerUploadSeconds = timing_.gradientDialStageSeconds = timing_.gradientBinStageSeconds = 0.;
  timing_.gradientEventStageSeconds = timing_.gradientReductionStageSeconds = timing_.gradientReadbackSeconds = 0.;
  timing_.gradientCacheHit = 0;
  DeviceScope scope(_impl_->deviceIndex);
  auto& b = *_impl_->buffers;
  const auto stream = _impl_->stream;
  if( !b.gradient ){
    prepareGradient(view_);
    timing_.gradientModelPreparationSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-wallStart).count();
  }
  // Propagation has completed before this call; reuse its events without adding
  // synchronization between kernels. The existing readback fence completes them.
  auto record = [&](std::size_t index_){
    checkCuda(cudaEventRecord(_impl_->stages[index_], stream), "CUDA gradient event record");
  };
  auto& g = *b.gradient;
  // Prediction changes invalidate this result in propagate(). Raw parameters
  // and current producer Jacobians are checked separately: equal response
  // values alone do not imply equal derivatives. Data updates reset the model.
  if( g.resultValid and g.resultParameters == b.previousParameters and g.resultProducerSlopes == producerSlopes_ ){
    timing_.gradientCacheHit = 1;
    timing_.gradientWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-wallStart).count();
    return g.result;
  }
  g.resultValid = false;
  const auto& weights = materializeWeights(b, stream);
  record(0);
  if( producerSlopes_.size() != g.producerSlopes.size ) throw std::runtime_error("CUDA producer gradient size mismatch.");
  if( !producerSlopes_.empty() ) checkCuda(cudaMemcpyAsync(g.producerSlopes.data,producerSlopes_.data(),
      producerSlopes_.size()*sizeof(double),cudaMemcpyHostToDevice,stream),"producer gradient upload");
  record(1);
  // The value packer preserves the original coefficient offsets and values.
  if( g.work.dials ) gradientDials<<<(g.work.dials+255)/256, 256, 0, stream>>>(
      g.view(b.payloads.data), g.directions.data, b.parameters.data, b.externalWeights.data, g.producerSlopes.data, g.scratch.data, g.responses.data, g.work.dials);
  record(2);
  if( g.work.bins ) gradientBins<<<(g.work.bins+255)/256, 256, 0, stream>>>(
      g.bins.data, b.sums.data, b.sumSquares.data, g.scales.data, g.work.bins);
  if( not b.additive.empty() ){
    pullbackAdditiveSources<<<(b.additiveScales.size + blockSize - 1) / blockSize, blockSize, 0, stream>>>(
        Backends::DeviceIndex(b.additiveScales.size), b.additiveSourceOffsets.data, b.additiveEdges.data,
        b.additiveCoefficients.data, b.additiveSums.data, b.additiveSquares.data, g.scales.data,
        b.additiveScales.data, b.additiveAdjoints.data);
  }
  record(3);
  if( g.work.events ) gradientEvents<<<(g.work.events+255)/256, 256, 0, stream>>>(
      g.events.data, g.work, {g.indices.data,g.inputOffsets.data,g.eventOffsets.data,
        g.originalEvents.data,g.targets.data,g.variableDials.data,b.samples.data,b.samples.size,
        b.bins.data,b.intervals.data,b.binningNodes.data,b.binningBounds.data,b.variables.data,b.additiveScales.data}, g.responses.data, g.scales.data, weights.data, g.contributions.data);
  record(4);
  if( g.work.parameters ) gradientReduce<<<g.work.parameters, 128, 0, stream>>>(
      g.offsets.data, g.occurrences.data, g.contributions.data, g.total.data);
  record(5);
  checkCuda(cudaGetLastError(), "gradient kernel launch");
  std::vector<double> result;
  g.total.read(result, stream);
  std::vector<double> additiveAdjoints;
  b.additiveAdjoints.read(additiveAdjoints, stream);
  record(6);
  checkCuda(cudaStreamSynchronize(stream), "gradient readback completion");
  auto elapsed = [&](std::size_t first_, std::size_t last_){
    float milliseconds = 0.;
    checkCuda(cudaEventElapsedTime(&milliseconds, _impl_->stages[first_], _impl_->stages[last_]), "CUDA gradient stage timing");
    return double(milliseconds)*1.e-3;
  };
  timing_.gradientProducerUploadSeconds = elapsed(0,1);
  timing_.gradientDialStageSeconds = elapsed(1,2);
  timing_.gradientBinStageSeconds = elapsed(2,3);
  timing_.gradientEventStageSeconds = elapsed(3,4);
  timing_.gradientReductionStageSeconds = elapsed(4,5);
  timing_.gradientReadbackSeconds = elapsed(5,6);
  timing_.gradientDeviceSeconds = elapsed(0,6);
  b.additive.accumulateGradient(additiveAdjoints, result);
  for( double value : result ) if( !std::isfinite(value) ) throw std::runtime_error("CUDA: non-finite likelihood gradient.");
  g.resultParameters = b.previousParameters;
  g.resultProducerSlopes = producerSlopes_;
  g.result = result;
  g.resultValid = true;
  timing_.gradientWallSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-wallStart).count();
  return result;
}
