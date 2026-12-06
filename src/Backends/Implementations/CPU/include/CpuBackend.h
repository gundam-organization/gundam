#ifndef GUNDAM_CPU_BACKEND_H
#define GUNDAM_CPU_BACKEND_H

#include "EngineView.h"
#include "BinFactors.h"
#include "NativeDialProgramModel.h"
#include "EventStateCache.h"
#include "PropagationResult.h"
#include "BackendTypes.h"
#include "Backend.h"
#include "CpuBackendProfiler.h"
#include "CpuDialDescriptor.h"
#include "CpuCacheAlignment.h"
#include "CpuWeightProbe.h"
#include "PropagationInputs.h"
#include "GenericToolbox.Time.h"
#include "GenericToolbox.Thread.h"

#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <vector>

namespace Backends {

#define ENUM_NAME CpuWeightScheduling
#define ENUM_FIELDS \
ENUM_FIELD( Fixed, 0 ) \
ENUM_FIELD( Dynamic )
#include "GenericToolbox.MakeEnum.h"

#define ENUM_NAME CpuInputEvaluation
#define ENUM_FIELDS \
ENUM_FIELD( Shared, 0 ) \
ENUM_FIELD( PerDial )
#include "GenericToolbox.MakeEnum.h"

#define ENUM_NAME CpuCacheTraversal
#define ENUM_FIELDS \
ENUM_FIELD( Auto, 0 ) \
ENUM_FIELD( Indexed )
#include "GenericToolbox.MakeEnum.h"

  class CpuBackend : public Backend {
  public:
    CpuBackend() = default;

    [[nodiscard]] std::string getName() const override { return "CPU"; }
    [[nodiscard]] std::vector<std::pair<std::string, std::string>> getMonitorColumns() const override;
    [[nodiscard]] BackendCapabilities getCapabilities() const override;
    [[nodiscard]] PropagationStatus getStatus(const PropagationToken& token_) const override;
    [[nodiscard]] const EngineView& getEngineView() const override { return *_engineView_; }

    void validateLikelihoodGradient() const override;
    [[nodiscard]] std::vector<double> getLikelihoodGradient(const PropagationToken& token_) override;
    void build(const EngineView& engineView_) override;
    void buildShared(std::shared_ptr<const EngineView> engineView_) override;
    void buildWithNativePrograms(std::shared_ptr<const EngineView> engineView_, NativeDialProgramModel nativePrograms_);
    bool releaseHostDialDescriptors(EngineView& view_, bool prepareGradient_) override;
    void updateDataHistograms(std::shared_ptr<const EngineView> engineView_) override;
    PropagationToken requestPropagation(const PropagationInputs& inputs_) override;

    bool isReady(const PropagationToken& token_) const override;
    void wait(const PropagationToken& token_) override;
    void materialize(const PropagationToken& token_, OutputRequest output_) override;
    [[nodiscard]] double getLikelihood(const PropagationToken& token_) const override;
    [[nodiscard]] const std::vector<double>& getEventWeightsHostView(const PropagationToken& token_) const override;
    [[nodiscard]] const std::vector<double>& getHistogramSumsHostView(const PropagationToken& token_) const override;
    [[nodiscard]] const std::vector<double>& getHistogramSumSquaresHostView(const PropagationToken& token_) const override;
    [[nodiscard]] const EventState& getEventStateHostView(const PropagationToken& token_) const override;
    [[nodiscard]] const std::vector<double>& getOutsideSumsHostView(const PropagationToken& token_) const override;
    [[nodiscard]] const std::vector<double>& getOutsideSumSquaresHostView(const PropagationToken& token_) const override;
    [[nodiscard]] BackendTimingSummary getLastTimingSummary() const override { return _lastTiming_; }
    // Diagnostic A/B switch; call only between synchronous propagations.
    void setDiagnosticWeightInterleaving(bool enabled_) { _useInterleavedWeights_ = enabled_; }
    [[nodiscard]] BackendTimingTotals getTimingTotals() const override { return _timingTotals_; }

    // Diagnostic API: call between synchronous propagations. Only the work
    // ranges/kernel selection change; model data and response caches are kept.
    void setDiagnosticWeightScheduling(CpuWeightScheduling scheduling_, std::size_t blocksPerThread_);
    void setDiagnosticWeightCounters(bool enabled_);
    void setDiagnosticWeightWorkers(std::size_t workers_, bool timing_);
    void setDiagnosticCacheTraversal(CpuCacheTraversal traversal_);
    void setDiagnosticInputEvaluation(CpuInputEvaluation evaluation_);
    [[nodiscard]] CpuBackendProfiler::Json getWeightSchedulingDiagnostics() const;
    [[nodiscard]] CpuBackendProfiler::Json getWeightLocalityDiagnostics() const;

  protected:
    void configureImpl() override;

  private:
    void buildImpl(std::shared_ptr<const EngineView> engineView_, NativeDialProgramModel* nativePrograms_);
    using Result = PropagationResult;

    [[nodiscard]] bool isCurrentToken(const PropagationToken& token_) const;
    void initializeThreads();
    void initializeProfiler();
    void initializeDialResponseCache(bool usePreparedPrograms_);
    void initializeCachedInputGroups();
    [[nodiscard]] std::size_t getCachedInputStorageBytes() const;
    void initializeWeightExecution();
    void initializeBinFactorization();
    void initializeWeightScheduling();
    template<bool allResponsesCached, bool useReweightCap, bool dynamicScheduling>
    void calculateEventWeightsKernel(int iThread_);
    void resetResult();
    void updateCachedDialResponses(const PropagationInputs& inputs_);
    void updateCachedDialResponsesThread(int iThread_);
    void calculateEventWeights(Result& result_, const PropagationInputs& inputs_);
    void calculateEventWeightsThread(int iThread_);
    void updateEventState(const PropagationInputs& inputs_);
    void initializeBinning();
    void runEventStateJob(const std::string& jobName_);
    void updateEventVariablesThread(int iThread_);
    void updateEventBinningThread(int iThread_);
    [[nodiscard]] const CompositeOutputGroup* getCompositeOutputGroup(std::size_t program_) const;
    double evalResponse(std::size_t dial_) const;
    template<typename Function> decltype(auto) withDials(Function&& function_) const {
      if( not _compactDials_.empty() ){ return function_(_compactDials_); }
      return function_(_engineView_->propagation.dials);
    }
    void calculateHistograms(Result& result_, const PropagationInputs& inputs_, bool reuseMoments_ = false);
    void initializeAdditiveResponse();
    [[nodiscard]] bool additiveParametersUnchanged(const ParameterSnapshot& parameters_) const;
    void applyAdditiveResponse(Result& result_, const ParameterSnapshot& parameters_);
    [[nodiscard]] std::pair<std::size_t, std::size_t> additiveSourceRange(int thread_) const;
    void validateAdditiveGradient() const;
    struct MomentGradient {
      double sum{0.};
      double varianceTwice{0.};
    };
    [[nodiscard]] std::vector<MomentGradient> calculateAdditiveGradient(
        const std::vector<double>& predictionScales_, const std::vector<double>& uncertaintyScales_,
        std::vector<std::vector<double>>& partials_);
    bool calculateFactoredHistograms(const PropagationInputs& inputs_);
    void ensureEventWeights() const;
    void calculateHistogramsThread(int iThread_);
    void calculateHistogramsFromEvents(Result& result_, const PropagationInputs& inputs_);
    void updateScalarGradient();
    void calculateLikelihood(Result& result_);

    // Each worker writes its own scratch vectors and counters independently.
    struct alignas(cpuDestructiveInterferenceSize) BinningWorker {
      std::vector<std::size_t> candidates{};
      std::vector<std::uint8_t> changedSamples{};
      std::size_t rebinnedEvents{0};
      std::size_t candidatesTested{0};
      std::size_t contributionCount{0};
    };
    std::vector<std::exception_ptr> _workerErrors_{};
    EventState _eventState_{};
    std::vector<BinningIndex> _binningIndices_{};
    std::vector<std::vector<std::size_t>> _reusableBinPositions_{};
    std::vector<BinningWorker> _binningWorkers_{};
    std::vector<std::uint8_t> _validBinning_{};
    EventStateCache _eventStateCache_{};
    std::size_t _cachedContributionCount_{0};
    GenericToolbox::Time::Timer _variableStageTimer_{};
    GenericToolbox::Time::Timer _binningStageTimer_{};
    std::vector<const CompositeOutputGroup*> _compositeOutputGroups_;
    NativeDialProgramModel _nativePrograms_;
    std::shared_ptr<const EngineView> _engineView_{std::make_shared<EngineView>()};
    mutable Result _lastResult_{};
    mutable bool _eventWeightsValid_{true};
    bool _enableBinFactorization_{true};
    bool _residualHistogramsValid_{false};
    BinFactors _binFactors_{};
    std::vector<std::uint32_t> _factoredDials_{};
    struct BinFactorExternalDial {
      std::uint32_t index;
      bool affectsResidual;
    };
    std::vector<BinFactorExternalDial> _binFactorExternalDials_{};
    std::vector<bool> _residualWeightParameters_{};
    std::vector<double> _factorResponses_{}, _residualSums_{}, _residualSquares_{};
    mutable bool _isGradientValidated_{false};
    GenericToolbox::ParallelWorker _threadPool_{};
    Result* _activeResult_{nullptr};
    const PropagationInputs* _activeInputs_{nullptr};
    std::vector<std::vector<std::uint32_t>> _cachedDialsByParameter_{};
    struct MultiInputCacheGroup {
      std::vector<std::size_t> parameters;
      std::vector<std::uint32_t> dials;
      std::size_t inputTransforms{0};
      bool changed{false};
    };
    std::vector<MultiInputCacheGroup> _multiInputCacheGroups_{};
    std::vector<std::uint32_t> _dirtyCachedDialIndices_{};
    std::vector<std::uint8_t> _changedCacheParameters_{};
    CpuCacheTraversal _cacheTraversal_{CpuCacheTraversal::Auto};
    std::size_t _parameterDependentCachedDialCount_{0};
    std::size_t _dirtyCachedDialCount_{0};
    bool _usesLinearCacheTraversal_{false};
    std::vector<double> _cachedDialResponses_{};
    std::vector<std::vector<double>> _compositeScratch_{};
    std::vector<std::vector<double>> _formulaScratch_{};
    std::vector<double> _cachedDialInputs_{};
    struct CachedInputGroup {
      std::size_t firstInput{0};
      double previousValue{0};
      double value{0};
      bool valid{false};
      bool changed{false};
    };
    std::vector<CachedInputGroup> _cachedInputGroups_{};
    std::vector<std::uint32_t> _cachedDialInputGroups_{};
    std::vector<std::vector<std::uint32_t>> _cachedInputGroupsByParameter_{};
    CpuInputEvaluation _inputEvaluation_{CpuInputEvaluation::Shared};
    std::vector<double> _lastParameterValues_{};
    // Compact snapshots, aligned with the producer dial indices built once.
    std::vector<std::size_t> _externalGradientDials_{};
    std::vector<std::uint8_t> _externalGradientPublished_{};
    std::vector<double> _externalGradientResponses_{};
    std::vector<std::vector<double>> _externalDialGradients_{};
    struct ScalarGradient {
      double slope{0.};
      std::uint32_t parameter{std::numeric_limits<std::uint32_t>::max()};
    };
    std::vector<ScalarGradient> _scalarGradients_{};
    std::vector<std::uint32_t> _specialGradientDials_{};
    std::vector<double> _lastScalarGradientParameterValues_{};
    std::vector<std::uint8_t> _isCachedDial_{};
    std::vector<CpuDialDescriptor> _compactDials_{};
    std::vector<std::uint8_t> _isCachedDialResponseValid_{};
    bool _isDialResponseCachePrimed_{false};
    struct AdditiveSourceCache {
      std::size_t firstCurve{0};
      std::size_t firstCoefficient{0};
      bool hasYield{false};
    };
    std::vector<AdditiveSourceCache> _additiveSourceCache_{};
    std::vector<double> _additiveCurveResponses_{}, _additiveCoefficients_{};
    std::vector<double> _lastAdditiveParameterValues_{};
    std::vector<double> _additiveCurveSlopes_{}, _lastAdditiveGradientParameterValues_{};
    struct HistogramMoments {
      double sum{0.};
      double squares{0.};
    };
    std::vector<std::vector<HistogramMoments>> _threadAdditiveDestinations_{};
    std::vector<std::uint32_t> _additiveHistogramSlots_{}, _additivePublishedDials_{};
    bool _additiveMomentsValid_{false};
    std::vector<std::vector<double>> _threadHistogramSums_{};
    std::vector<std::vector<double>> _threadHistogramSumSquares_{};
    GenericToolbox::Time::Timer _cachedDialStageTimer_{};
    GenericToolbox::Time::Timer _eventWeightsStageTimer_{};
    GenericToolbox::Time::Timer _histogramStageTimer_{};
    GenericToolbox::Time::Timer _likelihoodHostTimer_{};
    struct EventRange { std::size_t begin{0}; std::size_t end{0}; std::size_t dialReferences{0}; };
    std::vector<EventRange> _weightRanges_{};
    CpuWeightScheduling _weightScheduling_{CpuWeightScheduling::Dynamic};
    std::size_t _weightBlocksPerThread_{2};
    std::size_t _weightWork_{0};
    std::size_t _diagnosticWeightWorkers_{0};
    bool _diagnosticWeightTiming_{false};
    bool _diagnosticWeightCounters_{false};
    std::vector<std::unique_ptr<CpuWeightProbe>> _weightProbes_{};
    bool _allWeightResponsesCached_{false};
    bool _useInterleavedWeights_{true};
    bool _usesDynamicWeights_{false};
    std::vector<EventRange> _weightBlocks_{};
    alignas(cpuDestructiveInterferenceSize) std::atomic<std::size_t> _nextWeightBlock_{0};
    struct alignas(cpuDestructiveInterferenceSize) WeightWorkerStats {
      std::size_t events{0}, blocks{0}, dialReferences{0};
      double wallSeconds{0};
    };
    std::vector<WeightWorkerStats> _weightWorkerStats_{};
    using WeightJob = void (CpuBackend::*)(int);
    WeightJob _weightJob_{nullptr};
    std::size_t _cachedDialCount_{0};
    bool _requiresEventBinning_{false};
    BackendTimingTotals _timingTotals_{};
    BackendTimingSummary _lastTiming_{};
    std::uint64_t _nextTokenId_{1};
    bool _isBuilt_{false};
    std::string _profileOutputPath_{};
    int _profileSampleInterval_{100};
    int _profileMaxSamples_{200};
    std::unique_ptr<CpuBackendProfiler> _profiler_{};
  };

}

#endif // GUNDAM_CPU_BACKEND_H
