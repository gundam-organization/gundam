#ifndef GUNDAM_ADDITIVE_RESPONSE_H
#define GUNDAM_ADDITIVE_RESPONSE_H

#include "BinSet.h"
#include "DialInputBuffer.h"

#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

class DialBase;
class Event;
class EventDialCache;
struct ParameterGradient;
class Parameter;
class ParametersManager;
class SampleSet;
namespace GenericToolbox{ class ParallelWorker; }

class AdditiveResponse : public JsonBaseClass {
public:
  void prepare(ParametersManager& parameters_, const SampleSet& samples_);
  void bind(const SampleSet& samples_);
  void clearBindings();
  void apply(SampleSet& samples_, GenericToolbox::ParallelWorker& threadPool_);
  struct BinGradient {
    double sumWeights{0.};
    double varianceTwice{0.};
  };
  void evalGradient(const SampleSet& samples_, const EventDialCache& cache_,
      const std::vector<std::vector<BinGradient>>& binGradients_,
      std::vector<double>& eventScales_, ParameterGradient& gradient_, GenericToolbox::ParallelWorker& threadPool_) const;
  [[nodiscard]] const std::vector<std::string>& getBinningVariables(int sampleIndex_) const;
  [[nodiscard]] int findResponseBin(const Event& event_) const;
  [[nodiscard]] const auto& getParameterIndices() const{ return _parameterIndices_; }
  [[nodiscard]] bool isEnabled() const{ return _isEnabled_; }

protected:
  void configureImpl() override;
  void initializeImpl() override;

private:
  struct Curve {
    int parameterIndex;
    int destination;
    std::shared_ptr<const DialBase> dial;
    double response{0.};
  };
  struct Source {
    std::vector<Curve> curves;
    int yieldIndex{-1};
    std::vector<int> destinations;
    std::vector<int> parameterIndices;
    std::vector<std::pair<int, double>> coefficients;
  };
  using SourceKey = std::pair<int, int>;

  struct WeightedYield {
    double W{0.};
    double varianceW{0.};
  };
  struct SampleResponse {
    std::string name;
    std::string filePath;
    std::string treePath;
    std::string graphBranch;
    std::optional<ConfigUtils::ConfigReader> treeBinning;
    int index;
    std::vector<int> recoBins;
    BinSet binning;
    std::vector<std::string> binningVariables;
    std::vector<std::pair<SourceKey, Source>> sources;
    std::vector<std::vector<int>> responseBinsByRecoBin;
    std::vector<int> yieldIndexByEvent;
    std::vector<std::size_t> boundSources;
    std::vector<WeightedYield> yields;
  };

  struct EvaluationBuffer {
    double Y{1.};
    double sumU{1.};
    std::vector<double> sumRByParameter;
    std::vector<double> diagonalRByParameter;
    std::vector<double> uByDestination;
  };
  [[nodiscard]] std::vector<DialInputBuffer> makeInputs() const;
  void updateChangedCoefficients(const std::vector<bool>& changed_, GenericToolbox::ParallelWorker& threadPool_);
  void updateCoefficients(Source& source_, int sInitial_,
      const std::vector<DialInputBuffer>& inputs_, const std::vector<bool>& changed_, EvaluationBuffer& buffer_) const;
  void evaluateMigration(const Source& source_, int sInitial_, EvaluationBuffer& buffer_) const;
  [[nodiscard]] const SampleResponse* findSample(int sampleIndex_) const;

  bool _isEnabled_{false};
  std::vector<const Parameter*> _parameters_;
  std::vector<double> _lastParameterValues_;

  std::set<std::pair<int, int>> _parameterIndices_;
  std::vector<SampleResponse> _samples_;
};

#endif
