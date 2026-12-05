#ifndef GUNDAM_ADDITIVE_RESPONSE_H
#define GUNDAM_ADDITIVE_RESPONSE_H

#include "ConfigUtils.h"
#include "DialInputBuffer.h"

#include <array>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

class DialBase;
class EventDialCache;
struct ParameterGradient;
class Parameter;
class ParametersManager;
class SampleSet;

class AdditiveResponse : public JsonBaseClass {
public:
  void prepare(ParametersManager& parameters_, SampleSet& samples_);
  void bind(const SampleSet& samples_, const EventDialCache& cache_);
  void removeStorageRequest(SampleSet& samples_) const;
  struct BinGradient {
    double sumWeights{0.};
    double varianceTwice{0.};
  };
  void apply(SampleSet& samples_, const EventDialCache& cache_) const;
  void evalGradient(const EventDialCache& cache_, const std::vector<std::vector<BinGradient>>& binGradients_,
      std::vector<double>& eventScales_, ParameterGradient& gradient_) const;
  [[nodiscard]] const auto& getParameterIndices() const{ return _parameterIndices_; }
  [[nodiscard]] bool isEnabled() const{ return not _filePath_.empty(); }

protected:
  void configureImpl() override;
  void initializeImpl() override;

private:
  struct Curve {
    int parameterIndex;
    int destination;
    std::shared_ptr<const DialBase> dial;
  };
  struct Source {
    std::vector<Curve> curves;
    std::vector<std::size_t> eventIndices;
  };
  struct SampleResponse {
    std::string name;
    int index;
    std::vector<int> recoBins;
    std::map<std::array<int, 4>, Source> sources;
  };

  struct Migration {
    double scale{1.};
    double normalization{1.};
    std::map<int, double> relative;
    std::vector<double> totals;
    std::vector<double> diagonals;
    std::vector<double> responses;
  };
  [[nodiscard]] std::vector<DialInputBuffer> makeInputs() const;
  [[nodiscard]] Migration evaluate(const Source& source_, int origin_,
      const std::vector<DialInputBuffer>& inputs_) const;

  std::string _filePath_;
  std::vector<std::string> _variableNames_;
  std::vector<std::string> _storageRequests_;
  std::vector<double> _trueEdges_;
  std::vector<const Parameter*> _parameters_;

  std::set<std::pair<int, int>> _parameterIndices_;
  std::vector<SampleResponse> _samples_;
};

#endif
