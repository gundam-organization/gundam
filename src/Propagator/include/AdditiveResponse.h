#ifndef GUNDAM_ADDITIVE_RESPONSE_H
#define GUNDAM_ADDITIVE_RESPONSE_H

#include "BinSet.h"
#include "DialInputBuffer.h"

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

class DialBase;
class Event;
class EventDialCache;
class Parameter;
class ParametersManager;
class SampleSet;

class AdditiveResponse : public JsonBaseClass {
public:
  void prepare(ParametersManager& parameters_, const SampleSet& samples_);
  void bind(const SampleSet& samples_, const EventDialCache& cache_);
  void apply(SampleSet& samples_, const EventDialCache& cache_) const;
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
  };
  struct Source {
    std::vector<Curve> curves;
    std::vector<std::size_t> eventIndices;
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
    std::map<std::pair<int, int>, Source> sources;
    std::vector<std::vector<int>> responseBinsByRecoBin;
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
  [[nodiscard]] const SampleResponse* findSample(int sampleIndex_) const;

  bool _isEnabled_{false};
  std::vector<const Parameter*> _parameters_;

  std::set<std::pair<int, int>> _parameterIndices_;
  std::vector<SampleResponse> _samples_;
};

#endif
