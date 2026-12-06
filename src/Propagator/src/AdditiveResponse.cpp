#include "AdditiveResponse.h"
#include "DialCollection.h"
#include "EventDialCache.h"
#include "ParameterGradient.h"
#include "ParametersManager.h"
#include "RootUtils.h"
#include "SampleSet.h"

#include "Logger.h"
#include "GenericToolbox.Os.h"
#include "GenericToolbox.Thread.h"

#include <TFile.h>
#include <TGraph.h>
#include <TObjString.h>
#include <TTreeReader.h>
#include <TTreeReaderValue.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <optional>

void AdditiveResponse::configureImpl(){
  _config_.clearFields();
  _config_.defineFields({
    {"filePath"},
    {"parameters"},
    {"samples"},
    {"dialType"},
    {"options"},
    {"allowDialExtrapolation"}
  });
  _config_.checkConfiguration();
  _isEnabled_ = true;
}

void AdditiveResponse::prepare(ParametersManager &parameters_, const SampleSet &samples_){
  auto &parameterSets = parameters_.getParameterSetsList();
  for( auto config: _config_.fetchValue<ConfigReader>("parameters").loop() ) {
    config.defineFields({{"name"}, {"parameterSet"}});
    config.checkConfiguration();
    auto setName = config.fetchValue<std::string>("parameterSet");
    auto name = config.fetchValue<std::string>("name");
    auto *set = parameters_.getFitParameterSetPtr(setName);
    LogThrowIf(set == nullptr or not set->isEnabled(), "Unknown or disabled Additive RF parameter set: " << setName);
    auto *parameter = set->getParameterPtr(name);
    LogThrowIf(parameter == nullptr, "Unknown Additive RF parameter: " << name);
    const auto index = int(set - parameterSets.data());
    LogThrowIf(not _parameterIndices_.emplace(index, parameter->getParameterIndex()).second,
               "Duplicate Additive RF parameter: " << name);
    _parameters_.push_back(parameter);
  }

  auto &samples = samples_.getSampleList();
  for( auto config: _config_.fetchValue<ConfigReader>("samples").loop() ) {
    config.defineFields({
      {"name"},
      {"axes"},
      {"binning"},
      {"binnedDialsPath"},
      {"dialsFilePath"},
      {"dialsTreePath"},
      {"dialsBranch"},
      {"dialsBinningDefinition"}
    });
    config.checkConfiguration();
    const auto name = config.fetchValue<std::string>("name");
    auto found = std::find_if(samples.begin(), samples.end(),
                              [&](const Sample &sample_){ return sample_.getName() == name; });
    LogThrowIf(found == samples.end(), "Unknown Additive RF sample: " << name);
    LogThrowIf(
      std::any_of(_samples_.begin(), _samples_.end(), [&](const SampleResponse& sample_){ return sample_.name == name; }
      ),
      "Duplicate Additive RF sample: " << name);
    LogThrowIf(found->isUseDynamicBinning() or found->getHistogram().isBinningResponseEnabled(),
               "Additive RF needs static reco bins in sample " << name);
    std::vector<std::pair<std::string, std::vector<double> > > axes;
    std::size_t count{1};
    for( auto axis: config.loop("axes") ) {
      axis.defineFields({{"name"}, {"edges"}});
      axis.checkConfiguration();
      auto edges = axis.fetchValue<std::vector<double> >("edges");
      LogThrowIf(edges.size() < 2 or not std::all_of(edges.begin(), edges.end(),
                   [](double edge_){ return std::isfinite(edge_); }) or
                 std::adjacent_find(edges.begin(), edges.end(), std::greater_equal<double>{}) != edges.end(),
                 "Invalid Additive RF reco axis in " << name);
      count *= edges.size() - 1;
      axes.emplace_back(axis.fetchValue<std::string>("name"), std::move(edges));
    }
    const auto &bins = found->getHistogram().getBinContextList();
    LogThrowIf(config.hasField("axes") and (axes.empty() or count != bins.size()),
               "Additive RF reco bin count mismatch for " << name);
    std::vector<int> recoBins(bins.size(), -1);
    if( axes.empty() ){ std::iota(recoBins.begin(), recoBins.end(), 0); }
    for( std::size_t i = 0 ; not axes.empty() and i < bins.size() ; ++i ) {
      std::size_t slot{0};
      const auto &bounds = bins[i].getBin().getEdgesList();
      LogThrowIf(bounds.size() != axes.size(), "Additive RF reco bin dimension mismatch for " << name);
      for( const auto &axis: axes ) {
        const auto interval = std::find_if(bounds.begin(), bounds.end(), [&](const auto &bound_){
          return bound_.varName == axis.first;
        });
        LogThrowIf(interval == bounds.end(), "Missing Additive RF reco variable " << axis.first << " in " << name);
        const auto &edges = axis.second;
        const auto low = std::find_if(edges.begin(), edges.end() - 1, [&](double edge_){
          return std::abs(edge_ - interval->min) < 1e-9;
        });
        LogThrowIf(low == edges.end() - 1 or std::abs(*(low + 1) - interval->max) >= 1e-9,
                   "Additive RF reco bin edges mismatch in " << name);
        slot = slot * (edges.size() - 1) + std::size_t(low - edges.begin());
      }
      LogThrowIf(recoBins[slot] != -1, "Duplicate Additive RF reco bin in " << name);
      recoBins[slot] = int(i);
    }
    SampleResponse response{};
    response.name = name;
    auto [filePath, treePath, branch] = RootUtils::parseBinnedDialsPath(config);
    if( config.hasField("binnedDialsPath") or config.hasField("dialsFilePath")
        or config.hasField("dialsTreePath") or config.hasField("dialsBranch") ){
      LogThrowIf(filePath.empty() or treePath.empty() or branch.empty(),
                 "Specify binnedDialsPath or dialsFilePath, dialsTreePath and dialsBranch for Additive RF sample " << name);
    }
    else{
      filePath = _config_.fetchValue<std::string>("filePath", "");
      LogThrowIf(filePath.empty(), "Missing Additive RF binnedDialsPath for " << name);
      treePath = name;
      branch = "graph";
    }
    response.filePath = GenericToolbox::expandEnvironmentVariables(filePath);
    response.treePath = std::move(treePath);
    response.graphBranch = std::move(branch);
    if( config.hasField("dialsBinningDefinition") ){
      LogThrowIf(config.hasField("binning"), "Specify either binning or dialsBinningDefinition in " << name);
      response.treeBinning = config.fetchValue<ConfigReader>("dialsBinningDefinition");
    }
    response.index = found->getIndex();
    response.recoBins = std::move(recoBins);
    response.responseBinsByRecoBin.resize(bins.size());
    if( config.hasField("binning") ) {
      response.binning.setName(name + " Additive RF");
      response.binning.configure(config.fetchValue<ConfigReader>("binning"));
      LogThrowIf(response.binning.getBinList().empty(), "Empty Additive RF binning in " << name);
      for( const auto &bin: response.binning.getBinList() ) {
        for( const auto &edge: bin.getEdgesList() ) {
          LogThrowIf(not std::isfinite(edge.min) or not std::isfinite(edge.max) or edge.min > edge.max,
                     "Invalid Additive RF binning edge for " << edge.varName << " in " << name);
        }
      }
      response.binningVariables = response.binning.buildVariableNameList();
    }
    _samples_.push_back(std::move(response));
  }
}

void AdditiveResponse::initializeImpl(){
  const auto type = _config_.fetchValue<std::string>("dialType", "Spline");
  LogThrowIf(type != "Spline" and type != "Graph", "Additive RF graph payloads support Spline and Graph dials");
  ConfigReader config(JsonType{
    {"dialType", type},
    {"options", _config_.fetchValue<std::string>("options", type == "Spline" ? "not-a-knot" : "")},
    {"allowDialExtrapolation", _config_.fetchValue("allowDialExtrapolation", false)},
    {"dialBranchData", "graph"}
  });
  DialCollection factory(nullptr);
  factory.setSupervisedParameterSetIndex(0);
  // A unity response is a real migration edge, so preserve constant dials.
  factory.setIsCompositeNode(true);
  factory.configure(config);
  for( auto &sample: _samples_ ) {
    std::unique_ptr<TFile> file(TFile::Open(sample.filePath.c_str(), "READ"));
    LogThrowIf(file == nullptr or file->IsZombie(), "Could not open Additive RF file: " << sample.filePath);
    auto *tree = file->Get<TTree>(sample.treePath.c_str());
    LogThrowIf(tree == nullptr, "Missing Additive RF tree " << sample.treePath << " in " << sample.filePath);
    auto &bins = sample.binning.getBinList();
    const auto metadataName = sample.treePath + "_responseBinning";
    const auto *metadata = file->Get<TObjString>(metadataName.c_str());
    if( not bins.empty() ) {
      LogThrowIf(metadata == nullptr, "Missing Additive RF binning metadata " << metadataName);
      const auto definition = JsonType::parse(metadata->GetString().Data());
      LogThrowIf(not definition.is_object(), "Expected an inline binning definition in " << metadataName);
      BinSet tableBinning;
      tableBinning.configure(ConfigReader(definition));
      const auto &tableBins = tableBinning.getBinList();
      LogThrowIf(bins.size() != tableBins.size(), "Additive RF binning metadata mismatch in " << sample.name);
      for( std::size_t i = 0 ; i < bins.size() ; ++i ) {
        const auto &edges = bins[i].getEdgesList();
        const auto &tableEdges = tableBins[i].getEdgesList();
        LogThrowIf(edges.size() != tableEdges.size() or not std::equal(edges.begin(), edges.end(), tableEdges.begin(),
                     [](const Bin::Edges& edge_, const Bin::Edges& other_){
                     return edge_.varName == other_.varName and edge_.min == other_.min and edge_.max == other_.max;
                     }), "Additive RF binning metadata mismatch in " << sample.name << " at response bin " << i);
      }
    } else {
      LogThrowIf(metadata != nullptr,
                 "Configure Additive RF binning in " << sample.name << " to match " << metadataName);
    }
    RootUtils::TreeBinning treeBinning;
    if( sample.treeBinning.has_value() ){ treeBinning.configure(*tree, *sample.treeBinning); }
    const auto responseBinCount = bins.empty() ? 1 : int(bins.size());
    LogThrowIf(tree->GetBranch(sample.graphBranch.c_str()) == nullptr,
               "Missing Additive RF graph branch " << sample.graphBranch << " in " << sample.treePath);
    TTreeReader reader(tree);
    TTreeReaderValue<int> parameter(reader, "parameter");
    std::optional<TTreeReaderValue<int>> responseBin;
    if( treeBinning.empty() and tree->GetBranch("responseBin") != nullptr ){ responseBin.emplace(reader, "responseBin"); }
    LogThrowIf(treeBinning.empty() and not bins.empty() and not responseBin.has_value(),
               "Missing Additive RF responseBin branch in " << sample.treePath);
    TTreeReaderValue<int> origin(reader, "recoBinOrig");
    TTreeReaderValue<int> destination(reader, "recoBinAfter");
    TTreeReaderValue<double> nominal(reader, "nomOrig");
    TTreeReaderValue<TGraph> graph(reader, sample.graphBranch.c_str());
    std::map<RootUtils::TreeBinning::Bounds, int> responseBins;
    std::map<SourceKey, Source> sources;
    RootUtils::TreeBinning::Bounds bounds;
    std::size_t count{0};
    while( reader.Next() ) {
      LogThrowIf(*parameter < 0 or *parameter >= int(_parameters_.size())
                 or *origin < 0 or *origin >= int(sample.recoBins.size())
                 or *destination < 0 or *destination >= int(sample.recoBins.size()) or not std::isfinite(*nominal),
                 "Invalid Additive RF row in " << sample.name);
      int bin = responseBin.has_value() ? **responseBin : 0;
      LogThrowIf(bin < 0 or bin >= responseBinCount, "Invalid Additive RF responseBin in " << sample.treePath);
      if( *nominal == 0. or not _parameters_[*parameter]->isEnabled() ) { continue; }
      if( not treeBinning.empty() ){
        treeBinning.loadEntry(reader.GetCurrentEntry());
        treeBinning.readBounds(reader.GetCurrentEntry(), bounds);
        const auto result = responseBins.try_emplace(bounds, int(bins.size()));
        bin = result.first->second;
        if( result.second ){ bins.push_back(treeBinning.makeBin(bin, bounds)); }
      }
      LogThrowIf(graph->GetN() < 2, "Additive RF graph needs at least two knots");
      for( int index = 0 ; index < graph->GetN() ; ++index ) {
        const double x = graph->GetX()[index], y = graph->GetY()[index];
        LogThrowIf(not std::isfinite(x) or not std::isfinite(y) or (index > 0 and x <= graph->GetX()[index - 1]),
                   "Invalid Additive RF graph in " << sample.name);
      }
      const int sourceBin = sample.recoBins[*origin];
      const int targetBin = sample.recoBins[*destination];
      auto source = sources.try_emplace({sourceBin, bin});
      if( source.second ) { sample.responseBinsByRecoBin[sourceBin].push_back(bin); }
      auto &curves = source.first->second.curves;
      LogThrowIf(std::any_of(curves.begin(), curves.end(), [&](const Curve& curve_){
                   return curve_.parameterIndex == *parameter and curve_.destination == targetBin;
                   }), "Duplicate Additive RF curve in " << sample.name);
      auto dial = factory.makeDial(graph.Get());
      LogThrowIf(dial == nullptr, "Could not create Additive RF dial in " << sample.name);
      curves.push_back({*parameter, targetBin, std::move(dial)});
      ++count;
    }
    LogThrowIf(reader.GetEntryStatus() != TTreeReader::kEntryBeyondEnd,
               "Could not read Additive RF tree " << sample.name);
    if( not treeBinning.empty() ){
      sample.binning.checkBinning();
      sample.binningVariables = sample.binning.buildVariableNameList();
    }
    // Retain bin order for deterministic histogram updates and traverse groups contiguously.
    sample.sources.reserve(sources.size());
    for( auto &[key, source]: sources ){ sample.sources.emplace_back(key, std::move(source)); }
    LogInfo << "Loaded " << count << " Additive RF curves for " << sample.name << std::endl;
  }
}

const AdditiveResponse::SampleResponse *AdditiveResponse::findSample(int sampleIndex_) const{
  const auto found = std::find_if(_samples_.begin(), _samples_.end(),
                                  [&](const SampleResponse &sample_){ return sample_.index == sampleIndex_; });
  return found == _samples_.end() ? nullptr : &*found;
}

const std::vector<std::string> &AdditiveResponse::getBinningVariables(int sampleIndex_) const{
  static const std::vector<std::string> empty;
  const auto *sample = findSample(sampleIndex_);
  return sample == nullptr or sample->sources.empty() ? empty : sample->binningVariables;
}

int AdditiveResponse::findResponseBin(const Event &event_) const{
  const auto &indices = event_.getIndices();
  const auto *sample = findSample(indices.sample);
  if( sample == nullptr or indices.bin < 0 ) { return -1; }
  const auto &candidates = sample->responseBinsByRecoBin.at(indices.bin);
  if( candidates.empty() ) { return -1; }
  const auto &bins = sample->binning.getBinList();
  if( bins.empty() ) { return 0; }
  const auto &variables = event_.getVariables();
  for( const auto &name: sample->binningVariables ) {
    if( not std::isfinite(variables.fetchVariable(name).getVarAsDouble()) ) { return -1; }
  }
  for( const int bin: candidates ) {
    if( variables.isInBin(bins[bin]) ) { return bin; }
  }
  return -1;
}

void AdditiveResponse::clearBindings(){
  _lastParameterValues_.clear();
  for( auto &response: _samples_ ){
    response.yieldIndexByEvent.clear();
    response.boundSources.clear();
    response.yields.clear();
  }
}

void AdditiveResponse::bind(const SampleSet &samples_){
  clearBindings();
  for( auto &response: _samples_ ){
    const auto &sample = samples_.getSampleList().at(response.index);
    LogThrowIf(sample.isUseDynamicBinning(),
               "Additive RF cannot be combined with variable responses in " << response.name);
    for( auto &[key, source]: response.sources ){ source.yieldIndex = -1; }
    const auto &events = sample.getEventList();
    response.yieldIndexByEvent.assign(events.size(), -1);
    for( std::size_t i = 0 ; i < events.size() ; ++i ){
      const auto &indices = events[i].getIndices();
      if( indices.additiveResponseBin < 0 ){ continue; }
      const SourceKey key{indices.bin, indices.additiveResponseBin};
      auto found = std::lower_bound(response.sources.begin(), response.sources.end(), key,
                                    [](const auto &entry_, const SourceKey &key_){ return entry_.first < key_; });
      if( found == response.sources.end() or found->first != key ){ continue; }
      auto &source = found->second;
      if( source.yieldIndex < 0 ){
        source.yieldIndex = int(response.boundSources.size());
        response.boundSources.push_back(found - response.sources.begin());
      }
      response.yieldIndexByEvent[i] = source.yieldIndex;
    }
    std::sort(response.boundSources.begin(), response.boundSources.end());
    for( auto index: response.boundSources ){
      auto &[key, source] = response.sources[index];
      if( not source.destinations.empty() ){ continue; }
      source.destinations.reserve(source.curves.size() + 1);
      source.destinations.push_back(key.first);
      for( const auto &curve: source.curves ){
        source.destinations.push_back(curve.destination);
        auto position = std::lower_bound(source.parameterIndices.begin(), source.parameterIndices.end(),
                                         curve.parameterIndex);
        if( position == source.parameterIndices.end() or *position != curve.parameterIndex ){
          source.parameterIndices.insert(position, curve.parameterIndex);
        }
      }
      std::sort(source.destinations.begin(), source.destinations.end());
      source.destinations.erase(std::unique(source.destinations.begin(), source.destinations.end()),
                                source.destinations.end());
    }
  }
}

std::vector<DialInputBuffer> AdditiveResponse::makeInputs() const{
  std::vector<DialInputBuffer> inputs(_parameters_.size());
  for( std::size_t i = 0 ; i < _parameters_.size() ; ++i ) {
    inputs[i].setInputValues({_parameters_[i]->getParameterValue()});
  }
  return inputs;
}

void AdditiveResponse::updateCoefficients(Source &source_, int sInitial_,
                                          const std::vector<DialInputBuffer> &inputs_,
                                          const std::vector<bool> &changed_, EvaluationBuffer &buffer_) const{
  for( auto &curve: source_.curves ){
    if( changed_[curve.parameterIndex] ){ curve.response = curve.dial->evalResponse(inputs_[curve.parameterIndex]); }
  }
  evaluateMigration(source_, sInitial_, buffer_);
  source_.coefficients.clear();
  if( buffer_.Y <= 0. ){
    source_.coefficients.emplace_back(sInitial_, buffer_.Y);
    return;
  }
  source_.coefficients.reserve(source_.destinations.size());
  for( int sDestination: source_.destinations ){
    source_.coefficients.emplace_back(sDestination, buffer_.Y * buffer_.uByDestination[sDestination] / buffer_.sumU);
  }
}

namespace {
  constexpr double migrationEpsilon{1e-4};
}

void AdditiveResponse::evaluateMigration(const Source &source_, int sInitial_, EvaluationBuffer &buffer_) const{
  buffer_.sumRByParameter.assign(_parameters_.size(), 0.);
  buffer_.diagonalRByParameter.assign(_parameters_.size(), 0.);
  for( const auto &curve: source_.curves ){
    const int p = curve.parameterIndex;
    buffer_.sumRByParameter[p] += curve.response;
    if( curve.destination == sInitial_ ){ buffer_.diagonalRByParameter[p] = std::max(0., curve.response); }
  }
  buffer_.Y = 1.;
  for( int p: source_.parameterIndices ){ buffer_.Y *= std::max(0., buffer_.sumRByParameter[p]); }
  if( buffer_.Y <= 0. ){ return; }

  auto &u = buffer_.uByDestination;
  for( int sDestination: source_.destinations ){ u[sDestination] = 0.; }
  u[sInitial_] = 1.;
  for( const auto &curve: source_.curves ){
    if( curve.destination != sInitial_ ){
      u[curve.destination] += curve.response / (buffer_.diagonalRByParameter[curve.parameterIndex] + migrationEpsilon);
    }
  }
  buffer_.sumU = 0.;
  for( int sDestination: source_.destinations ){
    u[sDestination] = std::max(0., u[sDestination]);
    buffer_.sumU += u[sDestination];
  }
}

void AdditiveResponse::updateChangedCoefficients(const std::vector<bool> &changed_,
                                                 GenericToolbox::ParallelWorker &threadPool_){
  struct CoefficientJob {
    Source* source;
    int sInitial;
    std::size_t curveOffset;
  };
  std::vector<CoefficientJob> jobs;
  std::size_t curveCount{0};
  for( auto &response: _samples_ ){
    for( auto index: response.boundSources ){
      auto &[key, source] = response.sources[index];
      if( not std::any_of(source.parameterIndices.begin(), source.parameterIndices.end(),
                          [&](int p){ return changed_[p]; }) ){ continue; }
      jobs.push_back({&source, key.first, curveCount});
      curveCount += source.curves.size();
    }
  }
  if( jobs.empty() ){ return; }

  const auto inputs = makeInputs();
  const int threads = threadPool_.getNbThreads();
  auto update = [&](int thread_){
    auto first = jobs.cbegin();
    auto last = jobs.cend();
    if( thread_ >= 0 ){
      // The number of curves is a better estimate of work than the number of source groups.
      const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(thread_, threads, curveCount);
      auto compareOffset = [](const CoefficientJob &job_, std::size_t offset_){ return job_.curveOffset < offset_; };
      first = std::lower_bound(first, last, bounds.beginIndex, compareOffset);
      last = std::lower_bound(first, last, bounds.endIndex, compareOffset);
    }
    EvaluationBuffer buffer;
    for( auto job = first ; job != last ; ++job ){
      auto &source = *job->source;
      const auto requiredBins = std::size_t(source.destinations.back()) + 1;
      if( buffer.uByDestination.size() < requiredBins ){ buffer.uByDestination.resize(requiredBins); }
      updateCoefficients(source, job->sInitial, inputs, changed_, buffer);
    }
  };
  if( threads == 1 or jobs.size() == 1 ){ update(-1); }
  else{ threadPool_.runJob(update); }
}

void AdditiveResponse::apply(SampleSet &samples_, GenericToolbox::ParallelWorker &threadPool_){
  // Event weights can change independently of the migration parameters.
  const bool parametersChanged = not std::equal(
      _parameters_.begin(), _parameters_.end(), _lastParameterValues_.begin(), _lastParameterValues_.end(),
      [](const Parameter* parameter_, double value_){ return parameter_->getParameterValue() == value_; });
  if( parametersChanged ){
    std::vector<bool> changed(_parameters_.size());
    for( std::size_t p = 0 ; p < _parameters_.size() ; ++p ){
      changed[p] = _lastParameterValues_.empty() or _parameters_[p]->getParameterValue() != _lastParameterValues_[p];
    }
    _lastParameterValues_.clear();
    updateChangedCoefficients(changed, threadPool_);
  }
  std::vector<double> variances;
  for( auto &response: _samples_ ) {
    if( response.boundSources.empty() ){ continue; }
    auto &sample = samples_.getSampleList().at(response.index);
    auto &contents = sample.getHistogram().getBinContentList();

    // Read event weights in sample storage order, accumulating into compact source-group bins.
    auto &yields = response.yields;
    yields.assign(response.boundSources.size(), {});
    variances.assign(contents.size(), 0.);
    for( auto &content: contents ){ content.sumWeights = 0.; }
    const auto &events = sample.getEventList();
    LogThrowIf(events.size() != response.yieldIndexByEvent.size(),
               "Additive RF bindings no longer match the event list for " << response.name);
    for( std::size_t i = 0 ; i < events.size() ; ++i ){
      const int yieldIndex = response.yieldIndexByEvent[i];
      const double weight = events[i].getEventWeight();
      if( yieldIndex < 0 ){
        // Accumulate unmigrated events directly to preserve small incoming yields.
        const int bin = events[i].getIndices().bin;
        if( bin >= 0 ){
          contents[bin].sumWeights += weight;
          variances[bin] += weight * weight;
        }
        continue;
      }
      auto &yield = yields[yieldIndex];
      yield.W += weight;
      yield.varianceW += weight * weight;
    }
    for( auto index: response.boundSources ){
      const auto &source = response.sources[index].second;
      const auto &[W, varianceW] = yields[source.yieldIndex];
      for( const auto &[sDestination, M]: source.coefficients ) {
        contents[sDestination].sumWeights += M * W;
        variances[sDestination] += M * M * varianceW;
      }
    }
    for( std::size_t bin = 0 ; bin < contents.size() ; ++bin ) {
      contents[bin].sqrtSumSqWeights = std::sqrt(std::max(0., variances[bin]));
    }
  }
  if( parametersChanged ){
    _lastParameterValues_.resize(_parameters_.size());
    std::transform(_parameters_.begin(), _parameters_.end(), _lastParameterValues_.begin(),
                   [](const Parameter* parameter_){ return parameter_->getParameterValue(); });
  }
}

void AdditiveResponse::evalGradient(const SampleSet& samples_, const EventDialCache& cache_,
    const std::vector<std::vector<BinGradient>>& binGradients_,
    std::vector<double>& eventScales_, ParameterGradient& gradient_, GenericToolbox::ParallelWorker& threadPool_) const{
  const auto inputs = makeInputs();
  const auto &samples = samples_.getSampleList();
  struct EventScale {
    double weight{0.};
    double variance{0.};
  };
  struct GradientJob {
    const SampleResponse* response;
    std::size_t sourceIndex;
    std::size_t curveOffset;
  };
  std::vector<const SampleResponse*> responses(samples.size(), nullptr);
  std::vector<std::vector<EventScale>> sourceScales(samples.size());
  std::vector<GradientJob> jobs;
  std::size_t curveCount{0};
  for( const auto &response: _samples_ ){
    if( binGradients_.at(response.index).empty() or response.boundSources.empty() ){ continue; }
    responses[response.index] = &response;
    sourceScales[response.index].resize(response.boundSources.size());
    for( auto index: response.boundSources ){
      jobs.push_back({&response, index, curveCount});
      curveCount += response.sources[index].second.curves.size();
    }
  }
  if( jobs.empty() ){ return; }

  std::vector<bool> requested;
  requested.reserve(_parameters_.size());
  for( const auto* parameter: _parameters_ ){ requested.push_back(gradient_.values.count(parameter) != 0); }
  const int threads = threadPool_.getNbThreads();
  std::vector<std::vector<double>> partials(threads, std::vector<double>(_parameters_.size(), 0.));
  const auto &eventCache = cache_.getCache();
  auto evaluateSources = [&](int thread_){
    auto &partial = partials[thread_];
    const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(thread_, threads, curveCount);
    auto compareOffset = [](const GradientJob &job_, std::size_t offset_){ return job_.curveOffset < offset_; };
    const auto first = std::lower_bound(jobs.cbegin(), jobs.cend(), bounds.beginIndex, compareOffset);
    const auto last = std::lower_bound(first, jobs.cend(), bounds.endIndex, compareOffset);
    EvaluationBuffer migration;
    std::vector<double> coefficientGradients;
    std::vector<double> diagonalGradients;
    for( auto job = first; job != last; ++job ){
      const auto &response = *job->response;
      const auto &binGradients = binGradients_[response.index];
      const auto &[key, source] = response.sources[job->sourceIndex];
      const int sInitial = key.first;
      auto &scales = sourceScales[response.index][source.yieldIndex];
      const auto &[W, varianceW] = response.yields[source.yieldIndex];
      coefficientGradients.resize(binGradients.size());
      for( const auto &[sDestination, M]: source.coefficients ){
        const auto &bin = binGradients[sDestination];
        scales.weight += bin.sumWeights * M;
        scales.variance += bin.varianceTwice * M * M;
        coefficientGradients[sDestination] = bin.sumWeights * W + bin.varianceTwice * M * varianceW;
      }

      if( not std::any_of(source.parameterIndices.begin(), source.parameterIndices.end(),
                          [&](int p){ return requested[p]; }) ){ continue; }
      migration.uByDestination.resize(binGradients.size());
      evaluateMigration(source, sInitial, migration);
      // At clipping boundaries, differentiate the inactive branch.
      if( migration.Y <= 0. ){ continue; }
      double yieldGradient{0.};
      for( int sDestination: source.destinations ){
        yieldGradient += (migration.uByDestination[sDestination] / migration.sumU)
                         * coefficientGradients[sDestination];
      }
      diagonalGradients.assign(_parameters_.size(), 0.);
      for( const auto &curve: source.curves ){
        const int p = curve.parameterIndex;
        if( not requested[p] ){ continue; }
        double derivative = yieldGradient * migration.Y / migration.sumRByParameter[p];
        const int sDestination = curve.destination;
        if( sDestination != sInitial and migration.uByDestination[sDestination] > 0. ){
          const double relativeGradient = migration.Y / migration.sumU
                                          * (coefficientGradients[sDestination] - yieldGradient);
          const double denominator = migration.diagonalRByParameter[p] + migrationEpsilon;
          derivative += relativeGradient / denominator;
          diagonalGradients[p] -= relativeGradient * curve.response / (denominator * denominator);
        }
        LogThrowIf(not curve.dial->hasAnalyticGradient(),
                   "Analytic gradient is unavailable for Additive RF dial " << curve.dial->getDialTypeName());
        partial[p] += derivative * curve.dial->evalGradient(inputs[p], 0);
      }
      for( const auto &curve: source.curves ){
        const int p = curve.parameterIndex;
        if( curve.destination == sInitial and diagonalGradients[p] != 0. and migration.diagonalRByParameter[p] > 0. ){
          partial[p] += diagonalGradients[p] * curve.dial->evalGradient(inputs[p], 0);
        }
      }
    }
  };
  threadPool_.runJob(evaluateSources);

  // Reference-cache events point into the corresponding sample's event list.
  std::vector<const Event*> firstEvents;
  firstEvents.reserve(samples.size());
  for( const auto &sample: samples ){ firstEvents.push_back(sample.getEventList().data()); }
  threadPool_.runJob([&](int thread_){
    const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(thread_, threads, eventCache.size());
    for( auto i = bounds.beginIndex; i < bounds.endIndex; ++i ){
      const auto* event = eventCache[i].event;
      if( event == nullptr ){ continue; }
      const int sample = event->getIndices().sample;
      if( sample < 0 or std::size_t(sample) >= responses.size() or responses[sample] == nullptr ){ continue; }
      const auto offset = event - firstEvents[sample];
      const int index = responses[sample]->yieldIndexByEvent[offset];
      if( index < 0 ){ continue; }
      const auto &scales = sourceScales[sample][index];
      eventScales_[i] = scales.weight + scales.variance * event->getEventWeight();
    }
  });
  for( const auto &partial: partials ){
    for( std::size_t p = 0; p < partial.size(); ++p ){
      if( requested[p] ){ gradient_.addValue(_parameters_[p], partial[p]); }
    }
  }
}
