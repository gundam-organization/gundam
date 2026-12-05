#include "AdditiveResponse.h"
#include "DialCollection.h"
#include "EventDialCache.h"
#include "ParametersManager.h"
#include "RootUtils.h"
#include "SampleSet.h"

#include "Logger.h"
#include "GenericToolbox.Utils.h"
#include "GenericToolbox.Root.h"

#include <TFile.h>
#include <TGraph.h>
#include <TObjString.h>
#include <TTreeReader.h>
#include <TTreeReaderValue.h>

#include <algorithm>
#include <cmath>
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
      const auto &bounds = bins[i].bin.getEdgesList();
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
    if( config.hasField("binnedDialsPath") ){
      const auto path = config.fetchValue<std::string>("binnedDialsPath");
      const auto source = GenericToolbox::parseRootObjectPath(path);
      const auto separator = source.objectPath.rfind(':');
      LogThrowIf(not source.hasObjectPath or separator == std::string::npos or separator == 0
                 or separator + 1 == source.objectPath.size(),
                 "binnedDialsPath must use file.root:tree:branch syntax: " << path);
      response.filePath = source.filePath;
      response.treePath = source.objectPath.substr(0, separator);
      response.graphBranch = source.objectPath.substr(separator + 1);
    }
    else{
      response.filePath = _config_.fetchValue<std::string>("filePath", "");
      LogThrowIf(response.filePath.empty(), "Missing Additive RF binnedDialsPath for " << name);
      response.treePath = name;
      response.graphBranch = "graph";
    }
    response.filePath = GenericToolbox::expandEnvironmentVariables(response.filePath);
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
      auto source = sample.sources.try_emplace({sourceBin, bin});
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

void AdditiveResponse::bind(const SampleSet &samples_, const EventDialCache &cache_){
  for( auto &response: _samples_ ) {
    const auto &sample = samples_.getSampleList().at(response.index);
    LogThrowIf(sample.isUseDynamicBinning(),
               "Additive RF cannot be combined with variable responses in " << response.name);
    for( auto &entry: response.sources ) { entry.second.eventIndices.clear(); }
  }
  for( std::size_t index = 0 ; index < cache_.getCache().size() ; ++index ) {
    const auto *event = cache_.getCache()[index].event;
    if( event == nullptr or event->getIndices().additiveResponseBin < 0 ) { continue; }
    const auto &indices = event->getIndices();
    auto response = std::find_if(_samples_.begin(), _samples_.end(),
                                 [&](const SampleResponse &sample_){ return sample_.index == indices.sample; });
    if( response == _samples_.end() ) { continue; }
    auto source = response->sources.find({indices.bin, indices.additiveResponseBin});
    if( source != response->sources.end() ) { source->second.eventIndices.push_back(index); }
  }
}

std::vector<DialInputBuffer> AdditiveResponse::makeInputs() const{
  std::vector<DialInputBuffer> inputs(_parameters_.size());
  for( std::size_t i = 0 ; i < _parameters_.size() ; ++i ) {
    inputs[i].setInputValues({_parameters_[i]->getParameterValue()});
  }
  return inputs;
}

AdditiveResponse::Migration AdditiveResponse::evaluate(const Source &source_, int origin_,
                                                       const std::vector<DialInputBuffer> &inputs_) const{
  Migration migration;
  migration.totals.assign(_parameters_.size(), 0.);
  migration.diagonals.assign(_parameters_.size(), 0.);
  migration.responses.reserve(source_.curves.size());
  std::vector<bool> active(_parameters_.size(), false);
  for( const auto &curve: source_.curves ) {
    const int parameter = curve.parameterIndex;
    const double value = curve.dial->evalResponse(inputs_[parameter]);
    migration.responses.push_back(value);
    active[parameter] = true;
    migration.totals[parameter] += value;
    if( curve.destination == origin_ ) { migration.diagonals[parameter] = std::max(0., value); }
  }
  for( std::size_t i = 0 ; i < active.size() ; ++i ) {
    if( active[i] ) { migration.scale *= std::max(0., migration.totals[i]); }
  }

  migration.relative.emplace(origin_, 1.);
  if( migration.scale <= 0. ) { return migration; }
  for( std::size_t i = 0 ; i < source_.curves.size() ; ++i ) {
    const auto &curve = source_.curves[i];
    if( curve.destination != origin_ ) {
      migration.relative[curve.destination] +=
          migration.responses[i] / (migration.diagonals[curve.parameterIndex] + 1e-4);
    }
  }
  migration.normalization = 0.;
  for( auto &destination: migration.relative ) {
    destination.second = std::max(0., destination.second);
    migration.normalization += destination.second;
  }
  return migration;
}

void AdditiveResponse::apply(SampleSet &samples_, const EventDialCache &cache_) const{
  const auto inputs = makeInputs();
  for( const auto &response: _samples_ ) {
    auto &contents = samples_.getSampleList().at(response.index).getHistogram().getBinContentList();
    std::vector<double> variances(contents.size());
    for( std::size_t bin = 0 ; bin < contents.size() ; ++bin ) {
      variances[bin] = std::pow(contents[bin].sqrtSumSqWeights, 2);
    }
    for( const auto &[key, source]: response.sources ) {
      if( source.eventIndices.empty() ) { continue; }
      const auto &[origin, responseBin] = key;
      const auto migration = evaluate(source, origin, inputs);
      double sum{0.}, variance{0.};
      for( auto index: source.eventIndices ) {
        const double weight = cache_.getCache()[index].event->getEventWeight();
        sum += weight;
        variance += weight * weight;
      }
      contents[origin].sumWeights -= sum;
      variances[origin] -= variance;
      for( const auto &destination: migration.relative ) {
        const double coefficient = migration.scale * destination.second / migration.normalization;
        contents[destination.first].sumWeights += coefficient * sum;
        variances[destination.first] += coefficient * coefficient * variance;
      }
    }
    for( std::size_t bin = 0 ; bin < contents.size() ; ++bin ) {
      contents[bin].sqrtSumSqWeights = std::sqrt(std::max(0., variances[bin]));
    }
  }
}
