#include "AdditiveResponse.h"
#include "DialCollection.h"
#include "EventDialCache.h"
#include "ParameterGradient.h"
#include "ParametersManager.h"
#include "SampleSet.h"

#include "Logger.h"
#include "GenericToolbox.Utils.h"

#include <TFile.h>
#include <TGraph.h>
#include <TTreeReader.h>
#include <TTreeReaderValue.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

void AdditiveResponse::configureImpl(){
  _config_.clearFields();
  _config_.defineFields({{"filePath"}, {"eventVariables"}, {"trueEnergyEdges"}, {"parameters"}, {"samples"}, {"dialType"}, {"options"}, {"allowDialExtrapolation"}});
  _config_.checkConfiguration();
  _filePath_ = _config_.fetchValue<std::string>("filePath");
  LogThrowIf(_filePath_.empty(), "Additive RF filePath is empty");
  _variableNames_ = _config_.fetchValue<std::vector<std::string>>("eventVariables");
  _trueEdges_ = _config_.fetchValue<std::vector<double>>("trueEnergyEdges");
  LogThrowIf(_variableNames_.size() != 3, "Additive RF requires channel, category and true energy variables, in that order");
  LogThrowIf(_trueEdges_.size() < 2 or not std::all_of(_trueEdges_.begin(), _trueEdges_.end(),
      [](double edge_){ return std::isfinite(edge_); }) or
      std::adjacent_find(_trueEdges_.begin(), _trueEdges_.end(), std::greater_equal<double>{}) != _trueEdges_.end(),
      "Invalid Additive RF true-energy binning");
}

void AdditiveResponse::prepare(ParametersManager& parameters_, SampleSet& samples_){
  auto& parameterSets = parameters_.getParameterSetsList();
  for( auto config : _config_.fetchValue<ConfigReader>("parameters").loop() ){
    config.defineFields({{"name"}, {"parameterSet"}});
    config.checkConfiguration();
    auto setName = config.fetchValue<std::string>("parameterSet");
    auto name = config.fetchValue<std::string>("name");
    auto* set = parameters_.getFitParameterSetPtr(setName);
    LogThrowIf(set == nullptr or not set->isEnabled(), "Unknown or disabled Additive RF parameter set: " << setName);
    auto* parameter = set->getParameterPtr(name);
    LogThrowIf(parameter == nullptr, "Unknown Additive RF parameter: " << name);
    const auto index = int(set - parameterSets.data());
    LogThrowIf(not _parameterIndices_.emplace(index, parameter->getParameterIndex()).second,
        "Duplicate Additive RF parameter: " << name);
    _parameters_.push_back(parameter);
  }

  auto& samples = samples_.getSampleList();
  for( auto config : _config_.fetchValue<ConfigReader>("samples").loop() ){
    config.defineFields({{"name"}, {"axes"}});
    config.checkConfiguration();
    const auto name = config.fetchValue<std::string>("name");
    auto found = std::find_if(samples.begin(), samples.end(), [&](const Sample& sample_){ return sample_.getName() == name; });
    LogThrowIf(found == samples.end(), "Unknown Additive RF sample: " << name);
    LogThrowIf(std::any_of(_samples_.begin(), _samples_.end(), [&](const SampleResponse& sample_){ return sample_.name == name; }),
        "Duplicate Additive RF sample: " << name);
    LogThrowIf(found->isUseDynamicBinning() or found->getHistogram().isBinningResponseEnabled(),
        "Additive RF needs static reco bins in sample " << name);
    std::vector<std::pair<std::string, std::vector<double>>> axes;
    std::size_t count{1};
    for( auto axis : config.fetchValue<ConfigReader>("axes").loop() ){
      axis.defineFields({{"name"}, {"edges"}});
      axis.checkConfiguration();
      auto edges = axis.fetchValue<std::vector<double>>("edges");
      LogThrowIf(edges.size() < 2 or not std::all_of(edges.begin(), edges.end(),
          [](double edge_){ return std::isfinite(edge_); }) or
          std::adjacent_find(edges.begin(), edges.end(), std::greater_equal<double>{}) != edges.end(),
          "Invalid Additive RF reco axis in " << name);
      count *= edges.size() - 1;
      axes.emplace_back(axis.fetchValue<std::string>("name"), std::move(edges));
    }
    const auto& bins = found->getHistogram().getBinContextList();
    LogThrowIf(axes.empty() or count != bins.size(), "Additive RF reco bin count mismatch for " << name);
    std::vector<int> recoBins(count, -1);
    for( std::size_t i = 0; i < count; ++i ){
      std::size_t slot{0};
      const auto& bounds = bins[i].getBin().getEdgesList();
      LogThrowIf(bounds.size() != axes.size(), "Additive RF reco bin dimension mismatch for " << name);
      for( const auto& axis : axes ){
        const auto interval = std::find_if(bounds.begin(), bounds.end(), [&](const auto& bound_){
          return bound_.varName == axis.first;
        });
        LogThrowIf(interval == bounds.end(), "Missing Additive RF reco variable " << axis.first << " in " << name);
        const auto& edges = axis.second;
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
    _samples_.push_back({name, int(found - samples.begin()), std::move(recoBins), {}});
  }
  for( const auto& name : _variableNames_ ){
    auto& available = samples_.getEventVariableNameList();
    if( std::find(available.begin(), available.end(), name) != available.end() ){ continue; }
    available.push_back(name);
    _storageRequests_.push_back(name);
  }
}

void AdditiveResponse::removeStorageRequest(SampleSet& samples_) const{
  auto& names = samples_.getEventVariableNameList();
  for( const auto& name : _storageRequests_ ){
    names.erase(std::remove(names.begin(), names.end(), name), names.end());
  }
}

void AdditiveResponse::initializeImpl(){
  const auto type = _config_.fetchValue<std::string>("dialType", "Spline");
  LogThrowIf(type != "Spline" and type != "Graph", "Additive RF graph payloads support Spline and Graph dials");
  ConfigReader config(JsonType{
      {"dialType", type},
      {"options", _config_.fetchValue<std::string>("options", type == "Spline" ? "not-a-knot" : "")},
      {"allowDialExtrapolation", _config_.fetchValue("allowDialExtrapolation", false)},
      {"dialBranchData", "graph"}});
  DialCollection factory(nullptr);
  factory.setSupervisedParameterSetIndex(0);
  // A unity response is a real migration edge, so preserve constant dials.
  factory.setIsCompositeNode(true);
  factory.configure(config);
  std::unique_ptr<TFile> file(TFile::Open(_filePath_.c_str(), "READ"));
  LogThrowIf(file == nullptr or file->IsZombie(), "Could not open Additive RF file: " << _filePath_);
  for( auto& sample : _samples_ ){
    auto* tree = file->Get<TTree>(sample.name.c_str());
    LogThrowIf(tree == nullptr, "Missing Additive RF tree for " << sample.name);
    TTreeReader reader(tree);
    TTreeReaderValue<int> parameter(reader, "parameter");
    TTreeReaderValue<int> channel(reader, "channel");
    TTreeReaderValue<int> category(reader, "category");
    TTreeReaderValue<int> trueBin(reader, "trueBin");
    TTreeReaderValue<int> origin(reader, "recoBinOrig");
    TTreeReaderValue<int> destination(reader, "recoBinAfter");
    TTreeReaderValue<double> nominal(reader, "nomOrig");
    TTreeReaderValue<TGraph> graph(reader, "graph");
    std::size_t count{0};
    while( reader.Next() ){
      LogThrowIf(*parameter < 0 or *parameter >= int(_parameters_.size()) or *trueBin < 0
          or *trueBin >= int(_trueEdges_.size()) - 1 or *origin < 0 or *origin >= int(sample.recoBins.size())
          or *destination < 0 or *destination >= int(sample.recoBins.size()) or not std::isfinite(*nominal),
          "Invalid Additive RF row in " << sample.name);
      if( *nominal == 0. or not _parameters_[*parameter]->isEnabled() ){ continue; }
      LogThrowIf(graph->GetN() < 2, "Additive RF graph needs at least two knots");
      for( int index = 0; index < graph->GetN(); ++index ){
        const double x = graph->GetX()[index], y = graph->GetY()[index];
        LogThrowIf(not std::isfinite(x) or not std::isfinite(y) or (index > 0 and x <= graph->GetX()[index - 1]),
            "Invalid Additive RF graph in " << sample.name);
      }
      const int sourceBin = sample.recoBins[*origin];
      const int targetBin = sample.recoBins[*destination];
      auto& curves = sample.sources[{*channel, *category, *trueBin, sourceBin}].curves;
      LogThrowIf(std::any_of(curves.begin(), curves.end(), [&](const Curve& curve_){
        return curve_.parameterIndex == *parameter and curve_.destination == targetBin;
      }), "Duplicate Additive RF curve in " << sample.name);
      auto dial = factory.makeDial(graph.Get());
      LogThrowIf(dial == nullptr, "Could not create Additive RF dial in " << sample.name);
      curves.push_back({*parameter, targetBin, std::move(dial)});
      ++count;
    }
    LogThrowIf(reader.GetEntryStatus() != TTreeReader::kEntryBeyondEnd, "Could not read Additive RF tree " << sample.name);
    LogInfo << "Loaded " << count << " Additive RF curves for " << sample.name << std::endl;
  }
}

void AdditiveResponse::bind(const SampleSet& samples_, const EventDialCache& cache_){
  for( auto& response : _samples_ ){
    for( auto& entry : response.sources ){ entry.second.eventIndices.clear(); }
    const auto& sample = samples_.getSampleList().at(response.index);
    LogThrowIf(sample.isUseDynamicBinning(), "Additive RF cannot be combined with variable responses in " << response.name);
    const auto& events = sample.getEventList();
    if( events.empty() ){ continue; }
    const auto& variables = events.front().getVariables();
    const int channelIndex = variables.findVarIndex(_variableNames_[0]);
    const int categoryIndex = variables.findVarIndex(_variableNames_[1]);
    const int energyIndex = variables.findVarIndex(_variableNames_[2]);
    for( std::size_t index = 0; index < cache_.getCache().size(); ++index ){
      const auto* entry = cache_.getCache()[index].event;
      if( entry == nullptr or entry->getIndices().sample != response.index ){ continue; }
      const auto& event = *entry;
      const auto& values = event.getVariables();
      const double energy = values.getVarList().at(energyIndex).getVarAsDouble();
      if( event.getIndices().bin < 0 or not std::isfinite(energy)
          or energy < _trueEdges_.front() or energy >= _trueEdges_.back() ){ continue; }
      const auto bin = int(std::upper_bound(_trueEdges_.begin(), _trueEdges_.end(), energy) - _trueEdges_.begin()) - 1;
      const double channel = values.getVarList().at(channelIndex).getVarAsDouble(), category = values.getVarList().at(categoryIndex).getVarAsDouble();
      LogThrowIf(not std::isfinite(channel) or not std::isfinite(category)
          or channel != std::trunc(channel) or category != std::trunc(category)
          or std::abs(channel) > std::numeric_limits<int>::max() or std::abs(category) > std::numeric_limits<int>::max(),
          "Additive RF channel and category must be integer-valued");
      const auto key = std::array<int, 4>{int(channel), int(category),
          bin, event.getIndices().bin};
      auto found = response.sources.find(key);
      if( found != response.sources.end() ){ found->second.eventIndices.push_back(index); }
    }
  }
}

std::vector<DialInputBuffer> AdditiveResponse::makeInputs() const{
  std::vector<DialInputBuffer> inputs(_parameters_.size());
  for( std::size_t i = 0; i < _parameters_.size(); ++i ){
    inputs[i].setInputValues({_parameters_[i]->getParameterValue()});
  }
  return inputs;
}

AdditiveResponse::Migration AdditiveResponse::evaluate(const Source& source_, int origin_,
    const std::vector<DialInputBuffer>& inputs_) const{
  Migration migration;
  migration.totals.assign(_parameters_.size(), 0.);
  migration.diagonals.assign(_parameters_.size(), 0.);
  migration.responses.reserve(source_.curves.size());
  std::vector<bool> active(_parameters_.size(), false);
  for( const auto& curve : source_.curves ){
    const int parameter = curve.parameterIndex;
    const double value = curve.dial->evalResponse(inputs_[parameter]);
    migration.responses.push_back(value);
    active[parameter] = true;
    migration.totals[parameter] += value;
    if( curve.destination == origin_ ){ migration.diagonals[parameter] = std::max(0., value); }
  }
  for( std::size_t i = 0; i < active.size(); ++i ){
    if( active[i] ){ migration.scale *= std::max(0., migration.totals[i]); }
  }

  migration.relative.emplace(origin_, 1.);
  if( migration.scale <= 0. ){ return migration; }
  for( std::size_t i = 0; i < source_.curves.size(); ++i ){
    const auto& curve = source_.curves[i];
    if( curve.destination != origin_ ){
      migration.relative[curve.destination] +=
          migration.responses[i] / (migration.diagonals[curve.parameterIndex] + 1e-4);
    }
  }
  migration.normalization = 0.;
  for( auto& destination : migration.relative ){
    destination.second = std::max(0., destination.second);
    migration.normalization += destination.second;
  }
  return migration;
}

void AdditiveResponse::apply(SampleSet& samples_, const EventDialCache& cache_) const{
  const auto inputs = makeInputs();
  for( const auto& response : _samples_ ){
    auto& contents = samples_.getSampleList().at(response.index).getHistogram().getBinContentList();
    std::vector<double> variances(contents.size());
    for( std::size_t bin = 0; bin < contents.size(); ++bin ){
      variances[bin] = std::pow(contents[bin].sqrtSumSqWeights, 2);
    }
    for( const auto& entry : response.sources ){
      const auto& source = entry.second;
      if( source.eventIndices.empty() ){ continue; }
      const int origin = entry.first[3];
      const auto migration = evaluate(source, origin, inputs);
      double sum{0.}, variance{0.};
      for( auto index : source.eventIndices ){
        const double weight = cache_.getCache()[index].event->getEventWeight();
        sum += weight;
        variance += weight * weight;
      }
      contents[origin].sumWeights -= sum;
      variances[origin] -= variance;
      for( const auto& destination : migration.relative ){
        const double coefficient = migration.scale * destination.second / migration.normalization;
        contents[destination.first].sumWeights += coefficient * sum;
        variances[destination.first] += coefficient * coefficient * variance;
      }
    }
    for( std::size_t bin = 0; bin < contents.size(); ++bin ){
      contents[bin].sqrtSumSqWeights = std::sqrt(std::max(0., variances[bin]));
    }
  }
}

void AdditiveResponse::evalGradient(const EventDialCache& cache_,
    const std::vector<std::vector<BinGradient>>& binGradients_,
    std::vector<double>& eventScales_, ParameterGradient& gradient_) const{
  const auto inputs = makeInputs();
  for( const auto& response : _samples_ ){
    const auto& binGradients = binGradients_.at(response.index);
    if( binGradients.empty() ){ continue; }
    for( const auto& entry : response.sources ){
      const auto& source = entry.second;
      if( source.eventIndices.empty() ){ continue; }
      const int origin = entry.first[3];
      const auto migration = evaluate(source, origin, inputs);
      double sum{0.}, variance{0.};
      for( auto index : source.eventIndices ){
        const double weight = cache_.getCache()[index].event->getEventWeight();
        sum += weight;
        variance += weight * weight;
      }
      double weightScale{0.}, varianceScale{0.}, scaleGradient{0.};
      std::map<int, double> coefficientGradients;
      for( const auto& destination : migration.relative ){
        const double probability = destination.second / migration.normalization;
        const double coefficient = migration.scale * probability;
        const auto& bin = binGradients[destination.first];
        weightScale += bin.sumWeights * coefficient;
        varianceScale += bin.varianceTwice * coefficient * coefficient;
        const double derivative = bin.sumWeights * sum + bin.varianceTwice * coefficient * variance;
        coefficientGradients.emplace(destination.first, derivative);
        scaleGradient += probability * derivative;
      }
      // Replace the identity-bin derivatives for events redistributed by this source.
      for( auto index : source.eventIndices ){
        eventScales_[index] = weightScale + varianceScale * cache_.getCache()[index].event->getEventWeight();
      }
      // At the clipping boundaries use the derivative of the inactive branch.
      if( migration.scale <= 0. ){ continue; }
      std::vector<double> diagonalGradients(_parameters_.size(), 0.);
      std::vector<double> responseGradients(source.curves.size(), 0.);
      for( std::size_t i = 0; i < source.curves.size(); ++i ){
        const auto& curve = source.curves[i];
        const int parameter = curve.parameterIndex;
        if( gradient_.values.count(_parameters_[parameter]) == 0 ){ continue; }
        responseGradients[i] = scaleGradient * migration.scale / migration.totals[parameter];
        if( curve.destination == origin or migration.relative.at(curve.destination) <= 0. ){ continue; }
        const double relativeGradient = migration.scale / migration.normalization
            * (coefficientGradients.at(curve.destination) - scaleGradient);
        const double denominator = migration.diagonals[parameter] + 1e-4;
        responseGradients[i] += relativeGradient / denominator;
        diagonalGradients[parameter] -= relativeGradient * migration.responses[i] / (denominator * denominator);
      }
      for( std::size_t i = 0; i < source.curves.size(); ++i ){
        const auto& curve = source.curves[i];
        const int parameter = curve.parameterIndex;
        if( gradient_.values.count(_parameters_[parameter]) == 0 ){ continue; }
        double derivative = responseGradients[i];
        if( curve.destination == origin and migration.diagonals[parameter] > 0. ){
          derivative += diagonalGradients[parameter];
        }
        LogThrowIf(not curve.dial->hasAnalyticGradient(),
            "Analytic gradient is unavailable for Additive RF dial " << curve.dial->getDialTypeName());
        gradient_.addValue(_parameters_[parameter], derivative * curve.dial->evalGradient(inputs[parameter], 0));
      }
    }
  }
}
