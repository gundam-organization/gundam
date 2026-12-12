#include "DeviceAdditiveResponse.h"

#include "DialBase.h"

#include "GenericToolbox.Thread.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

int Backends::DeviceAdditiveResponse::momentCount(const PropagationView& model_, std::size_t sourceOffset_) {
  const auto count = sourceOffset_ + model_.additiveResponseSources.size();
  if( count > std::size_t(std::numeric_limits<int>::max()) ){
    throw std::runtime_error("Additive RF moments exceed the device bin index range.");
  }
  return int(count);
}

void Backends::DeviceAdditiveResponse::build(const PropagationView& model_, int sourceOffset_) {
  *this = {};
  if( model_.additiveResponseSources.empty() ){ return; }
  momentCount(model_, sourceOffset_);
  _model_ = &model_;
  destinationOffsets.assign(sourceOffset_ + std::size_t(1), 0);
  sourceOffsets.push_back(0);
  _curveOffsets_.push_back(0);
  for( const auto& [source, binOffset] : model_.additiveResponseSources ){
    const auto slot = DeviceIndex(sourceOffset_ + sourceOffsets.size() - 1);
    for( int destination : source->destinations ){
      const auto bin = binOffset + destination;
      if( bin < 0 or bin >= model_.totalBins or edges.size() == std::numeric_limits<DeviceIndex>::max() ){
        throw std::runtime_error("Invalid Additive RF device migration destination.");
      }
      edges.push_back({slot, DeviceIndex(bin)});
      ++destinationOffsets[bin + 1];
    }
    sourceOffsets.push_back(DeviceIndex(edges.size()));
    _curveOffsets_.push_back(_curveOffsets_.back() + source->curves.size());
  }
  for( std::size_t i = 1; i < destinationOffsets.size(); ++i ){ destinationOffsets[i] += destinationOffsets[i - 1]; }
  auto positions = destinationOffsets;
  destinationEdges.resize(edges.size());
  for( std::size_t i = 0; i < edges.size(); ++i ){ destinationEdges[positions[edges[i].destination]++] = DeviceIndex(i); }
  coefficients.resize(edges.size());
  _responses_.resize(_curveOffsets_.back());
}

bool Backends::DeviceAdditiveResponse::updateCoefficients(const std::vector<double>& parameters_,
                                                         GenericToolbox::ParallelWorker* workers_) {
  if( empty() ){ return false; }
  const auto& indices = _model_->additiveResponseParameters;
  std::vector<bool> changed(indices.size());
  std::vector<double> values(indices.size());
  const bool first = _parameters_.empty();
  for( std::size_t p = 0; p < indices.size(); ++p ){
    values[p] = parameters_.at(indices[p]);
    changed[p] = first or values[p] != _parameters_[p];
  }
  if( std::none_of(changed.begin(), changed.end(), [](bool value_){ return value_; }) ){ return false; }
  // An interrupted evaluation leaves the cache unprimed, so every changed
  // curve will be recomputed even if the caller retries with the old inputs.
  _parameters_.clear();

  const auto update = [&](std::size_t first_, std::size_t last_){
    DialInputBuffer input;
    input.setInputValues({0.});
    AdditiveResponseMigration migration;
    for( std::size_t i = first_; i < last_; ++i ){
      const auto& source = *_model_->additiveResponseSources[i].source;
      if( std::none_of(source.parameterIndices.begin(), source.parameterIndices.end(),
                       [&](int p_){ return changed[p_]; }) ){ continue; }
      auto* responses = _responses_.data() + _curveOffsets_[i];
      for( std::size_t j = 0; j < source.curves.size(); ++j ){
        const auto& curve = source.curves[j];
        if( not changed[curve.parameterIndex] ){ continue; }
        input.getInputBuffer()[0] = values[curve.parameterIndex];
        responses[j] = curve.dial->evalResponse(input);
      }
      migration.evaluate(source, responses, indices.size());
      auto* output = coefficients.data() + sourceOffsets[i];
      for( std::size_t j = 0; j < source.destinations.size(); ++j ){
        output[j] = migration.Y <= 0. ? 0. : migration.Y * migration.uByDestination[source.destinations[j]] / migration.sumU;
      }
    }
  };
  if( workers_ != nullptr and workers_->getNbThreads() > 1 and _responses_.size() >= 32768 ){
    workers_->runJob([&](int thread_){
      // Split by curve count while keeping each source's coefficient writes together.
      const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
          thread_, workers_->getNbThreads(), _responses_.size());
      const auto first = std::lower_bound(_curveOffsets_.begin(), _curveOffsets_.end(), bounds.beginIndex);
      const auto last = thread_ + 1 == workers_->getNbThreads() ? _curveOffsets_.end() - 1
          : std::lower_bound(first, _curveOffsets_.end(), bounds.endIndex);
      update(first - _curveOffsets_.begin(), last - _curveOffsets_.begin());
    });
  }
  else{ update(0, _model_->additiveResponseSources.size()); }
  _parameters_ = std::move(values);
  return true;
}

void Backends::DeviceAdditiveResponse::validateGradient() const {
  if( empty() ){ return; }
  for( const auto& entry : _model_->additiveResponseSources ){
    for( const auto& curve : entry.source->curves ){
      if( not curve.dial->hasAnalyticGradient() ){
        throw std::runtime_error("Analytic gradient is unavailable for Additive RF dial " + curve.dial->getDialTypeName());
      }
    }
  }
}

void Backends::DeviceAdditiveResponse::accumulateGradient(
    const std::vector<double>& adjoints_, std::vector<double>& gradient_) {
  if( empty() ){ return; }
  const auto& indices = _model_->additiveResponseParameters;
  std::vector<double> localGradient(indices.size());
  std::vector<bool> changed(indices.size());
  const bool first = _gradientParameters_.empty();
  _slopes_.resize(_responses_.size());
  for( std::size_t p = 0; p < indices.size(); ++p ){
    changed[p] = first or _gradientParameters_[p] != _parameters_[p];
  }
  DialInputBuffer input;
  input.setInputValues({0.});
  for( std::size_t i = 0; i < _model_->additiveResponseSources.size(); ++i ){
    const auto& source = *_model_->additiveResponseSources[i].source;
    auto* slopes = _slopes_.data() + _curveOffsets_[i];
    const auto* responses = _responses_.data() + _curveOffsets_[i];
    for( std::size_t j = 0; j < source.curves.size(); ++j ){
      const auto& curve = source.curves[j];
      if( not changed[curve.parameterIndex] ){ continue; }
      input.getInputBuffer()[0] = _parameters_[curve.parameterIndex];
      slopes[j] = curve.dial->evalGradient(input, 0);
    }
    _migration_.evaluate(source, responses, indices.size());
    _migration_.accumulateGradient(source, responses, slopes, adjoints_.data() + sourceOffsets[i], localGradient.data());
  }
  _gradientParameters_ = _parameters_;
  for( std::size_t p = 0; p < indices.size(); ++p ){ gradient_.at(indices[p]) += localGradient[p]; }
}
