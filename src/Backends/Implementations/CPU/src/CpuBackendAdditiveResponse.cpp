#include "CpuBackend.h"

#include "AdditiveResponseSource.h"
#include "DialBase.h"

#include <algorithm>
#include <iterator>
#include <limits>

void Backends::CpuBackend::initializeAdditiveResponse() {
  const auto& model = _engineView_->propagation;
  _additiveMomentsValid_ = false;
  _lastAdditiveParameterValues_.clear();
  _additiveHistogramSlots_.clear();
  _additiveSourceCache_.clear();
  _additiveCurveResponses_.clear();
  _additiveCoefficients_.clear();
  _threadAdditiveDestinations_.clear();
  if( model.additiveResponseSources.empty() ){ return; }
  _threadAdditiveDestinations_.resize(_threadPool_.getNbThreads());

  _additiveSourceCache_.reserve(model.additiveResponseSources.size() + 1);
  AdditiveSourceCache offset;
  for( const auto& entry : model.additiveResponseSources ){
    _additiveSourceCache_.push_back(offset);
    offset.firstCurve += entry.source->curves.size();
    offset.firstCoefficient += entry.source->destinations.size();
  }
  _additiveSourceCache_.push_back(offset);
  _additiveCurveResponses_.resize(offset.firstCurve);
  _additiveCoefficients_.resize(offset.firstCoefficient);

  // The static histogram pass only needs one 32-bit slot per result weight.
  // Source moments follow the regular bins and outside-bin contributions.
  const auto sourceOffset = model.totalBins + model.samples.size();
  constexpr auto outside = std::numeric_limits<std::uint32_t>::max();
  if( _requiresEventBinning_ or sourceOffset + model.additiveResponseSources.size() > outside ){ return; }
  _additiveHistogramSlots_.resize(model.events.size(), outside);
  for( std::size_t i = 0; i < model.events.size(); ++i ){
    const auto& event = model.events[i];
    if( event.resultIndex != i ){
      std::vector<std::uint32_t>{}.swap(_additiveHistogramSlots_);
      return;
    }
    if( event.additiveResponseSource >= 0 ){
      _additiveHistogramSlots_[i] = std::uint32_t(sourceOffset + event.additiveResponseSource);
    }
    else if( event.globalBinIndex >= 0 ){
      _additiveHistogramSlots_[i] = std::uint32_t(event.globalBinIndex);
    }
  }
}

bool Backends::CpuBackend::additiveParametersUnchanged(const ParameterSnapshot& parameters_) const {
  const auto& indices = _engineView_->propagation.additiveResponseParameters;
  return std::equal(indices.begin(), indices.end(),
                    _lastAdditiveParameterValues_.begin(), _lastAdditiveParameterValues_.end(),
                    [&](std::size_t index_, double last_){ return parameters_.values[index_] == last_; });
}

void Backends::CpuBackend::applyAdditiveResponse(Result& result_, const ParameterSnapshot& parameters_) {
  const auto& model = _engineView_->propagation;
  const auto parameterCount = model.additiveResponseParameters.size();
  std::vector<bool> changed(parameterCount);
  for( std::size_t p = 0; p < parameterCount; ++p ){
    const double value = parameters_.values[model.additiveResponseParameters[p]];
    changed[p] = _lastAdditiveParameterValues_.empty() or value != _lastAdditiveParameterValues_[p];
  }
  const auto sourceOffset = model.totalBins + model.samples.size();
  const int threads = _threadPool_.getNbThreads();
  auto apply = [&](int thread_){
    auto& destinations = _threadAdditiveDestinations_[thread_];
    destinations.assign(model.totalBins, {});
    const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
        thread_, threads, _additiveCurveResponses_.size());
    const auto first = _additiveSourceCache_.begin();
    const auto end = std::prev(_additiveSourceCache_.end());
    auto compare = [](const AdditiveSourceCache& cache_, std::size_t curve_){ return cache_.firstCurve < curve_; };
    const auto begin = std::lower_bound(first, end, bounds.beginIndex, compare);
    const auto last = std::lower_bound(begin, end, bounds.endIndex, compare);

    DialInputBuffer input;
    input.setInputValues({0.});
    AdditiveResponseMigration migration;
    for( auto it = begin; it != last; ++it ){
      const auto i = std::size_t(it - first);
      const auto& [source, binOffset] = model.additiveResponseSources[i];
      auto* coefficients = _additiveCoefficients_.data() + it->firstCoefficient;
      if( std::any_of(source->parameterIndices.begin(), source->parameterIndices.end(),
                      [&](int p_){ return changed[p_]; }) ){
        auto* responses = _additiveCurveResponses_.data() + it->firstCurve;
        for( std::size_t j = 0; j < source->curves.size(); ++j ){
          const auto& curve = source->curves[j];
          if( not changed[curve.parameterIndex] ){ continue; }
          input.getInputBuffer()[0] = parameters_.values[model.additiveResponseParameters[curve.parameterIndex]];
          responses[j] = curve.dial->evalResponse(input);
        }
        migration.evaluate(*source, responses, parameterCount);
        it->hasYield = not (migration.Y <= 0.);
        if( it->hasYield ){
          for( std::size_t j = 0; j < source->destinations.size(); ++j ){
            coefficients[j] = migration.Y * migration.uByDestination[source->destinations[j]] / migration.sumU;
          }
        }
        else{ coefficients[0] = migration.Y; }
      }

      double W{0.}, varianceW{0.};
      for( int worker = 0; worker < threads; ++worker ){
        W += _threadHistogramSums_[worker][sourceOffset + i];
        varianceW += _threadHistogramSumSquares_[worker][sourceOffset + i];
      }
      auto fill = [&](int destination_, double M_){
        auto& moments = destinations[binOffset + destination_];
        moments.sum += M_ * W;
        moments.squares += M_ * M_ * varianceW;
      };
      if( not it->hasYield ){
        fill(source->origin, coefficients[0]);
        continue;
      }
      for( std::size_t j = 0; j < source->destinations.size(); ++j ){
        fill(source->destinations[j], coefficients[j]);
      }
    }
  };
  if( threads == 1 ){ apply(0); }
  else{ _threadPool_.runJob(apply); }

  for( const auto& destinations : _threadAdditiveDestinations_ ){
    for( std::size_t bin = 0; bin < destinations.size(); ++bin ){
      result_.histSums[bin] += destinations[bin].sum;
      result_.histSumSquares[bin] += destinations[bin].squares;
    }
  }
  _lastAdditiveParameterValues_.resize(parameterCount);
  for( std::size_t p = 0; p < parameterCount; ++p ){
    _lastAdditiveParameterValues_[p] = parameters_.values[model.additiveResponseParameters[p]];
  }
}
