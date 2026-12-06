#include "CpuBackend.h"

#include "AdditiveResponseSource.h"
#include "DialBase.h"
#include "Logger.h"

#include <algorithm>
#include <iterator>
#include <limits>

void Backends::CpuBackend::initializeAdditiveResponse() {
  const auto& model = _engineView_->propagation;
  _additiveMomentsValid_ = false;
  _lastAdditiveParameterValues_.clear();
  _lastAdditiveGradientParameterValues_.clear();
  _additiveCurveSlopes_.clear();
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
    const auto [begin, end] = additiveSourceRange(thread_);

    DialInputBuffer input;
    input.setInputValues({0.});
    AdditiveResponseMigration migration;
    for( auto i = begin; i < end; ++i ){
      auto& cache = _additiveSourceCache_[i];
      const auto& [source, binOffset] = model.additiveResponseSources[i];
      auto* coefficients = _additiveCoefficients_.data() + cache.firstCoefficient;
      if( std::any_of(source->parameterIndices.begin(), source->parameterIndices.end(),
                      [&](int p_){ return changed[p_]; }) ){
        auto* responses = _additiveCurveResponses_.data() + cache.firstCurve;
        for( std::size_t j = 0; j < source->curves.size(); ++j ){
          const auto& curve = source->curves[j];
          if( not changed[curve.parameterIndex] ){ continue; }
          input.getInputBuffer()[0] = parameters_.values[model.additiveResponseParameters[curve.parameterIndex]];
          responses[j] = curve.dial->evalResponse(input);
        }
        migration.evaluate(*source, responses, parameterCount);
        cache.hasYield = not (migration.Y <= 0.);
        if( cache.hasYield ){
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
      if( not cache.hasYield ){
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

std::pair<std::size_t, std::size_t> Backends::CpuBackend::additiveSourceRange(int thread_) const {
  const auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices(
      thread_, _threadPool_.getNbThreads(), _additiveCurveResponses_.size());
  const auto first = _additiveSourceCache_.cbegin();
  const auto end = std::prev(_additiveSourceCache_.cend());
  const auto compare = [](const AdditiveSourceCache& cache_, std::size_t curve_){ return cache_.firstCurve < curve_; };
  const auto begin = std::lower_bound(first, end, bounds.beginIndex, compare);
  const auto last = std::lower_bound(begin, end, bounds.endIndex, compare);
  return {begin - first, last - first};
}

void Backends::CpuBackend::validateAdditiveGradient() const {
  for( const auto& entry : _engineView_->propagation.additiveResponseSources ){
    for( const auto& curve : entry.source->curves ){
      LogThrowIf(not curve.dial->hasAnalyticGradient(),
                 "Analytic gradient is unavailable for Additive RF dial " << curve.dial->getDialTypeName());
    }
  }
}

std::vector<Backends::CpuBackend::MomentGradient> Backends::CpuBackend::calculateAdditiveGradient(
    const std::vector<double>& predictionScales_, const std::vector<double>& uncertaintyScales_,
    std::vector<std::vector<double>>& partials_) {
  const auto& model = _engineView_->propagation;
  std::vector<MomentGradient> sourceScales(model.additiveResponseSources.size());
  if( sourceScales.empty() ){ return sourceScales; }

  const auto parameterCount = model.additiveResponseParameters.size();
  std::vector<double> values(parameterCount);
  std::vector<bool> changed(parameterCount);
  for( std::size_t p = 0; p < parameterCount; ++p ){
    values[p] = _lastParameterValues_[model.additiveResponseParameters[p]];
    changed[p] = _lastAdditiveGradientParameterValues_.empty() or values[p] != _lastAdditiveGradientParameterValues_[p];
  }
  _additiveCurveSlopes_.resize(_additiveCurveResponses_.size(), std::numeric_limits<double>::quiet_NaN());
  const int threads = _threadPool_.getNbThreads();
  const auto sourceOffset = model.totalBins + model.samples.size();
  _threadPool_.runJob([&](int thread_){
    auto& partial = partials_[thread_];
    const auto [begin, end] = additiveSourceRange(thread_);
    DialInputBuffer input;
    input.setInputValues({0.});
    AdditiveResponseMigration migration;
    std::vector<double> coefficientGradients, relativeGradients;
    std::vector<double> yieldSlopes(parameterCount), diagonalGradients(parameterCount), diagonalSlopes(parameterCount);
    for( auto i = begin; i < end; ++i ){
      const auto& cache = _additiveSourceCache_[i];
      // The forward response is identically zero on the inactive branch.
      const auto& [source, binOffset] = model.additiveResponseSources[i];
      auto* slopes = _additiveCurveSlopes_.data() + cache.firstCurve;
      if( not cache.hasYield ){
        for( std::size_t j = 0; j < source->curves.size(); ++j ){
          if( changed[source->curves[j].parameterIndex] ){ slopes[j] = std::numeric_limits<double>::quiet_NaN(); }
        }
        continue;
      }
      double W{0.}, varianceW{0.};
      for( int worker = 0; worker < threads; ++worker ){
        W += _threadHistogramSums_[worker][sourceOffset + i];
        varianceW += _threadHistogramSumSquares_[worker][sourceOffset + i];
      }
      const auto* responses = _additiveCurveResponses_.data() + cache.firstCurve;
      const auto* coefficients = _additiveCoefficients_.data() + cache.firstCoefficient;
      migration.evaluate(*source, responses, parameterCount);
      const auto scratchSize = migration.uByDestination.size();
      coefficientGradients.resize(scratchSize);
      relativeGradients.resize(scratchSize);
      double yieldGradient{0.};
      auto& scales = sourceScales[i];
      for( std::size_t j = 0; j < source->destinations.size(); ++j ){
        const int destination = source->destinations[j];
        const auto bin = binOffset + destination;
        const double M = coefficients[j];
        const double prediction = predictionScales_[bin], uncertainty = uncertaintyScales_[bin];
        scales.sum += prediction * M;
        scales.varianceTwice += uncertainty * M * M;
        const double dM = prediction * W + uncertainty * M * varianceW;
        coefficientGradients[destination] = dM;
        yieldGradient += dM * (migration.uByDestination[destination] / migration.sumU);
      }
      const double migrationScale = migration.Y / migration.sumU;
      for( int destination : source->destinations ){
        relativeGradients[destination] = migration.uByDestination[destination] > 0.
            ? migrationScale * (coefficientGradients[destination] - yieldGradient) : 0.;
      }
      for( int p : source->parameterIndices ){
        yieldSlopes[p] = yieldGradient * migration.Y / migration.sumRByParameter[p];
        diagonalGradients[p] = diagonalSlopes[p] = 0.;
      }
      for( std::size_t j = 0; j < source->curves.size(); ++j ){
        const auto& curve = source->curves[j];
        const int p = curve.parameterIndex;
        // A newly active source needs slopes even if its other inputs stayed fixed.
        if( changed[p] or not std::isfinite(slopes[j]) ){
          input.getInputBuffer()[0] = values[p];
          slopes[j] = curve.dial->evalGradient(input, 0);
        }
        double derivative = yieldSlopes[p];
        if( curve.destination == source->origin ){ diagonalSlopes[p] = slopes[j]; }
        else{
          const double denominator = migration.diagonalRByParameter[p] + AdditiveResponseMigration::epsilon;
          const double relative = relativeGradients[curve.destination] / denominator;
          derivative += relative;
          diagonalGradients[p] -= relative * responses[j] / denominator;
        }
        partial[model.additiveResponseParameters[p]] += derivative * slopes[j];
      }
      for( int p : source->parameterIndices ){
        if( migration.diagonalRByParameter[p] > 0. ){
          partial[model.additiveResponseParameters[p]] += diagonalGradients[p] * diagonalSlopes[p];
        }
      }
    }
  });
  _lastAdditiveGradientParameterValues_ = std::move(values);
  return sourceScales;
}
