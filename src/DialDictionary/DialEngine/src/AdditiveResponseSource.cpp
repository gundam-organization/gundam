#include "AdditiveResponseSource.h"

#include <algorithm>

void AdditiveResponseMigration::evaluate(const AdditiveResponseSource& source_,
                                        const double* responses_, std::size_t parameterCount_){
  sumRByParameter.assign(parameterCount_, 0.);
  diagonalRByParameter.assign(parameterCount_, 0.);
  for( std::size_t i = 0; i < source_.curves.size(); ++i ){
    const auto& curve = source_.curves[i];
    const int p = curve.parameterIndex;
    sumRByParameter[p] += responses_[i];
    if( curve.destination == source_.origin ){ diagonalRByParameter[p] = std::max(0., responses_[i]); }
  }
  Y = 1.;
  for( int p : source_.parameterIndices ){ Y *= std::max(0., sumRByParameter[p]); }
  if( Y <= 0. ){ return; }

  const auto requiredBins = std::size_t(source_.destinations.back()) + 1;
  if( uByDestination.size() < requiredBins ){ uByDestination.resize(requiredBins); }
  for( int destination : source_.destinations ){ uByDestination[destination] = 0.; }
  uByDestination[source_.origin] = 1.;
  for( std::size_t i = 0; i < source_.curves.size(); ++i ){
    const auto& curve = source_.curves[i];
    if( curve.destination != source_.origin ){
      uByDestination[curve.destination] += responses_[i] / (diagonalRByParameter[curve.parameterIndex] + epsilon);
    }
  }
  sumU = 0.;
  for( int destination : source_.destinations ){
    auto& u = uByDestination[destination];
    u = std::max(0., u);
    sumU += u;
  }
}

void AdditiveResponseMigration::accumulateGradient(
    const AdditiveResponseSource& source_, const double* responses_, const double* slopes_,
    const double* coefficientGradients_, double* parameterGradients_){
  if( Y <= 0. ){ return; }
  double yieldGradient{0.};
  for( std::size_t j = 0; j < source_.destinations.size(); ++j ){
    yieldGradient += coefficientGradients_[j] * (uByDestination[source_.destinations[j]] / sumU);
  }
  _relativeGradients_.resize(uByDestination.size());
  const double migrationScale = Y / sumU;
  for( std::size_t j = 0; j < source_.destinations.size(); ++j ){
    const int destination = source_.destinations[j];
    _relativeGradients_[destination] = uByDestination[destination] > 0.
        ? migrationScale * (coefficientGradients_[j] - yieldGradient) : 0.;
  }

  _diagonalGradients_.resize(sumRByParameter.size());
  _diagonalSlopes_.resize(sumRByParameter.size());
  for( int p : source_.parameterIndices ){ _diagonalGradients_[p] = _diagonalSlopes_[p] = 0.; }
  for( std::size_t j = 0; j < source_.curves.size(); ++j ){
    const auto& curve = source_.curves[j];
    const int p = curve.parameterIndex;
    double derivative = yieldGradient * Y / sumRByParameter[p];
    if( curve.destination == source_.origin ){ _diagonalSlopes_[p] = slopes_[j]; }
    else{
      const double denominator = diagonalRByParameter[p] + epsilon;
      const double relative = _relativeGradients_[curve.destination] / denominator;
      derivative += relative;
      _diagonalGradients_[p] -= relative * responses_[j] / denominator;
    }
    parameterGradients_[p] += derivative * slopes_[j];
  }
  for( int p : source_.parameterIndices ){
    if( diagonalRByParameter[p] > 0. ){ parameterGradients_[p] += _diagonalGradients_[p] * _diagonalSlopes_[p]; }
  }
}
