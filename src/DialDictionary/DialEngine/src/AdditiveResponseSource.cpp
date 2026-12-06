#include "AdditiveResponseSource.h"

#include <algorithm>

void AdditiveResponseMigration::evaluate(const AdditiveResponseSource& source_,
                                        const std::vector<double>& responses_, std::size_t parameterCount_){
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
