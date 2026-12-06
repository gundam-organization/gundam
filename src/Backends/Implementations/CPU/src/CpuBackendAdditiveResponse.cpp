#include "CpuBackend.h"

#include "AdditiveResponseSource.h"
#include "DialBase.h"

#include <algorithm>

void Backends::CpuBackend::applyAdditiveResponse(Result& result_, const ParameterSnapshot& parameters_) {
  const auto& model = _engineView_->propagation;
  std::fill(_additiveYields_.begin(), _additiveYields_.end(), AdditiveYield{});
  // Use one moment buffer for all source groups, independently of the thread count.
  for( const auto& event : model.events ){
    if( event.additiveResponseSource < 0 ){ continue; }
    const double weight = result_.eventWeights[event.resultIndex];
    auto& yield = _additiveYields_[event.additiveResponseSource];
    yield.sumWeights += weight;
    yield.sumSquares += weight * weight;
  }

  DialInputBuffer input;
  input.setInputValues({0.});
  std::vector<double> responses;
  AdditiveResponseMigration migration;
  for( std::size_t i = 0; i < model.additiveResponseSources.size(); ++i ){
    const auto& [source, binOffset] = model.additiveResponseSources[i];
    responses.resize(source->curves.size());
    for( std::size_t j = 0; j < source->curves.size(); ++j ){
      const auto& curve = source->curves[j];
      input.getInputBuffer()[0] = parameters_.values[model.additiveResponseParameters[curve.parameterIndex]];
      responses[j] = curve.dial->evalResponse(input);
    }
    migration.evaluate(*source, responses, model.additiveResponseParameters.size());
    const auto& yield = _additiveYields_[i];
    auto fill = [&](int destination_, double M_){
      result_.histSums[binOffset + destination_] += M_ * yield.sumWeights;
      result_.histSumSquares[binOffset + destination_] += M_ * M_ * yield.sumSquares;
    };
    if( migration.Y <= 0. ){
      fill(source->origin, migration.Y);
      continue;
    }
    for( int destination : source->destinations ){
      fill(destination, migration.Y * migration.uByDestination[destination] / migration.sumU);
    }
  }
}
