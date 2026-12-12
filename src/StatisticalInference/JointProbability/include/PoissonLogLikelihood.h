//
// Created by Nadrino on 22/02/2024.
//

#ifndef GUNDAM_POISSON_LOG_LIKELIHOOD_H
#define GUNDAM_POISSON_LOG_LIKELIHOOD_H

#include "JointProbabilityBase.h"

#include "Logger.h"


#include <TMath.h>

namespace JointProbability{

  class PoissonLogLikelihood : public JointProbabilityBase {

  public:
    [[nodiscard]] std::string getType() const override { return "PoissonLogLikelihood"; }
    [[nodiscard]] bool isIgnoringZeroPrediction() const { return _ignoreZeroPrediction_; }
    [[nodiscard]] double getZeroDataTolerance() const { return _zeroDataTolerance_; }
    [[nodiscard]] bool hasAnalyticBinGradient() const override { return true; }
    [[nodiscard]] double evalPredictionGradient(double data_, double pred_, double err_, int bin_) const override {
      if( pred_ <= 0 ){ return 0.; }
      if( data_ <= _zeroDataTolerance_ ){ return 2.; }
      return 2. * (1. - data_ / pred_);
    }
    [[nodiscard]] double evalSqrtSumSqWeightsGradient(double data_, double pred_, double err_, int bin_) const override {
      return 0.;
    }
    [[nodiscard]] double evalPredictionGradient(const SamplePair& samplePair_, int bin_) const override {
      const double dataVal{samplePair_.data->getHistogram().getBinContentList()[bin_].sumWeights};
      const double predVal{samplePair_.model->getHistogram().getBinContentList()[bin_].sumWeights};
      const double predErr{samplePair_.model->getHistogram().getBinContentList()[bin_].sqrtSumSqWeights};
      return evalPredictionGradient(dataVal, predVal, predErr, bin_);
    }
    [[nodiscard]] double evalSqrtSumSqWeightsGradient(const SamplePair& samplePair_, int bin_) const override {
      return 0.;
    }
    [[nodiscard]] double eval(double data_, double pred_, double err_, int bin_) const override {
      double predVal = pred_;
      const double dataVal = data_ <= _zeroDataTolerance_ ? 0. : data_;

      double llhValue{0};


      if(predVal == 0. and (dataVal == 0. or _ignoreZeroPrediction_)){
        return 0.;
      }
      if(predVal <= 0){
        LogWarning << "Zero MC events in bin " << bin_ << ". predVal = " << predVal << ", dataVal = " << dataVal
                 << ". Setting llh = +inf for this bin." << std::endl;
        llhValue = std::numeric_limits<double>::infinity();
      }
      else if(dataVal <= 0){
        // lim x -> 0 : x ln(x) = 0
        llhValue = 2.0 * predVal;
      }
      else{
        // LLH calculation
        llhValue = 2.0 * (predVal - dataVal + dataVal * TMath::Log(dataVal / predVal));

//        if( llhValue < 0 and std::abs(llhValue) < 1E-12 ){
//          llhValue = -llhValue;
//        }
      }

//      LogThrowIf(
//          llhValue < 0,
//          "Negative poisson llh: " << llhValue << " / "
//          << GET_VAR_NAME_VALUE(predVal) << " / "
//          << GET_VAR_NAME_VALUE(dataVal) << " / "
//          << GET_VAR_NAME_VALUE(dataVal-predVal)
//      );

      return llhValue;
    }

  protected:
    void configureImpl() override {
      _config_.clearFields();
      JointProbabilityBase::configureImpl();
      _config_.defineFields({{"type"}, {"zeroDataTolerance"}, {"ignoreZeroPrediction"}});
      _ignoreZeroPrediction_ = _config_.fetchValue("ignoreZeroPrediction", false);
      _zeroDataTolerance_ = _config_.fetchValue("zeroDataTolerance", 0.);
      _config_.checkConfiguration();
      LogThrowIf(not std::isfinite(_zeroDataTolerance_) or _zeroDataTolerance_ < 0.,
                 "zeroDataTolerance must be finite and nonnegative");
    }

  private:
    bool _ignoreZeroPrediction_{false};
    double _zeroDataTolerance_{0.};
  };

}

#endif //GUNDAM_POISSON_LOG_LIKELIHOOD_H
