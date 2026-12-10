//
// Created by Nadrino on 22/02/2024.
//

#ifndef GUNDAM_BARLOW_BEESTON_BANFF_2022_H
#define GUNDAM_BARLOW_BEESTON_BANFF_2022_H

#include "JointProbabilityBase.h"
#include "GundamUtils.h"

#include "GenericToolbox.Map.h"

#include <TMath.h>

#include <cmath>

namespace JointProbability{

  class BarlowBeestonBanff2022 : public JointProbabilityBase {

  protected:
    void configureImpl() override;

  public:
    [[nodiscard]] std::string getType() const override { return "BarlowBeestonBanff2022"; }
    [[nodiscard]] double eval(const SamplePair& samplePair_, int bin_) const override;
    [[nodiscard]] double eval(double data_, double pred_, double err_, int bin_) const override;
    [[nodiscard]] double evalWithPrediction(const SamplePair& samplePair_, double data_, double pred_, double err_, int bin_) const override;

    void createNominalMc(const Sample& modelSample_) const;
    void printConfiguration() const;

    mutable int verboseLevel{0};
    bool muteZeroPredBinWarn{false};
    bool throwIfInfLlh{true};
    bool allowZeroMcWhenZeroData{true};
    bool usePoissonLikelihood{false};
    /// BANFF OA 2021 bug reimplementation -- Used to validate against the T2K
    /// BANFF OA2021 fit.
    bool BBNoUpdateWeights{false};
    /// OA2021 and BANFF fractional error limitation is only relevent with
    /// BBNoUpdateWeights is true, and is needed to reproduce bugs when it is
    /// true.  When BBNoUpdateWeights is false, the fractional error will
    /// naturally be limited to less than 100%.  Physically, the fractional
    /// uncertainty should be less than 100% since one MC event in a bin would
    /// have 100% fractional uncertainty [under the "Gaussian" approximation,
    /// so sqrt(1.0)/1.0].  The OA2021 behavior lets the fractional error
    /// grow, but the entire likelihood became discontinuous around a
    /// predicted value of 1E-16. Setting fractionalErrorLimit to 1E+19
    /// matches OA2021 before the discontinuity.  The BANFF behavior has the
    /// likelihood failed around 1E-154.  Setting fractionalErrorLimit to
    /// 1E+150 matchs BANFF.  In both cases, the new likelihood behaves
    /// reasonably all the way to zero.
    double fractionalErrorLimit{1.0E+150};
    /// BANFF OA2021 bug reimplmentation -- Used to validate against the T2K
    /// BANFF OA2021 fit (set to numeric_limits::min() to reproduce the bug)
    double expectedValueMinimum{-1.};

    /// OA 2021 bug reimplementation -- Used when BBNoUpdateWeights is true.
    mutable std::map<const Sample*, std::vector<double>> nomMcUncertList{};
    /// For creating the nomMC
    mutable GenericToolbox::NoCopyWrapper<std::mutex> _mutex_{};
  };

  inline void BarlowBeestonBanff2022::configureImpl(){
    JointProbabilityBase::configureImpl();
    _config_.defineFields({
      {"muteZeroPredBinWarn"},
      {"allowZeroMcWhenZeroData"},
      {"usePoissonLikelihood"},
      {"BBNoUpdateWeights"},
      {"fractionalErrorLimit"},
      {"expectedValueMinimum"},
      {"verboseLevel", {"isVerbose"}},
      {"throwIfInfLlh"}
    });
    _config_.checkConfiguration();

    _config_.fillValue(muteZeroPredBinWarn, "muteZeroPredBinWarn");
    _config_.fillValue(allowZeroMcWhenZeroData, "allowZeroMcWhenZeroData");
    _config_.fillValue(usePoissonLikelihood, "usePoissonLikelihood");
    _config_.fillValue(BBNoUpdateWeights, "BBNoUpdateWeights");
    _config_.fillValue(fractionalErrorLimit, "fractionalErrorLimit");
    _config_.fillValue(expectedValueMinimum, "expectedValueMinimum");
    _config_.fillValue(verboseLevel, "verboseLevel");
    _config_.fillValue(throwIfInfLlh, "throwIfInfLlh");

    // Place a hard limit on the fractional error to prevent numeric issues.
    if( fractionalErrorLimit > 1.0E+152 ){
      LogWarning << "Placing a hard limit on the fractional error to prevent numeric issues." << std::endl;
      fractionalErrorLimit = 1.0E+152;
    }

  }

  inline double BarlowBeestonBanff2022::eval(const SamplePair& samplePair_, int bin_) const {
    if( this->isBinIgnored(samplePair_, bin_) ){ return 0.; }
    double dataVal = samplePair_.data->getHistogram().getBinContentList()[bin_].sumWeights;
    double predVal = samplePair_.model->getHistogram().getBinContentList()[bin_].sumWeights;
    double predErr = samplePair_.model->getHistogram().getBinContentList()[bin_].sqrtSumSqWeights;
    return evalWithPrediction(samplePair_, dataVal, predVal, predErr, bin_);
  }

  inline double BarlowBeestonBanff2022::evalWithPrediction(const SamplePair& samplePair_, double data_, double pred_, double err_, int bin_) const {
    double dataVal = data_;
    double predVal = pred_;

    if( not muteZeroPredBinWarn and verboseLevel >= 0 and predVal == 0 and dataVal != 0 ){
      LogError << samplePair_.model->getName() << "/" << samplePair_.model->getHistogram().getBinContextList()[bin_].getBin().getSummary() << ": predicting 0 rate in this bin -> llh not defined / inf" << std::endl;
    }

    double mcuncert{0.0};

    // From OA2021_Eb branch -> BANFFBinnedSample::CalcLLRContrib
    // https://github.com/t2k-software/BANFF/blob/OA2021_Eb/src/BANFFSample/BANFFBinnedSample.cxx

    // Why SQUARE?? -> GetBinError is returning the sqrt(Sum^2) but the BANFF
    // let the BBH make the sqrt
    // https://github.com/t2k-software/BANFF/blob/9140ec11bd74606c10ab4af9ec525352de119c06/src/BANFFSample/BANFFBinnedSample.cxx#L374
    if (BBNoUpdateWeights) {
      {
        // the first time we reach this point, we assume the predMC is at its
        // nominal value
        std::lock_guard<std::mutex> g(_mutex_);
        if( not GenericToolbox::isIn((const Sample*) samplePair_.model, nomMcUncertList) ){ createNominalMc(*samplePair_.model); }
      }

      // it should exist past this point
      auto& nomHistErr = nomMcUncertList[samplePair_.model];

      mcuncert = nomHistErr[bin_];
      mcuncert *= mcuncert;

    }
    else {
      mcuncert = err_;
      mcuncert *= mcuncert;
    }

    if(not std::isfinite(mcuncert) or mcuncert < 0.0) {
      if( throwIfInfLlh ){
        LogError << "The mcuncert is not finite " << mcuncert << std::endl;
        LogError << samplePair_.model->getName()
                 << "/" << samplePair_.model->getHistogram().getBinContextList()[bin_].getBin().getSummary()
                 << std::endl;
        LogError << " Bin number " << bin_
                 << " data is " << samplePair_.data->getHistogram().getBinContentList()[bin_].sumWeights
                 << " with prediction " << samplePair_.model->getHistogram().getBinContentList()[bin_].sumWeights
                 << " +/- " << samplePair_.model->getHistogram().getBinContentList()[bin_].sqrtSumSqWeights
                 << std::endl;
        std::exit(EXIT_FAILURE);
      }
      else{
        return std::numeric_limits<double>::infinity();
      }
    }

    return eval(dataVal, predVal, mcuncert, bin_);
  }

  inline double BarlowBeestonBanff2022::eval(double data_, double pred_, double err_, int bin_) const {
    double dataVal = data_;
    double predVal = pred_;
    double mcuncert = err_;

    // Add the (broken) expected value threshold that we saw in the old
    // likelihood. This is here to help understand the old behavior.
    if (predVal <= expectedValueMinimum) {
      LogWarning << "Use incorrect expectation behavior --"
               << " predVal: " << predVal
               << " dataVal: " << dataVal
               << std::endl;
      if (predVal <= 0.0 and dataVal > 0.0) {
        return std::numeric_limits<double>::infinity();
      }
      return 0.0;
    }

    // Implementing Barlow-Beeston correction for LH calculation. The
    // following comments are inspired/copied from Clarence's comments in the
    // MaCh3 implementation of the same feature

    // The MC used in the likelihood calculation is allowed to be changed by
    // Barlow Beeston beta parameters
    double newmc = predVal;

    // Not full Barlow-Beeston or what is referred to as "light": we're not
    // introducing any more parameters.  Assume the MC has a Gaussian
    // distribution generated as in https://arxiv.org/abs/1103.0354 eq 10, 11

    // The penalty from MC statistics
    double penalty = 0.0;
    double stableResidual = 0.;
    bool useStableResidual = false;

    // Barlow-Beeston uses fractional uncertainty on MC, so sqrt(sum[w^2])/mc
    // -b/2a in quadratic equation
    if ( mcuncert > 0.0 ) {
      // Physically, the
      // fractional uncertainty should be less than 100% since one MC event in
      // a bin would have 100% fractional uncertainty [under the "Gaussian"
      // approximation, so sqrt(1.0)/1.0].  The OA2021 behavior lets the
      // fractional error grow, but the entire likelihood became discontinuous
      // around a predicted value of 1E-16. Setting fractionalLimit to 1E+19
      // matches OA2021 before the discontinuity.  The BANFF behavior has the
      // likelihood failed around 1E-154.  Setting fractionalLimit to 1E+150
      // matchs BANFF.  In both cases, the new likelihood behaves reasonably
      // all the way to zero.
      double fractional = std::min( std::sqrt(mcuncert) / predVal, fractionalErrorLimit);

      const double relativeDifference = (dataVal - predVal) / predVal;
      const double scaledVariance = predVal * fractional * fractional;
      if( dataVal > std::numeric_limits<double>::epsilon() and predVal > 0.
          and std::abs(relativeDifference) < 1.e-2 and fractional > 0.
          and std::isfinite(scaledVariance) ){
        // Write beta = 1 + delta. Its equation is
        // delta^2 + (1 + pred*f^2)*delta - (data-pred)*f^2 = 0.
        // Rationalize the root and scale by its linear coefficient: this
        // preserves delta near zero without subtracting nearly equal numbers.
        const double linear = 1. + scaledVariance;
        const double scaledShift = relativeDifference * (scaledVariance / linear);
        const double delta = 2. * scaledShift
            / (1. + std::sqrt(1. + 4. * scaledShift / linear));
        newmc = std::max(predVal * (1. + delta), std::numeric_limits<double>::min());
        const double pull = delta / fractional;
        penalty = .5 * pull * pull;

        // The same quadratic gives newmc-data =
        // (pred-data)*(1+delta)/(linear+delta). Keep this residual directly;
        // forming newmc first would round away small changes near the minimum.
        stableResidual = ((predVal - dataVal) / dataVal)
            * ((1. + delta) / (linear + delta));
        useStableResidual = true;
      }
      else{
        double temp = predVal * fractional * fractional - 1;
        // b^2 - 4ac in quadratic equation
        double temp2 = temp * temp + 4 * dataVal * fractional * fractional;
        if(temp2 < 0){
          if( throwIfInfLlh ){ LogThrow("Negative square root in Barlow Beeston"); }
          else{ return std::numeric_limits<double>::infinity(); }
        }

        // Solve for the positive beta
        double beta = (-1 * temp + sqrt(temp2)) / 2.;
        newmc = std::max(predVal * beta, std::numeric_limits<double>::min());
        // And penalise the movement in beta relative the mc uncertainty
        penalty = (beta - 1) * (beta - 1) / (2 * fractional * fractional);
      }
    }

    // And calculate the new Poisson likelihood.  For Barlow-Beeston newmc is
    // modified, so can only calculate Poisson likelihood after Barlow-Beeston
    double stat = 0;
    if (dataVal <= std::numeric_limits<double>::epsilon()) {
      // dataVal should be roughly an integer, so this safer, but roughly
      // equivalent to "dataVal == 0"
      stat = newmc;
    }
    else if (newmc > std::numeric_limits<double>::min()) {
      // The newMC value should not be a lot less than O(1), This protects
      // against small values (intentionally use epsilon() instead of min()
      // since this is relative to 1.0).
      const double residual = useStableResidual ? stableResidual : (newmc - dataVal) / dataVal;
      if (std::abs(residual) < 1.e-2) {
        // data * (r - log1p(r)), expanded through r^10. Subtracting
        // logarithms loses the O(r^2) signal near an Asimov minimum and
        // contaminates the finite differences used by Hesse.
        const double series = .5 + residual * (-1./3. + residual * (1./4.
            + residual * (-1./5. + residual * (1./6. + residual * (-1./7.
            + residual * (1./8. + residual * (-1./9. + residual / 10.)))))));
        stat = dataVal * residual * residual * series;
      }
      else if (std::abs(residual) < .5) {
        stat = dataVal * (residual - std::log1p(residual));
      }
      else {
        // Separate logs also handle extreme ratios without division overflow.
        stat = newmc - dataVal + dataVal*(TMath::Log(dataVal)-TMath::Log(newmc));
      }
    }
    else {
      // The mc predicted value is zero, and the data value is not zero.
      // Inconceivable!
      LogErrorIf(verboseLevel>=1) << "Data and predicted value give infinite statistical LLH / "
                                  << "Data: " << dataVal
                                  << " / Barlow Beeston adjusted MC: " << newmc
                                  << std::endl;
      const double mc = std::numeric_limits<double>::min();
      stat = mc - dataVal + dataVal*(TMath::Log(dataVal) - TMath::Log(mc));
    }

    // Build the chisq value based on previous calculations.
    double chisq =  2.0*stat;

    // Possibly apply the Barlow-Beeston penalty.
    if (not usePoissonLikelihood) chisq += 2.0 * penalty;

    // Warn when the expected value for a bin is going to zero.
    if (predVal <= 0.0
        and dataVal < std::numeric_limits<double>::epsilon()) [[unlikely]] {
      if( allowZeroMcWhenZeroData ) {
        // Need to warn the user something is wrong with the binning
        // definition, but they've asked to continue anyway.  This might
        // indicate that more MC stat would be needed, or the binning needs to
        // be reconsidered..
        LogErrorOnce
          << "Sample bin with no events in the data and MC bin."
          << "This is an ill conditioned problem. Please check your inputs."
          << std::endl;
      }
      else {
        static int messageBrake = 1000;
        if (messageBrake > 0) {
          --messageBrake;
          LogError
            << "Ill conditioned statistical LLH --"
            << " Data: " << dataVal
            << " / MC: " << predVal
            << " Adjusted MC: " << newmc
            << " / Stat: " << stat
            << " Penalty: " << penalty
            << " Total ChiSq: " << chisq
            << std::endl;
          LogErrorOnce
            << "Define allowZeroMcWhenZeroData in config to mute message"
            << std::endl;
        }
      }
    }

    if( throwIfInfLlh and not std::isfinite(chisq) ) GUNDAM_UNLIKELY_COMPILER_FLAG {
      LogError << "Infinite chi2: " << chisq << std::endl
               << GET_VAR_NAME_VALUE(bin_) << std::endl
               << GET_VAR_NAME_VALUE(predVal) << std::endl
               << GET_VAR_NAME_VALUE(dataVal) << std::endl
               << GET_VAR_NAME_VALUE(newmc) << std::endl
               << GET_VAR_NAME_VALUE(stat) << std::endl
               << GET_VAR_NAME_VALUE(penalty) << std::endl
               << GET_VAR_NAME_VALUE(mcuncert) << std::endl;
      LogThrow("Bad chisq for bin");
    }

    if(verboseLevel>=3){
      LogTrace << "Bin #" << bin_ << ": chisq(" << chisq << ") / predVal(" << predVal << ") / dataVal(" << dataVal << ")" << std::endl;
    }

    return chisq;
  }
  void BarlowBeestonBanff2022::createNominalMc(const Sample& modelSample_) const {
    LogNotice << "Creating nominal MC histogram for sample \"" << modelSample_.getName() << "\"" << std::endl;
    auto& nomHistErr = nomMcUncertList[&modelSample_];
    nomHistErr.reserve( modelSample_.getHistogram().getNbBins() );
    for( auto [binContent, binContext] : modelSample_.getHistogram().loop() ){
      nomHistErr.emplace_back( binContent.sqrtSumSqWeights );
      LogTraceIf(verboseLevel >= 2) << modelSample_.getName() << ": " << binContext.getBin().getIndex() << " -> " << binContent.sumWeights << " / " << binContent.sqrtSumSqWeights << std::endl;
    }
  }
  void BarlowBeestonBanff2022::printConfiguration() const{

    LogInfo << "Using BarlowLLH_BANFF_OA2021 parameters:" << std::endl;
    {
      LogScopeIndent;
      LogInfo << GET_VAR_NAME_VALUE(allowZeroMcWhenZeroData) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(usePoissonLikelihood) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(BBNoUpdateWeights) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(verboseLevel) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(throwIfInfLlh) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(expectedValueMinimum) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(fractionalErrorLimit) << std::endl;
    }

  }

}
#endif //GUNDAM_BARLOW_BEESTON_BANFF_2022_H
