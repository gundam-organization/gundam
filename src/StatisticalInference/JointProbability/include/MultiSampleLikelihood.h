#ifndef GUNDAM_MULTI_SAMPLE_LIKELIHOOD_H
#define GUNDAM_MULTI_SAMPLE_LIKELIHOOD_H

#include "JointProbabilityBase.h"
#include "PoissonDeviance.h"

#include <cmath>
#include <limits>

namespace JointProbability {

  /// Arguelles, Schneider & Yuan, arXiv:2612.17778: multi-sample effective likelihood L_MS.
  /// It is the effective likelihood L_Eff of arXiv:1901.04645 with the MC rate integrated
  /// against the Jeffreys prior of the joint data and MC model, which removes the bias of
  /// L_Eff towards the MC component with the larger number of simulated events.
  ///
  /// One bin: observed count n, mu = sum(w), sigma = sqrt(sum(w^2)) of the current MC weights.
  ///   L_MS = beta^alpha Gamma(n+alpha) / (n! (1+beta)^(n+alpha) Gamma(alpha)) * sqrt(1 + 1/beta),
  ///   alpha = mu^2/sigma^2 + 1/2,  beta = mu/sigma^2.
  /// With the effective MC count m = mu^2/sigma^2 and effective weight w = sigma^2/mu = mu/m:
  ///   L_MS = Gamma(n+m+1/2) / (n! Gamma(m+1/2)) * w^n / (1+w)^(n+m).
  /// The objective is D = -2 ln L_MS + 2 ln Pois(n; n). The second term depends on the data only,
  /// and makes D tend to the Poisson deviance 2*(mu-n+n*log(n/mu)) as sigma -> 0.
  /// D can be slightly negative near mu = n: it is not a saturated deviance.
  /// All overloads take sigma=sqrt(sum(w^2)), not its square.
  class MultiSampleLikelihood : public JointProbabilityBase {
  public:
    using JointProbabilityBase::eval;
    [[nodiscard]] std::string getType() const override { return "MultiSampleLikelihood"; }
    struct Evaluation {
      double value{0};               // D
      double predictionGradient{0};  // dD/dmu at fixed sigma
      double uncertaintyGradient{0}; // dD/dsigma at fixed mu
    };

    /// Partial derivatives include the dependence of m and w on both mu and sigma:
    ///   dD/dmu = (2/mu) * ((mu-n)/(1+w) - 2*slope),   dD/dsigma = 4*slope/sigma,
    ///   slope  = (mu-n)/(1+w) - m*log1p(w) + m*(digamma(m+1/2+n) - digamma(m+1/2)).
    [[nodiscard]] static Evaluation evaluate(double data_, double pred_, double err_) {
      const double inf = std::numeric_limits<double>::infinity();
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if( not std::isfinite(data_) or not std::isfinite(pred_) or not std::isfinite(err_)
          or data_ < 0 or pred_ < 0 or err_ < 0 ) return {inf, nan, nan};
      const long double n = data_, mu = pred_, sigma = err_;
      if( mu == 0 ) {
        // Zero total MC weight with nonzero variance is outside this model.
        if( sigma != 0 or n != 0 ) return {inf, nan, nan};
        return {0, 2, 0};
      }

      const long double m = (mu / sigma) * (mu / sigma); // effective number of MC events
      if( sigma == 0 or not std::isfinite(m) ) {
        // Infinite MC statistics: Poisson deviance, with the leading order-sigma^2 slope.
        const long double pull = (mu - n) / mu;
        return {double(2 * GundamUtils::halfPoissonDeviance(n, mu)),
                double(n == 0 ? 2 : 2 * pull), double(-2 * sigma * pull * pull)};
      }

      // Gamma(m+1/2+n)/Gamma(m+1/2): for small m, the recurrence Gamma(y+1) = y*Gamma(y)
      // first moves the argument z up to where the Stirling series are accurate.
      long double shift = .5L, logGammaTerm = 0, digammaTerm = 0;
      for( ; m + shift < _stirlingThreshold_; shift += 1 ) {
        logGammaTerm -= std::log1p(n / (m + shift));
        digammaTerm += n / (m + shift) / (m + shift + n);
      }
      const long double z = m + shift, x = n / z;
      logGammaTerm += logGammaSeries(z + n) - logGammaSeries(z) - std::log1p(x) / 2;
      digammaTerm += digammaSeries(z + n) - digammaSeries(z);

      long double halfValue, slope;
      if( m + .5L < _stirlingThreshold_ ) {
        // log(1+w), with w = sigma^2/mu. If w overflows, it is taken from the inputs instead.
        const long double w = sigma * (sigma / mu);
        const long double log1pW = std::isfinite(w) ? std::log1p(w) : std::log(m + mu) - 2 * std::log(mu / sigma);
        halfValue = m * log1pW - z * std::log1p(x) - logGammaTerm
                    + (n == 0 ? 0 : n * std::log(n / (z + n) * ((m + mu) / mu)));
        slope = m * ((mu - n) / (m + mu) - log1pW + std::log1p(x) + x / (z + n) / 2 + digammaTerm);
      }
      else {
        // The terms of order m*log(m), mu and n cancel analytically. What remains has the form
        // y - m*log1p(y/m), which halfPoissonDeviance(m, m+y, y/m) evaluates without cancellation.
        const long double mcTerm = GundamUtils::halfPoissonDeviance(m, m + mu, mu / m);
        const long double dataTerm = GundamUtils::halfPoissonDeviance(z, z + n, x);
        halfValue = GundamUtils::halfPoissonDeviance(n, mu) - mcTerm + dataTerm - logGammaTerm
                    + n * (std::log1p(mu / m) - std::log1p((n + shift) / m));
        slope = (n - mu) * (mu / (m + mu)) + mcTerm - (m / z) * dataTerm
                - x * ((n + shift) / (z + n)) / 2 + m * digammaTerm;
      }
      return {double(2 * halfValue),
              double(2 / mu * ((mu - n) * (m / (m + mu)) - 2 * slope)),
              double(4 * slope / sigma)};
    }

    [[nodiscard]] double eval(double data_, double pred_, double err_, int) const override {
      return evaluate(data_, pred_, err_).value;
    }
    [[nodiscard]] double evalPredictionGradient(double data_, double pred_, double err_, int) const override {
      return evaluate(data_, pred_, err_).predictionGradient;
    }
    [[nodiscard]] double evalSqrtSumSqWeightsGradient(double data_, double pred_, double err_, int) const override {
      return evaluate(data_, pred_, err_).uncertaintyGradient;
    }
    [[nodiscard]] double evalWithPrediction(const SamplePair& pair_, double data_, double pred_, double err_, int bin_) const override {
      return isBinIgnored(pair_, bin_) ? 0 : eval(data_, pred_, err_, bin_);
    }
    [[nodiscard]] double evalPredictionGradient(const SamplePair& pair_, int bin_) const override {
      if( isBinIgnored(pair_, bin_) ) return 0;
      const auto& bin = pair_.model->getHistogram().getBinContentList().at(bin_);
      return evalPredictionGradient(pair_.data->getHistogram().getBinContentList().at(bin_).sumWeights,
                                    bin.sumWeights, bin.sqrtSumSqWeights, bin_);
    }
    [[nodiscard]] double evalSqrtSumSqWeightsGradient(const SamplePair& pair_, int bin_) const override {
      if( isBinIgnored(pair_, bin_) ) return 0;
      const auto& bin = pair_.model->getHistogram().getBinContentList().at(bin_);
      return evalSqrtSumSqWeightsGradient(pair_.data->getHistogram().getBinContentList().at(bin_).sumWeights,
                                         bin.sumWeights, bin.sqrtSumSqWeights, bin_);
    }

  protected:
    void configureImpl() override {
      _config_.clearFields();
      JointProbabilityBase::configureImpl();
      _config_.checkConfiguration();
    }

  private:
    // Above this argument the truncated Stirling series below are accurate to about 1e-16.
    static constexpr long double _stirlingThreshold_ = 20;

    // lnGamma(y) = (y-1/2) ln y - y + ln(2 pi)/2 + logGammaSeries(y).
    static long double logGammaSeries(long double y_) {
      const long double u = 1 / (y_ * y_);
      return (1.L/12 - u * (1.L/360 - u * (1.L/1260 - u * (1.L/1680 - u / 1188)))) / y_;
    }

    // digamma(y) = ln y - 1/(2y) + digammaSeries(y).
    static long double digammaSeries(long double y_) {
      const long double u = 1 / (y_ * y_);
      return -u * (1.L/12 - u * (1.L/120 - u * (1.L/252 - u * (1.L/240 - u / 132))));
    }
  };
}
#endif
