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

    /// Write z = m + 1/2 and x = n/z. Then
    ///   D/2 = halfPoissonDeviance(n, mu) + mu*(log1p(w)/w - 1) + n*log1p(w) - logGammaTerm,
    ///   logGammaTerm = lnGamma(z+n) - lnGamma(z) - n*log(m).
    /// Each of the last three terms is of order n*w, so the MC correction keeps its relative
    /// precision when m is large. The derivatives follow from those with respect to m and w:
    ///   dD/dmu    = (2/mu) * ((mu-n)/(1+w) - 2*slope),   dD/dsigma = 4*slope/sigma,
    ///   slope = (mu-n)/(1+w) - m*log1p(w) + m*(digamma(z+n) - digamma(z)).
    /// slope is of order sigma^2 for small sigma and is formed below without cancellation.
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

      const long double ratio = sigma / mu;
      const long double m = 1 / (ratio * ratio); // effective number of MC events
      const long double w = sigma * ratio;       // effective weight, sigma^2/mu
      if( sigma == 0 or not std::isfinite(m) or w == 0 ) {
        // Infinite MC statistics: Poisson deviance, with the leading order-sigma^2 slope.
        const long double residual = mu - n;
        return {double(2 * GundamUtils::halfPoissonDeviance(n, mu)),
                double(n == 0 ? 2 : 2 * residual / mu),
                double(-2 * sigma * residual * residual / (mu * mu))};
      }

      // Logarithms of m and 1+w from logarithms of the inputs, so that an underflow of m
      // or an overflow of w (possible with negative event weights) stays finite.
      const long double logM = 2 * (std::log(mu) - std::log(sigma));
      const long double log1pW = std::isinf(w) ? 2 * std::log(sigma) - std::log(mu) : std::log1p(w);
      const long double z = m + .5L;
      const long double x = n / z;
      long double logGammaTerm, slope;
      if( z >= _stirlingThreshold_ ) {
        // Stirling series for lnGamma and digamma, differenced between z+n and z.
        const long double logGammaRemainder = stirlingRemainderDifference(z, x);
        const long double scaledDigammaRemainder = scaledDigammaRemainderDifference(z, x, m);
        logGammaTerm = z * xLog1pMinusX(x) - .5L * std::log1p(x) + logGammaRemainder + n * std::log1p(.5L / m);
        slope = mu * (-w / (1 + w) - log1pOverXMinusOne(w)) + n * w / (1 + w)
            + n * log1pOverXMinusOne(x) - .5L * std::log1p(x) + scaledDigammaRemainder;
      }
      else {
        logGammaTerm = logGamma(z + n) - logGamma(z) - n * logM;
        slope = (mu - n) / (1 + w) - m * log1pW + m * (digamma(z + n) - digamma(z));
      }

      const long double halfValue = GundamUtils::halfPoissonDeviance(n, mu)
                                    + mu * log1pOverXMinusOne(w) + n * log1pW - logGammaTerm;
      return {double(2 * halfValue),
              double(2 / mu * ((mu - n) / (1 + w) - 2 * slope)),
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
    // Above this argument the truncated Stirling series below are accurate to about 1e-17.
    static constexpr long double _stirlingThreshold_ = 20;
    static constexpr long double _halfLogTwoPi_ = 0.918938533204672741780329736405617639861L;

    // Coefficients of the Stirling series, for y >= _stirlingThreshold_:
    //   lnGamma(y) = (y-1/2) ln y - y + ln(2 pi)/2 + sum_k _stirlingSeries_[k] / y^(2k+1),
    //   digamma(y) = ln y - 1/(2y) + sum_k _digammaSeries_[k] / y^(2k+2).
    static constexpr long double _stirlingSeries_[6] = {1.L/12, -1.L/360, 1.L/1260, -1.L/1680, 1.L/1188, -691.L/360360};
    static constexpr long double _digammaSeries_[6] = {-1.L/12, 1.L/120, -1.L/252, 1.L/240, -1.L/132, 691.L/32760};

    static long double stirlingRemainder(long double y_) {
      long double out = 0;
      for( int k = 5; k >= 0; --k ) out = _stirlingSeries_[k] + out / (y_ * y_);
      return out / y_;
    }

    static long double digammaAsymptoticRemainder(long double y_) {
      long double out = 0;
      for( int k = 5; k >= 0; --k ) out = _digammaSeries_[k] + out / (y_ * y_);
      return -.5L / y_ + out / (y_ * y_);
    }

    // (z+n)^-p - z^-p with x = n/z, written as z^-p * expm1(-p log1p(x)) so that it
    // keeps its relative precision when n is much smaller than z.
    static long double powerDifference(long double z_, long double x_, int p_) {
      return std::pow(z_, -p_) * std::expm1(-p_ * std::log1p(x_));
    }

    // stirlingRemainder(z+n) - stirlingRemainder(z).
    static long double stirlingRemainderDifference(long double z_, long double x_) {
      long double out = 0;
      for( int k = 0; k < 6; ++k ) out += _stirlingSeries_[k] * powerDifference(z_, x_, 2 * k + 1);
      return out;
    }

    // m * [digammaAsymptoticRemainder(z+n) - digammaAsymptoticRemainder(z)]. Each term
    // c * [(z+n)^-p - z^-p] is formed as c * (m/z) * z^-(p-1) * expm1(-p log1p(x)), so that
    // the factor m enters before the small powers of z and nothing underflows.
    static long double scaledDigammaRemainderDifference(long double z_, long double x_, long double m_) {
      const long double scale = m_ / z_;
      long double out = -.5L * scale * std::expm1(-std::log1p(x_));
      for( int k = 0; k < 6; ++k ) {
        const int p = 2 * k + 2;
        out += _digammaSeries_[k] * scale * std::pow(z_, -(p - 1)) * std::expm1(-p * std::log1p(x_));
      }
      return out;
    }

    // lnGamma(y) for y > 0, by upward recurrence to the Stirling region.
    // Used instead of std::lgamma, which writes the global signgam and is not thread safe.
    static long double logGamma(long double y_) {
      long double product = 1;
      for( ; y_ < _stirlingThreshold_; y_ += 1 ) product *= y_;
      return (y_ - .5L) * std::log(y_) - y_ + _halfLogTwoPi_ + stirlingRemainder(y_)
             - std::log(product);
    }

    // digamma(y) for y > 0, by upward recurrence to the asymptotic region.
    static long double digamma(long double y_) {
      long double shift = 0;
      for( ; y_ < _stirlingThreshold_; y_ += 1 ) shift -= 1 / y_;
      return shift + std::log(y_) + digammaAsymptoticRemainder(y_);
    }

    // log1p(y)/y - 1 = -y * (1/2 - y/3 + y^2/4 - ...), equal to -y/2 for small y.
    static long double log1pOverXMinusOne(long double y_) {
      if( std::isinf(y_) ) return -1;
      if( std::abs(y_) >= .01L ) return std::log1p(y_) / y_ - 1;
      long double series = 0;
      for( int k = 20; k >= 1; --k ) series = 1.L / (k + 1) - y_ * series;
      return -y_ * series;
    }

    // (1+y) log1p(y) - y = sum_{k>=2} (-1)^k y^k / (k(k-1)), equal to y^2/2 for small y.
    static long double xLog1pMinusX(long double y_) {
      if( std::abs(y_) >= .01L ) return (1 + y_) * std::log1p(y_) - y_;
      long double series = 0;
      for( int k = 20; k >= 2; --k ) series = (k % 2 == 0 ? 1.L : -1.L) / (k * (k - 1)) + y_ * series;
      return series * y_ * y_;
    }
  };
}
#endif
