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

    /// D = Q + correction, with m = mu^2/sigma^2 the effective number of MC events:
    ///   Q = C(n; beta*mu) + C(m; beta*m),  C(a; b) = 2*(b - a - a*log(b/a)),  beta = (n+m)/(mu+m),
    ///   correction = -2*[c(n+m) - c(m)],  c(x) = log(Gamma(x+1/2) * exp(x) / (sqrt(2*pi) * x^x)).
    /// Q is the BarlowBeestonLitePoisson objective and carries the whole dependence on mu.
    /// The correction depends on n and m only and lies between -log(2) and 0.
    /// With H = D/2 as a function of (mu, m), beta minimises the expression defining Q, so
    ///   mu*dH/dmu = beta*mu - n,   m*dH/dm = C(m; beta*m)/2 + m*(c'(m) - c'(n+m)),
    /// and m = mu^2/sigma^2 gives  dD/dmu = 2*(mu*dH/dmu + 2*m*dH/dm)/mu,  dD/dsigma = -4*m*dH/dm/sigma.
    [[nodiscard]] static Evaluation evaluate(double data_, double pred_, double err_) {
      const double inf = std::numeric_limits<double>::infinity();
      const double nan = std::numeric_limits<double>::quiet_NaN();
      if( not std::isfinite(data_) or not std::isfinite(pred_) or not std::isfinite(err_)
          or data_ < 0 or pred_ < 0 or err_ < 0 ) return {inf, nan, nan};
      const double n = data_, mu = pred_, sigma = err_;
      if( mu == 0 ) {
        // Zero total MC weight with nonzero variance or nonzero data is outside this model.
        if( sigma != 0 or n != 0 ) return {inf, nan, nan};
        return {0, 2, 0};
      }

      const double m = (mu / sigma) * (mu / sigma);
      if( m > 1.e100 ) {
        // No MC uncertainty: Poisson deviance, with the leading order-sigma^2 slope.
        const double pull = (mu - n) / mu;
        return {double(2 * GundamUtils::halfPoissonDeviance(n, mu)), 2 * pull, -2 * sigma * pull * pull};
      }

      // Both terms of Q have the form a*(rho - 1 - log(rho)); each rho - 1 is formed
      // without cancellation and passed to halfPoissonDeviance as its residual.
      const double beta = (n + m) / (mu + m);
      const double betaMinusOne = (n - mu) / (mu + m);
      const double mcTerm = m == 0 ? 0 : double(GundamUtils::halfPoissonDeviance(m, beta * m, betaMinusOne));
      const double dataTerm = n == 0 ? mu * (m / (mu + m))
          : double(GundamUtils::halfPoissonDeviance(n, beta * mu, -betaMinusOne * (m / n)));

      // c(m) - c(n+m), and m times its derivative with respect to m.
      double correction = 0, correctionSlope = 0;
      if( n > 0 ) {
        const LogG low = logG(m), high = logG(n + m);
        correction = low.value - high.value;
        if( m > 0 ) correctionSlope = m * (low.derivative - high.derivative);
      }

      const double slope = mcTerm + correctionSlope;  // m*dH/dm
      return {2 * (dataTerm + mcTerm + correction),
              2 * ((mu - n) * (m / (mu + m)) + 2 * slope) / mu,
              -4 * slope / sigma};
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
    // c(x) = log(Gamma(x+1/2) * exp(x) / (sqrt(2*pi) * x^x)) and dc/dx, for x >= 0.
    // c -> -log(2)/2 for x -> 0 and c -> -1/(24*x) for large x; dc/dx diverges at x = 0.
    struct LogG { double value{0}; double derivative{0}; };
    static LogG logG(double x_) {
      // Stirling series c(x) = sum_k a[k] / x^(2k+1), used for x >= 10, where the first
      // omitted term is below 1e-17.
      static constexpr double a[8] = {-1./24, 7./2880, -31./40320, 127./215040, -511./608256,
                                      1414477./738017280, -8191./1277952, 118518239./4010803200.};
      // Below that, x is raised by one until the series applies:
      //   c(x)  - c(x+1)  = x*log(1+1/x) - 1 + log((x+1)/(x+1/2)),
      //   c'(x) - c'(x+1) = log(1+1/x) - 1/(x+1/2) = 2*(atanh(t) - t),  t = 1/(2x+1).
      LogG out;
      for( ; x_ < 10; x_ += 1 ) {
        const double t = 1 / (2 * x_ + 1);
        double atanhMinusT;  // t^3/3 + t^5/5 + ..., without cancellation for small t
        if( t < .2 ) {
          double series = 0;
          for( int k = 12; k >= 1; --k ) series = 1. / (2 * k + 1) + t * t * series;
          atanhMinusT = series * t * t * t;
        }
        else atanhMinusT = .5 * std::log1p(1 / x_) - t;
        out.value += (x_ > 0 ? x_ * std::log1p(1 / x_) : 0.) - 1 + std::log1p(t);
        out.derivative += 2 * atanhMinusT;
      }
      const double u = 1 / (x_ * x_);
      double value = 0, derivative = 0;
      for( int k = 7; k >= 0; --k ) {
        value = a[k] + u * value;
        derivative = -(2 * k + 1) * a[k] + u * derivative;
      }
      out.value += value / x_;
      out.derivative += derivative * u;
      return out;
    }
  };
}
#endif
