#include "gtest/gtest.h"

#include <string>
#include <vector>
#include <limits>

#include "JointProbability.h"
#include "BarlowBeeston.h"
#include "BarlowBeestonLiteGaussian.h"
#include "BarlowBeestonLitePoisson.h"
#include "MultiSampleLikelihood.h"

namespace {
    void configurePredictionSample(Sample& sample_, const std::string& name_) {
        JsonType config{
            {"name", name_},
            {"binning", {{"binningDefinition", {{{"name", "X"}, {"edges", {0, 1}}}}}}}
        };
        sample_.configure(ConfigReader(config));
        sample_.setIndex(0);
    }
}



TEST(jointProbability, PredictionValuesAreIndependentOfHostHistogram) {
    Sample model, data;
    configurePredictionSample(model, "model");
    configurePredictionSample(data, "data");
    SamplePair pair{&model, &data};
    model.getHistogram().getBinContentList()[0] = {20., 3.};
    data.getHistogram().getBinContentList()[0].sumWeights = 15.;
    std::unique_ptr<JointProbability::JointProbabilityBase> probability(
        JointProbability::makeJointProbability("PoissonLLH"));
    EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 17., 25., 11., 0),
                     probability->eval(17., 25., 11., 0));
    EXPECT_DOUBLE_EQ(model.getHistogram().getBinContentList()[0].sumWeights, 20.);
    EXPECT_DOUBLE_EQ(data.getHistogram().getBinContentList()[0].sumWeights, 15.);
}

TEST(jointProbability, PredictionPreservesBarlowBeestonUncertaintySettings) {
    for (bool fixedErrors : {false, true}) {
        SCOPED_TRACE(fixedErrors);
        Sample model, data;
        configurePredictionSample(model, "model");
        configurePredictionSample(data, "data");
        SamplePair pair{&model, &data};
        auto& content = model.getHistogram().getBinContentList()[0];
        content = {20., 3.};
        data.getHistogram().getBinContentList()[0].sumWeights = 15.;
        std::unique_ptr<JointProbability::JointProbabilityBase> probability(
            JointProbability::makeJointProbability("BarlowLLH_BANFF_OA2021"));
        probability->configure(ConfigReader(JsonType{{"BBNoUpdateWeights", fixedErrors}}));
        // The nominal MC uncertainty is captured before predictions vary.
        EXPECT_TRUE(std::isfinite(probability->eval(pair, 0)));
        content = {25., 11.};
        const double expected = probability->eval(pair, 0);
        // A detached prediction must use its supplied uncertainty, or the
        // cached nominal uncertainty when BBNoUpdateWeights requests it.
        content = {20., 3.};
        EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 15., 25., 11., 0), expected);
        EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 15., 25., 11., 0),
                         probability->eval(15., 25., fixedErrors ? 9. : 121., 0));
        EXPECT_DOUBLE_EQ(content.sumWeights, 20.);
        EXPECT_DOUBLE_EQ(content.sqrtSumSqWeights, 3.);
    }
}

TEST(jointProbability, PredictionPreservesDetectorUncertaintyFromSampleName) {
    for (const auto& name : {"SFGD FHC 0p", "SFGD RHC Nn", "WAGASCI #0pi PM-BM", "other"}) {
        SCOPED_TRACE(name);
        Sample model, data;
        configurePredictionSample(model, name);
        configurePredictionSample(data, "data");
        SamplePair pair{&model, &data};
        auto& content = model.getHistogram().getBinContentList()[0];
        content = {25., 11.};
        data.getHistogram().getBinContentList()[0].sumWeights = 15.;
        std::unique_ptr<JointProbability::JointProbabilityBase> probability(
            JointProbability::makeJointProbability("BarlowLLH_BANFF_OA2021_SFGD"));
        const double expected = probability->eval(pair, 0);
        content = {20., 3.};
        EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 15., 25., 11., 0), expected);
        EXPECT_DOUBLE_EQ(content.sumWeights, 20.);
        EXPECT_DOUBLE_EQ(content.sqrtSumSqWeights, 3.);
    }
}

TEST(jointProbability, BarlowBeestonResolvesPoissonDevianceNearTheMinimum) {
    std::unique_ptr<JointProbability::JointProbabilityBase> probability(
        JointProbability::makeJointProbability("BarlowLLH_BANFF_OA2021"));
    for (double data : {1.e-6, 1., 655.82092932695639, 1.e8, 1.e12}) {
        EXPECT_DOUBLE_EQ(probability->eval(data, data, 0., 0), 0.);
        for (double relativeStep : {-1.e-4, -1.e-7, -1.e-10, 1.e-10, 1.e-7, 1.e-4}) {
            const double prediction = data * (1. + relativeStep);
            const long double delta = (static_cast<long double>(prediction) - data) / data;
            // Independent expansion. The first omitted
            // term is O(delta^6), below the tolerance for these probes.
            const long double expected = 2.L * data * delta * delta
                * (.5L - delta / 3.L + delta * delta / 4.L - delta * delta * delta / 5.L);
            const double actual = probability->eval(data, prediction, 0., 0);
            SCOPED_TRACE(::testing::Message() << "data=" << data << ", step=" << relativeStep);
            EXPECT_GT(actual, 0.);
            EXPECT_NEAR(actual, double(expected), double(expected) * 5.e-13);
        }
    }
}

TEST(jointProbability, BarlowBeestonResolvesMcUncertaintyNearTheMinimum) {
    std::unique_ptr<JointProbability::JointProbabilityBase> probability(
        JointProbability::makeJointProbability("BarlowLLH_BANFF_OA2021"));
    for (bool poissonOnly : {false, true}) {
        probability->configure(ConfigReader(JsonType{{"usePoissonLikelihood", poissonOnly}}));
        for (double data : {1.e-6, 1., 3.6494374068937234, 655.82092932695639, 1.e12}) {
            for (double varianceRatio : {1.e-8, .1, 1., 10., 1.e8}) {
                const double variance = data * varianceRatio;
                // Exact equality is one point on the same stable curve.
                EXPECT_DOUBLE_EQ(probability->eval(data, data, variance, 0), 0.);
                for (double prediction : {std::nextafter(data, 0.), std::nextafter(data, 2.*data),
                                          data*(1.-1.e-10), data*(1.+1.e-10),
                                          data*(1.-.009), data*(1.+.009)}) {
                    SCOPED_TRACE(::testing::Message() << "data=" << data << ", prediction="
                        << prediction << ", variance ratio=" << varianceRatio
                        << ", poisson only=" << poissonOnly);
                    // Independent reference: Newton iteration on the beta shift
                    // in long double, followed by a Poisson deviance series.
                    const long double pred = prediction;
                    const long double fractionalSq = static_cast<long double>(variance) / (pred*pred);
                    const long double linear = 1.L + pred*fractionalSq;
                    const long double constant = (pred-data)*fractionalSq;
                    long double shift = 0.L;
                    for (int i = 0; i < 12; ++i) {
                        shift -= (shift*shift + linear*shift + constant) / (2.L*shift + linear);
                    }
                    const long double residual = -shift*(1.L+shift)/(fractionalSq*data);
                    long double series = 0.L;
                    long double power = residual*residual;
                    for (int order = 2; order <= 16; ++order) {
                        series += (order%2 == 0 ? power : -power)/order;
                        power *= residual;
                    }
                    const long double expected = 2.L*data*series
                        + (poissonOnly ? 0.L : shift*shift/fractionalSq);
                    const double actual = probability->eval(data, prediction, variance, 0);
                    EXPECT_GT(actual, 0.);
                    EXPECT_NEAR(actual, double(expected), double(expected)*2.e-12);
                }
            }
        }
    }
}

// Test that the joint probability constructor builds things.
TEST(jointProbability, Construction) {
    std::vector<std::string> names{
        "LeastSquares",
        "Chi2",
        "PoissonLLH",
        "BarlowBeeston",
        "BarlowBeestonLiteGaussian",
        "BarlowBeestonLitePoisson",
        "BarlowLLH_BANFF_OA2020",
        "BarlowLLH_BANFF_OA2021",
        "BarlowLLH_BANFF_OA2021_SFGD",
        "MultiSampleLLH",
    };

    for (std::string prob : names) {
        std::unique_ptr<JointProbability::JointProbabilityBase>
            jointProb(JointProbability::makeJointProbability(prob));
        EXPECT_NE(jointProb,nullptr) << prob << " not constructed";
    }
}

TEST(jointProbability, LeastSquares_Continuity) {

    std::unique_ptr<JointProbability::JointProbabilityBase>
        jointProb(JointProbability::makeJointProbability(
                      "LeastSquares"));
    double data = 20.0;
    double origPred = std::max(1.0, data);
    double fracErr = 1.0/sqrt(origPred);
    double origErr = fracErr * origPred;;
    double predErr = fracErr * origPred;;

    // Check the continuity for values less than the observation
    double lastP = -1;
    double lastPred = 0.0;
    for (double pred = origPred; pred != lastPred; pred *= 0.9) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation
    lastP = -1;
    lastPred = 0.0;
    for (double pred = origPred; pred < 20*origPred; pred *= 1.01) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

}

TEST(jointProbability, ChiSquared_Continuity) {

    std::unique_ptr<JointProbability::JointProbabilityBase>
        jointProb(JointProbability::makeJointProbability(
                      "Chi2"));
    double data = 20.0;
    double origPred = std::max(1.0, data);
    double fracErr = 1.0/sqrt(origPred);
    double origErr = fracErr * origPred;;
    double predErr = fracErr * origPred;;

    // Check the continuity for values less than the observation
    double lastP = -1;
    double lastPred = 0.0;
    for (double pred = origPred; pred != lastPred; pred *= 0.9) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation
    lastP = -1;
    lastPred = 0.0;
    for (double pred = origPred; pred < 20*origPred; pred *= 1.01) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

}

TEST(jointProbability, PoissonLLH_Continuity) {

    std::unique_ptr<JointProbability::JointProbabilityBase>
        jointProb(JointProbability::makeJointProbability(
                      "PoissonLLH"));
    double data = 20.0;
    double origPred = std::max(1.0, data);
    double fracErr = 1.0/sqrt(origPred);
    double origErr = fracErr * origPred;;
    double predErr = fracErr * origPred;;

    // Check the continuity for values less than the observation
    double lastP = -1;
    double lastPred = 0.0;
    for (double pred = origPred; pred != lastPred; pred *= 0.9) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation
    lastP = -1;
    lastPred = 0.0;
    for (double pred = origPred; pred < 20*origPred; pred *= 1.01) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

}

TEST(jointProbability, OA2021_NoUpdateErr_Continuity) {

    std::unique_ptr<JointProbability::JointProbabilityBase>
        jointProb(JointProbability::makeJointProbability(
                      "BarlowLLH_BANFF_OA2021"));
    double data = 20.0;
    double origPred = std::max(1.0, data);
    double overSample = 10.0;
    double fracErr = 1.0/sqrt(overSample*origPred);
    double origErr = fracErr * origPred;;
    double predErr = fracErr * origPred;;

    // Check the continuity for values less than the observation
    double lastP = -1;
    double lastPred = 0.0;
    for (double pred = origPred; pred != lastPred; pred *= 0.9) {
        predErr = origErr;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,(0.99999)*lastP)
            << "Not monotonic for"
            << " data: " << data
            << " prediction: " << pred
            << " error: " << predErr
            << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation
    lastP = -1;
    lastPred = 0.0;
    for (double pred = origPred; pred < 20*origPred; pred *= 1.01) {
        predErr = origErr;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation with zero
    // data.
    lastP = -1;
    lastPred = 0.0;
    data = 0.0;
    for (double pred = 0.0; pred < 20.0;
         pred += std::numeric_limits<double>::min() + 1.01*pred) {
        predErr = origErr;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

}

TEST(jointProbability, OA2021_UpdateErr_Continuity) {

    std::unique_ptr<JointProbability::JointProbabilityBase>
        jointProb(JointProbability::makeJointProbability(
                      "BarlowLLH_BANFF_OA2021"));
    double data = 20.0;
    double origPred = std::max(1.0, data);
    double overSample = 10.0;
    double fracErr = 1.0/sqrt(overSample*origPred);
    double origErr = fracErr * origPred;;
    double predErr = fracErr * origPred;;

    // Check the continuity for values less than the observation
    double lastP = -1;
    double lastPred = 0.0;
    for (double pred = origPred; pred != lastPred; pred *= 0.9) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,(0.99999)*lastP)
            << "Not monotonic for"
            << " data: " << data
            << " prediction: " << pred
            << " error: " << predErr
            << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation
    lastP = -1;
    lastPred = 0.0;
    for (double pred = origPred; pred < 20*origPred; pred *= 1.01) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

    // Check the continuity for values greater than the observation with zero
    // data.
    lastP = -1;
    lastPred = 0.0;
    data = 0.0;
    for (double pred = 0.0; pred < 20.0;
         pred += std::numeric_limits<double>::min() + 1.01*pred) {
        predErr = fracErr*pred;
        double newP = jointProb->eval(data, pred, predErr,0);
        ASSERT_FALSE(std::isnan(newP)) << "Not a number for"
                                       << " data: " << data
                                       << " prediction: " << pred
                                       << " error: " << predErr;
        ASSERT_GE(newP,lastP) << "Not monotonic for"
                              << " data: " << data
                              << " prediction: " << pred
                              << " error: " << predErr
                              << " prob: " << newP << " (" << lastP << ")";
        lastP = newP;
        lastPred = pred;
    }

}

TEST(jointProbability, ExactBarlowBeestonSingleSource) {
    using BB = JointProbability::BarlowBeeston;
    for (double n : {0., 1., 20., 1000.}) {
        for (double a : {1., 20., 1000.}) {
            for (double p : {.001, .5, 2., 100.}) {
                const auto result = BB::evaluateSources(n, {{a, p}});
                const double fitted = (n+a)/(1+p);
                EXPECT_NEAR(result.fittedCounts[0], fitted, fitted*2.e-14);
                const double expected = 2*(p*fitted-n + (n == 0 ? 0 : n*std::log(n/(p*fitted)))
                    + fitted-a + a*std::log(a/fitted));
                EXPECT_NEAR(result.value, expected, 1.e-10*(1+expected));
            }
        }
    }
}

TEST(jointProbability, ExactBarlowBeestonEmptySourcesAndStationarity) {
    using BB = JointProbability::BarlowBeeston;
    // An empty template with the largest scale can acquire a positive mean.
    const auto boundary = BB::evaluateSources(10, {{0, 2}, {1, .1}});
    EXPECT_NEAR(boundary.prediction, 10./1.5, 1.e-13);
    EXPECT_GT(boundary.fittedCounts[0], 0);
    EXPECT_NEAR(boundary.fittedCounts[1], 1./.95, 1.e-13);
    EXPECT_DOUBLE_EQ(BB::evaluateSources(0, {{0, 2}}).value, 0);
    EXPECT_TRUE(std::isinf(BB::evaluateSources(10, {}).value));
    const std::vector<BB::Source> sources{{12, .2}, {3, 4}, {0, .8}};
    for (double n : {0., 1., 30., 100.}) {
        const auto result = BB::evaluateSources(n, sources, 2);
        for (size_t i = 0; i < sources.size(); ++i) {
            if (sources[i].count == 0) continue;
            const double a = result.fittedCounts[i];
            const double score = sources[i].scale*(1-n/result.prediction)+1-sources[i].count/a;
            EXPECT_NEAR(score, 0, 1.e-12);
            auto up = sources, down = sources;
            const double step = sources[i].scale*1.e-5;
            up[i].scale += step;
            down[i].scale -= step;
            EXPECT_NEAR(result.scaleGradients[i],
                (BB::evaluateSources(n, up, 2).value-BB::evaluateSources(n, down, 2).value)/(2*step), 1.e-6);
        }
    }
    BB probability;
    EXPECT_THROW((void)probability.eval(10, 12, 2, 0), std::logic_error);
    EXPECT_THROW((void)BB::evaluateSources(1, {{1.5, 1}}), std::invalid_argument);
}

TEST(jointProbability, LiteGaussianMatchesValidatedBanffAndHasAnalyticGradients) {
    using Gaussian = JointProbability::BarlowBeestonLiteGaussian;
    std::unique_ptr<JointProbability::JointProbabilityBase> legacy(
        JointProbability::makeJointProbability("BarlowLLH_BANFF_OA2021"));
    for (double n : {0., 1., 20., 1.e6}) {
        for (double mu : {.1, 2., 20., 1000.}) {
            for (double sigma : {0., .1, 2., 100.}) {
                const auto result = Gaussian::evaluate(n, mu, sigma);
                EXPECT_NEAR(result.value, legacy->eval(n, mu, sigma*sigma, 0), 2.e-9*(1+result.value));
                const double step = mu*1.e-5;
                EXPECT_NEAR(result.predictionGradient,
                    (Gaussian::evaluate(n, mu+step, sigma).value-Gaussian::evaluate(n, mu-step, sigma).value)/(2*step),
                    1.e-4*(1+std::abs(result.predictionGradient)));
                if (sigma == 0) continue;
                const double errorStep = sigma*1.e-5;
                EXPECT_NEAR(result.uncertaintyGradient,
                    (Gaussian::evaluate(n, mu, sigma+errorStep).value-Gaussian::evaluate(n, mu, sigma-errorStep).value)/(2*errorStep),
                    1.e-4*(1+std::abs(result.uncertaintyGradient)));
            }
        }
    }
}

TEST(jointProbability, LiteGaussianBoundariesAndSmallDisplacements) {
    using Gaussian = JointProbability::BarlowBeestonLiteGaussian;
    EXPECT_DOUBLE_EQ(Gaussian::evaluate(0, 0, 0).value, 0);
    EXPECT_TRUE(std::isinf(Gaussian::evaluate(1, 0, 0).value));
    EXPECT_TRUE(std::isinf(Gaussian::evaluate(-1, 2, 1).value));
    EXPECT_DOUBLE_EQ(Gaussian::evaluate(0, 1, 2).value, .25);
    for (double n : {1.e-100, 1., 1.e100}) {
        const double sigma = std::sqrt(n);
        EXPECT_DOUBLE_EQ(Gaussian::evaluate(n, n, sigma).value, 0);
        const double mu = n*(1+1.e-10);
        const double expected = (mu-n)*(mu-n)/(n+sigma*sigma);
        EXPECT_NEAR(Gaussian::evaluate(n, mu, sigma).value, expected, expected*1.e-8);
    }
    EXPECT_TRUE(std::isfinite(Gaussian::evaluate(10, 1.e-300, 1).value));
    EXPECT_TRUE(std::isfinite(Gaussian::evaluate(10, 0, 1.e-300).value));
    EXPECT_NEAR(Gaussian::evaluate(10, 2, 1.e-300).predictionGradient, -8., 1.e-13);
    EXPECT_TRUE(std::isfinite(Gaussian::evaluate(10, 1.e300, 1.e300).value));
}


TEST(jointProbability, LiteLikelihoodsUseCurrentErrorsAndAnalyticSampleGradients) {
    Sample model, data;
    configurePredictionSample(model, "model");
    configurePredictionSample(data, "data");
    SamplePair pair{&model, &data};
    auto& bin = model.getHistogram().getBinContentList()[0];
    data.getHistogram().getBinContentList()[0].sumWeights = 15;
    for (const auto& type : {"BarlowBeestonLiteGaussian", "BarlowBeestonLitePoisson", "MultiSampleLLH"}) {
        SCOPED_TRACE(type);
        std::unique_ptr<JointProbability::JointProbabilityBase> probability(
            JointProbability::makeJointProbability(type));
        probability->configure(ConfigReader(JsonType::object()));
        bin = {25, 3};
        const double original = probability->eval(pair, 0);
        bin = {25, 11};
        EXPECT_NE(probability->eval(pair, 0), original);
        EXPECT_DOUBLE_EQ(probability->eval(pair, 0), probability->eval(15, 25, 11, 0));
        EXPECT_DOUBLE_EQ(probability->evalPredictionGradient(pair, 0), probability->evalPredictionGradient(15, 25, 11, 0));
        EXPECT_DOUBLE_EQ(probability->evalSqrtSumSqWeightsGradient(pair, 0), probability->evalSqrtSumSqWeightsGradient(15, 25, 11, 0));
        EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 15, 30, 7, 0), probability->eval(15, 30, 7, 0));
        EXPECT_DOUBLE_EQ(bin.sumWeights, 25);
        EXPECT_DOUBLE_EQ(bin.sqrtSumSqWeights, 11);
        probability->configure(ConfigReader(JsonType{{"ignoreBinsWithZeroPredictionAtPrior", true}}));
        bin = {0, 0};
        probability->updateZeroPredictionBinsAtPriorFlag({pair});
        bin = {25, 11};
        EXPECT_DOUBLE_EQ(probability->eval(pair, 0), 0);
        EXPECT_DOUBLE_EQ(probability->evalWithPrediction(pair, 15, 30, 7, 0), 0);
        EXPECT_DOUBLE_EQ(probability->evalPredictionGradient(pair, 0), 0);
        EXPECT_DOUBLE_EQ(probability->evalSqrtSumSqWeightsGradient(pair, 0), 0);
    }
}

TEST(jointProbability, LitePoissonMatchesExactSingleTemplate) {
    using Lite = JointProbability::BarlowBeestonLitePoisson;
    using Exact = JointProbability::BarlowBeeston;
    for (double count : {1., 5., 100., 1.e6}) {
        for (double scale : {.01, .2, 2., 100.}) {
            for (double n : {0., 1., 10., 1000.}) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << ", a=" << count << ", scale=" << scale);
                const double mu = count*scale, sigma = std::sqrt(count)*scale;
                const auto actual = Lite::evaluate(n, mu, sigma);
                const auto expected = Exact::evaluateSources(n, {{count, scale}});
                EXPECT_NEAR(actual.value, expected.value, 2.e-12*(1+expected.value));
                // Along a source normalization variation, mu and sigma both vary.
                const double scaleDerivative = count*actual.predictionGradient + std::sqrt(count)*actual.uncertaintyGradient;
                EXPECT_NEAR(scaleDerivative, expected.scaleGradients[0], 2.e-10*(1+std::abs(expected.scaleGradients[0])));
            }
        }
    }
}

TEST(jointProbability, LitePoissonAnalyticGradients) {
    using Lite = JointProbability::BarlowBeestonLitePoisson;
    for (double n : {0., 1., 20., 1.e6}) {
        for (double mu : {.1, 2., 20., 1000.}) {
            for (double sigma : {.01, 2., 100.}) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << ", mu=" << mu << ", sigma=" << sigma);
                const auto actual = Lite::evaluate(n, mu, sigma);
                const double h = mu*1.e-5, k = sigma*1.e-5;
                const double predDerivative = (Lite::evaluate(n, mu+h, sigma).value-Lite::evaluate(n, mu-h, sigma).value)/(2*h);
                const double errDerivative = (Lite::evaluate(n, mu, sigma+k).value-Lite::evaluate(n, mu, sigma-k).value)/(2*k);
                EXPECT_GE(actual.value, 0);
                EXPECT_NEAR(actual.predictionGradient, predDerivative, 2.e-5*(1+std::abs(predDerivative)));
                EXPECT_NEAR(actual.uncertaintyGradient, errDerivative, 2.e-5*(1+std::abs(errDerivative)));
            }
        }
    }
}

TEST(jointProbability, LitePoissonLimitsAndStability) {
    using Lite = JointProbability::BarlowBeestonLitePoisson;
    EXPECT_DOUBLE_EQ(Lite::evaluate(0, 0, 0).value, 0);
    EXPECT_TRUE(std::isinf(Lite::evaluate(1, 0, 0).value));
    EXPECT_TRUE(std::isinf(Lite::evaluate(0, 0, 1).value));
    EXPECT_TRUE(std::isinf(Lite::evaluate(-1, 2, 1).value));
    EXPECT_TRUE(std::isinf(Lite::evaluate(1, 2, -1).value));
    EXPECT_NEAR(Lite::evaluate(0, 5, 0).value, 10, 1.e-14);
    EXPECT_NEAR(Lite::evaluate(3, 5, 0).predictionGradient, .8, 1.e-14);
    for (double n : {1.e-100, 1., 1.e100}) {
        for (double sigma : {std::sqrt(n)*.1, std::sqrt(n), std::sqrt(n)*10}) {
            EXPECT_DOUBLE_EQ(Lite::evaluate(n, n, sigma).value, 0);
            for (double mu : {std::nextafter(n, 0.), std::nextafter(n, 2*n), n*(1+1.e-10)}) {
                const long double difference = static_cast<long double>(mu)-n;
                const double expected = double(difference*difference/(n+static_cast<long double>(sigma)*sigma));
                const auto actual = Lite::evaluate(n, mu, sigma);
                EXPECT_GT(actual.value, 0);
                EXPECT_NEAR(actual.value, expected, expected*1.e-9);
            }
        }
    }
    for (const auto& point : std::vector<std::vector<double>>{{10, 1.e-300, 1}, {10, 1.e300, 1.e300},
            {10, 2, 1.e-300}, {10, 2, 1.e300}, {0, 1.e300, 1.e300}}) {
        const auto actual = Lite::evaluate(point[0], point[1], point[2]);
        EXPECT_TRUE(std::isfinite(actual.value));
        EXPECT_TRUE(std::isfinite(actual.predictionGradient));
        EXPECT_TRUE(std::isfinite(actual.uncertaintyGradient));
        EXPECT_GE(actual.value, 0);
    }
    // Infinite MC-statistics limit.
    EXPECT_NEAR(Lite::evaluate(10, 2, 1.e-100).value, 2*(2-10+10*std::log(5)), 1.e-11);
}


// Reference values of D = -2 ln L_MS + 2 ln Pois(n; n) and its partial derivatives
// with respect to mu and sigma, computed with 400-digit arithmetic (mpmath) from
// L_MS = Gamma(n+m+1/2) / (n! Gamma(m+1/2)) * s^n / (1+s)^(n+m), m = mu^2/sigma^2, s = sigma^2/mu.
// The last four rows lie just below and above m = 10 and n + m = 10, where the evaluation
// of the correction changes from a recurrence to the Stirling series.
TEST(jointProbability, MultiSampleMatchesHighPrecisionReference) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    // {n, mu, sigma, D, dD/dmu, dD/dsigma}
    const std::vector<std::vector<double>> reference{
        {0, 1, 0.5, 1.7851484105136780461, 1.9702968210273560923, -0.74059364205471218452},
        {0, 20, 2, 36.464311358790925242, 1.9797644692124258576, -3.130978025457591909},
        {1, 2, 1, 0.43279064864898629187, 0.79927642042087061138, -0.26521950750840788943},
        {3, 5, 2, 0.55201024334468404784, 0.53715827757425778203, -0.23178458282453334397},
        {10, 8, 3, 0.20229079007615699918, -0.20423935277903146893, -0.082812706314739612275},
        {20, 20, 1, -9.9206245784711353088e-6, 1.9368818254936779994e-6, -0.000038737636509873559989},
        {20, 20, 10, -0.017286942911381653932, 0.0020033993874211045414, -0.0040067987748422090827},
        {15, 25, 11, 0.90556346967187586203, 0.19704540462119199738, -0.13649796193483859928},
        {100, 90, 5, 0.83241823804523612639, -0.16977631067819780648, -0.074461190401135135578},
        {100, 90, 60, -0.010551287074895939098, -0.0040751146481193511638, -0.0020174093286339813844},
        {1000, 1100, 30, 5.231749883976832227, 0.10420609414237957125, -0.15422345188725094584},
        {1e6, 1.001e6, 100, 0.98945248485919099859, 0.0019782589146995645817, -0.00019567283898171969116},
        {1e6, 1e6, 1e-3, -8.3333333333250006939e-32, 3.3333333333283336109e-37, -3.3333333333283335415e-28},
        {10, 2, 1e-4, 16.188758088682009353, -7.9999998000000039229, -0.0031999999255416683322},
        {5, 4, 1e-4, 0.23143551251709755919, -0.49999999843750000465, -0.000012499999938802084178},
        {2.5, 3.7, 0.8, 0.38105259516007687444, 0.58073540322039405376, -0.12829755325837756515},
        {50, 1, 1, 60.779290830654654251, 36.191182013648440174, -85.191182013648440174},
        {1, 50, 40, 7.540291768462860117, 0.31706344518331002943, -0.32208688223671329437},
        {3, 19.5, 6.1665, 10.072631174192041372, 1.1075808424722099901, -1.6884012322768970765},
        {3, 19.5, 6.1664, 10.072800015886166334, 1.1075944180274711728, -1.6884326502822936493},
        {3, 19.5, 7.3704, 8.2566933584648792138, 0.95295128376244471309, -1.3385610531150998775},
        {3, 19.5, 7.3703, 8.2568272158899312004, 0.95296332172793819892, -1.3385874480092109238},
    };
    for (const auto& point : reference) {
        SCOPED_TRACE(::testing::Message() << "n=" << point[0] << ", mu=" << point[1] << ", sigma=" << point[2]);
        const auto actual = MultiSample::evaluate(point[0], point[1], point[2]);
        // Absolute tolerances scale with n and mu, the size of the terms that cancel.
        const double scale = 1 + point[0] + point[1];
        EXPECT_NEAR(actual.value, point[3], 1.e-13*scale + 1.e-12*std::abs(point[3]));
        EXPECT_NEAR(actual.predictionGradient, point[4], 1.e-12*(1 + std::abs(point[4])));
        EXPECT_NEAR(actual.uncertaintyGradient, point[5], 1.e-12*(1 + std::abs(point[5])));
    }
}

// Two MC components with 2000 and 45 events and n = 1000 observed, as in the
// degenerate-valley example of arXiv:2612.17778. Along mu_s + mu_b = n the effective
// likelihood L_Eff varies by 2.5 units of -2 ln L (2.95, 1.90, 0.49); L_MS varies by 0.0014.
TEST(jointProbability, MultiSampleHasNoTiltAlongDegenerateDirection) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    const double n = 1000, signalCount = 2000, backgroundCount = 45;
    auto objective = [&](double signal, double background) {
        const double signalWeight = signal/signalCount, backgroundWeight = background/backgroundCount;
        const double variance = signalWeight*signalWeight*signalCount + backgroundWeight*backgroundWeight*backgroundCount;
        return MultiSample::evaluate(n, signal + background, std::sqrt(variance)).value;
    };
    for (double signal : {100., 500., 900.}) {
        EXPECT_NEAR(objective(signal, n - signal), 0, 2.e-3);
    }
    // Off the valley the objective rises as usual (400-digit reference value).
    EXPECT_NEAR(objective(500, 400), 2.0471858, 1.e-7);
}

TEST(jointProbability, MultiSampleAnalyticGradients) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    // sigma values cover effective counts m = (mu/sigma)^2 on both sides of the
    // switch between the recurrence and the Stirling series (m = 10).
    for (double n : {0., 1., 20., 1.e6}) {
        for (double mu : {.1, 2., 20., 1000.}) {
            for (double sigma : {.01, mu/std::sqrt(9.9), mu/std::sqrt(10.1), 2., 100.}) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << ", mu=" << mu << ", sigma=" << sigma);
                const auto actual = MultiSample::evaluate(n, mu, sigma);
                const double h = mu*1.e-5, k = sigma*1.e-5;
                const double predDerivative = (MultiSample::evaluate(n, mu+h, sigma).value - MultiSample::evaluate(n, mu-h, sigma).value)/(2*h);
                const double errDerivative = (MultiSample::evaluate(n, mu, sigma+k).value - MultiSample::evaluate(n, mu, sigma-k).value)/(2*k);
                EXPECT_TRUE(std::isfinite(actual.value));
                EXPECT_NEAR(actual.predictionGradient, predDerivative, 2.e-5*(1+std::abs(predDerivative)));
                EXPECT_NEAR(actual.uncertaintyGradient, errDerivative, 2.e-5*(1+std::abs(errDerivative)));
            }
        }
    }
}

// D = Q + correction, where Q is the BarlowBeestonLitePoisson objective and the
// correction depends only on n and m = mu^2/sigma^2 and lies between -log(2) and 0.
// With LitePoissonMatchesExactSingleTemplate this also shows that, for a single template
// of unweighted events, L_MS is proportional to the Barlow-Beeston profile likelihood.
TEST(jointProbability, MultiSampleIsLitePoissonPlusBoundedCorrection) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    using Lite = JointProbability::BarlowBeestonLitePoisson;
    for (double n : {0., 1., 7., 300., 1.e5}) {
        for (double m : {.5, 4., 10., 250., 1.e6}) {
            SCOPED_TRACE(::testing::Message() << "n=" << n << ", m=" << m);
            auto correction = [&](double mu) {
                const double sigma = mu/std::sqrt(m);
                return MultiSample::evaluate(n, mu, sigma).value - Lite::evaluate(n, mu, sigma).value;
            };
            const double reference = correction(.5*n + 1.);
            EXPECT_LE(reference, 1.e-12);
            EXPECT_GE(reference, -std::log(2.));
            if (n == 0) { EXPECT_NEAR(reference, 0, 1.e-12); }
            for (double mu : {.01, 3., 2.*n + 5., 1.e7}) {
                EXPECT_NEAR(correction(mu), reference, 1.e-12*(1 + n + mu));
            }
        }
    }
}

// The scan of the *_Continuity tests above. With data = 20 and a fixed relative MC
// uncertainty, the objective stays finite and never decreases as the prediction moves
// away from the data, down to the smallest positive number and up to 1e300.
TEST(jointProbability, MultiSampleLLH_Continuity) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    const double data = 20, relativeError = 1/std::sqrt(data);
    for (double factor : {.9, 1.01}) {
        double lastValue = MultiSample::evaluate(data, data, relativeError*data).value, lastPred = data;
        for (double pred = data*factor; pred != lastPred and pred < 1.e300; pred *= factor) {
            const double value = MultiSample::evaluate(data, pred, relativeError*pred).value;
            ASSERT_TRUE(std::isfinite(value)) << "prediction: " << pred;
            ASSERT_GE(value, lastValue) << "prediction: " << pred;
            lastValue = value;
            lastPred = pred;
        }
    }
}

// Edges of the physical region. Weights that are not negative give sigma^2 <= mu * (largest weight),
// so a prediction can reach zero only together with its uncertainty.
TEST(jointProbability, MultiSampleLLH_EdgeCases) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    // Data -> 0 with MC present: continuous.
    EXPECT_DOUBLE_EQ(MultiSample::evaluate(1.e-300, 5, 2).value, MultiSample::evaluate(0, 5, 2).value);
    EXPECT_NEAR(MultiSample::evaluate(1.e-3, 5, 2).value, MultiSample::evaluate(0, 5, 2).value, .02);
    // MC -> 0, here one MC event of weight w -> 0. Without data the objective tends to its value 0
    // for the empty bin. With data it rises without bound, as the Poisson deviance does.
    double last = 0;
    for (double w : {1.e-3, 1.e-30, 1.e-100, 1.e-300}) {
        SCOPED_TRACE(w);
        EXPECT_NEAR(MultiSample::evaluate(0, w, w).value, 0, 2.*w);
        const double withData = MultiSample::evaluate(10, w, w).value;
        EXPECT_TRUE(std::isfinite(withData));
        EXPECT_GT(withData, last + 100);
        last = withData;
    }
    // Not-a-number and infinite inputs are rejected like negative ones.
    for (double bad : {nan, inf, -inf}) {
        EXPECT_TRUE(std::isinf(MultiSample::evaluate(bad, 2, 1).value));
        EXPECT_TRUE(std::isinf(MultiSample::evaluate(1, bad, 1).value));
        EXPECT_TRUE(std::isinf(MultiSample::evaluate(1, 2, bad).value));
    }
    // Finite value and derivatives for all magnitudes from 1e-30 to 1e30.
    for (double n : {0., 1.e-30, 1., 20., 1.e30}) {
        for (double mu : {1.e-30, 1.e-15, 1., 1.e15, 1.e30}) {
            for (double sigma : {0., 1.e-30, 1.e-15, 1., 1.e15, 1.e30}) {
                SCOPED_TRACE(::testing::Message() << "n=" << n << ", mu=" << mu << ", sigma=" << sigma);
                const auto actual = MultiSample::evaluate(n, mu, sigma);
                EXPECT_TRUE(std::isfinite(actual.value));
                EXPECT_TRUE(std::isfinite(actual.predictionGradient));
                EXPECT_TRUE(std::isfinite(actual.uncertaintyGradient));
            }
        }
    }
}

TEST(jointProbability, MultiSampleLimitsAndStability) {
    using MultiSample = JointProbability::MultiSampleLikelihood;
    EXPECT_DOUBLE_EQ(MultiSample::evaluate(0, 0, 0).value, 0);
    EXPECT_TRUE(std::isinf(MultiSample::evaluate(1, 0, 0).value));
    EXPECT_TRUE(std::isinf(MultiSample::evaluate(0, 0, 1).value));
    EXPECT_TRUE(std::isinf(MultiSample::evaluate(-1, 2, 1).value));
    EXPECT_TRUE(std::isinf(MultiSample::evaluate(1, -2, 1).value));
    EXPECT_TRUE(std::isinf(MultiSample::evaluate(1, 2, -1).value));
    // No MC uncertainty: Poisson deviance and its derivative.
    EXPECT_NEAR(MultiSample::evaluate(0, 5, 0).value, 10, 1.e-14);
    EXPECT_NEAR(MultiSample::evaluate(3, 5, 0).predictionGradient, .8, 1.e-14);
    EXPECT_DOUBLE_EQ(MultiSample::evaluate(3, 5, 0).uncertaintyGradient, 0);
    // Large MC statistics: Poisson deviance minus sigma^2 (mu-n)^2/mu^2 at leading order.
    for (double sigma : {1.e-8, 1.e-100, 1.e-300}) {
        SCOPED_TRACE(sigma);
        const double n = 10, mu = 2, residual = mu - n;
        const auto actual = MultiSample::evaluate(n, mu, sigma);
        EXPECT_NEAR(actual.value, 2*(mu-n+n*std::log(n/mu)) - sigma*sigma*residual*residual/(mu*mu), 1.e-12);
        EXPECT_NEAR(actual.predictionGradient, 2*residual/mu, 1.e-7);
        EXPECT_NEAR(actual.uncertaintyGradient, -2*sigma*residual*residual/(mu*mu), 1.e-7*sigma);
    }
    for (const auto& point : std::vector<std::vector<double>>{{10, 1.e-300, 1}, {10, 1.e300, 1.e300},
            {10, 2, 1.e300}, {0, 1.e300, 1.e300}, {1.e6, 1.e-3, 1.e-3}, {1.e-100, 1, 1}, {10, 1.e-150, 1},
            {10, 1.e-158, 1}}) {
        SCOPED_TRACE(::testing::Message() << "n=" << point[0] << ", mu=" << point[1] << ", sigma=" << point[2]);
        const auto actual = MultiSample::evaluate(point[0], point[1], point[2]);
        EXPECT_TRUE(std::isfinite(actual.value));
        EXPECT_TRUE(std::isfinite(actual.predictionGradient));
        EXPECT_TRUE(std::isfinite(actual.uncertaintyGradient));
    }
    // High-precision reference values at extreme inputs. At the last one m = mu^2/sigma^2 is subnormal.
    EXPECT_NEAR(MultiSample::evaluate(10, 1.e300, 1.e300).value, 1374.7771922279034, 1.e-10);
    EXPECT_NEAR(MultiSample::evaluate(10, 1.e-150, 1).value, -0.68481869307721341, 1.e-13);
    EXPECT_NEAR(MultiSample::evaluate(10, 1.e-158, 1).value, -0.68481869307721341, 1.e-13);
    EXPECT_NEAR(MultiSample::evaluate(10, 1.e-150, 1).predictionGradient, 20., 1.e-12);
}
