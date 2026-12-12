#include "CompositeDial.h"
#include <iostream>
#include <string>
#include <memory>
#include <cmath>

#include <gtest/gtest.h>

#include <TGraph.h>
#include <TSpline.h>
#include <TPad.h>

////////////////////////////////////////////////////////////////////////
// Test the DialDefinitions
#include "DialUtils.h"
#include "DialInputBuffer.h"
#include "CompactSpline.h"
#include "MonotonicSpline.h"
#include "GeneralSpline.h"
#include "UniformSpline.h"
#include "CalculateCompactSpline.h"
#include "DialCollection.h"
#include "ParameterSet.h"
#include "Graph.h"
#include "Norm.h"
#include "RootSpline.h"
#include "RootGraph.h"
#include "RootFormula.h"
#include <future>

TEST(DialDefinitions,CompactSplineTruncated) {
    TGraph graph1;
    graph1.SetPoint(0,-3.0, 1.75);
    graph1.SetPoint(1,-2.0, 1.5);
    graph1.SetPoint(2,-1.0, 1.0);
    graph1.SetPoint(3, 0.0, 0.0);
    graph1.SetPoint(4, 1.0, 1.0);
    graph1.SetPoint(5, 2.0, 1.5);
    graph1.SetPoint(6, 3.0, 1.75);

    using DialPoints = std::vector<DialUtils::DialPoint>;
    DialPoints graph1Points = DialUtils::getPointList(&graph1);

    // Create an input buffer for the parameters
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);

    // Create the dial.
    CompactSpline dial;
    dial.buildDial(graph1Points);
    dial.setAllowExtrapolation(false);

    // Setup for the reference value calculation
    std::vector<double> data{dial.getDialData()};
    auto reference =
        [&](double r) -> double {
            return CalculateCompactSpline(r,0.0, 1000.0, data.data(),
                                          data.size()-2);
        };

    double range = graph1Points.back().x - graph1Points.front().x;
    for (double r = graph1Points.front().x;
         r <= graph1Points.back().x;
         r = r + range/100.0) {
        buffer.getInputBuffer()[0] = r;
        double d = dial.evalResponse(buffer);
        double c = reference(r);
        EXPECT_NEAR(d,c,1e-9) << "Must match CalculateCompactSpline";
    }

    // Check that the extrapolation is truncated at the minimum knot.
    {
        double minKnot = graph1Points.front().x;
        double truncVal = graph1Points.front().y;
        for (double r = minKnot - range; r < minKnot; r = r + range/1000.0) {
            buffer.getInputBuffer()[0] = r;
            double d = dial.evalResponse(buffer);
            EXPECT_NEAR(d,truncVal,1E-9)
                << "Extrapolation must truncate at " << r;
        }
    }

    // Check that extrapolation is truncated at the maximum knot
    {
        double maxKnot = graph1Points.back().x;
        double truncVal = graph1Points.back().y;
        for (double r = maxKnot; r < maxKnot + range; r = r + range/1000.0) {
            buffer.getInputBuffer()[0] = r;
            double d = dial.evalResponse(buffer);
            EXPECT_NEAR(d,truncVal,1E-9)
                << "Extrapolation must truncate at " << r;
        }
    }


}

TEST(DialDefinitions,CompactSplineExtrapolated) {
    TGraph graph1;
    graph1.SetPoint(0,-3.0, 1.75);
    graph1.SetPoint(1,-2.0, 1.5);
    graph1.SetPoint(2,-1.0, 1.0);
    graph1.SetPoint(3, 0.0, 0.0);
    graph1.SetPoint(4, 1.0, 1.0);
    graph1.SetPoint(5, 2.0, 1.5);
    graph1.SetPoint(6, 3.0, 1.75);

    using DialPoints = std::vector<DialUtils::DialPoint>;
    DialPoints graph1Points = DialUtils::getPointList(&graph1);

    // Create an input buffer for the parameters
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);

    // Create the dial.
    CompactSpline dial;
    dial.buildDial(graph1Points);
    dial.setAllowExtrapolation(true);

    // Setup for the reference value calculation
    std::vector<double> data{dial.getDialData()};
    auto reference =
        [&](double r) -> double {
            return CalculateCompactSpline(r,0.0, 1000.0, data.data(),
                                          data.size()-2);
        };

    double range = graph1Points.back().x - graph1Points.front().x;
    for (double r = graph1Points.front().x - range;
         r <= graph1Points.back().x + range;
         r = r + range/100.0) {
        buffer.getInputBuffer()[0] = r;
        double d = dial.evalResponse(buffer);
        double c = reference(r);
        EXPECT_NEAR(d,c,1e-9) << "Must match CalculateCompactSpline";
    }
}

TEST(DialDefinitions,MonotonicSpline) {
    TGraph graph1;
    graph1.SetPoint(0,-3.0, 1.75);
    graph1.SetPoint(1,-2.0, 1.5);
    graph1.SetPoint(2,-1.0, 1.0);
    graph1.SetPoint(3, 0.0, 0.0);
    graph1.SetPoint(4, 1.0, 1.0);
    graph1.SetPoint(5, 2.0, 1.5);
    graph1.SetPoint(6, 3.0, 1.75);

    using DialPoints = std::vector<DialUtils::DialPoint>;
    DialPoints graph1Points = DialUtils::getPointList(&graph1);

    // Create an input buffer for the parameters
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);

    // Create the reference dial.
    CompactSpline reference;
    reference.buildDial(graph1Points);
    reference.setAllowExtrapolation(false);

    // Create the dial to be tested.  The monotonic spline should match
    // Catmull Rom for these points.
    MonotonicSpline dial;
    dial.buildDial(graph1Points);
    dial.setAllowExtrapolation(false);

    double range = graph1Points.back().x - graph1Points.front().x;
    for (double r = graph1Points.front().x - range;
         r <= graph1Points.back().x + range;
         r = r + range/100.0) {
        buffer.getInputBuffer()[0] = r;
        double d = dial.evalResponse(buffer);
        double c = reference.evalResponse(buffer);
        EXPECT_NEAR(d,c,1e-9) << "Must match CompactSpline";
    }
}

TEST(DialDefinitions,CatmullRomGeneral) {
    TGraph graph1;
    graph1.SetPoint(0,-3.0, 1.75);
    graph1.SetPoint(1,-2.0, 1.5);
    graph1.SetPoint(2,-1.0, 1.0);
    graph1.SetPoint(3, 0.0, 0.0);
    graph1.SetPoint(4, 1.0, 1.0);
    graph1.SetPoint(5, 2.0, 1.5);
    graph1.SetPoint(6, 3.0, 1.75);

    using DialPoints = std::vector<DialUtils::DialPoint>;
    DialPoints graph1Points = DialUtils::getPointList(&graph1);

    // Create an input buffer for the parameters
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);

    // Create the dial.
    CompactSpline reference;
    reference.buildDial(graph1Points);
    reference.setAllowExtrapolation(false);

    DialPoints catmullRomPoints{graph1Points};
    DialUtils::fillCatmullRomSlopes(catmullRomPoints);
    GeneralSpline dial;
    dial.buildDial(catmullRomPoints);
    dial.setAllowExtrapolation(false);

    double range = graph1Points.back().x - graph1Points.front().x;
    for (double r = graph1Points.front().x - range;
         r <= graph1Points.back().x + range;
         r = r + range/100.0) {
        buffer.getInputBuffer()[0] = r;
        double d = dial.evalResponse(buffer);
        double c = reference.evalResponse(buffer);
        EXPECT_NEAR(d,c,1e-9) << "Must match CompactSpline";
    }
}

TEST(DialDefinitions,CatmullRomUniform) {
    TGraph graph1;
    graph1.SetPoint(0,-3.0, 1.75);
    graph1.SetPoint(1,-2.0, 1.5);
    graph1.SetPoint(2,-1.0, 1.0);
    graph1.SetPoint(3, 0.0, 0.0);
    graph1.SetPoint(4, 1.0, 1.0);
    graph1.SetPoint(5, 2.0, 1.5);
    graph1.SetPoint(6, 3.0, 1.75);

    using DialPoints = std::vector<DialUtils::DialPoint>;
    DialPoints graph1Points = DialUtils::getPointList(&graph1);

    // Create an input buffer for the parameters
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);

    // Create the dial.
    CompactSpline reference;
    reference.buildDial(graph1Points);
    reference.setAllowExtrapolation(false);

    DialPoints catmullRomPoints{graph1Points};
    DialUtils::fillCatmullRomSlopes(catmullRomPoints);
    UniformSpline dial;
    dial.buildDial(catmullRomPoints);
    dial.setAllowExtrapolation(false);

    double range = graph1Points.back().x - graph1Points.front().x;
    for (double r = graph1Points.front().x - range;
         r <= graph1Points.back().x + range;
         r = r + range/100.0) {
        buffer.getInputBuffer()[0] = r;
        double d = dial.evalResponse(buffer);
        double c = reference.evalResponse(buffer);
        EXPECT_NEAR(d,c,1e-9) << "Must match CalculateCompactSpline";
    }
}

// Local Variables:
// mode:c++
// c-basic-offset:4
// End:

// Loading optimizations must preserve the response and its domain.

namespace {
  class DialLoading : public ::testing::Test {
  protected:
    DialLoading(){
      auto& set = _parameterSets_.front();
      set.configure(ConfigReader(JsonType{
          {"name", "testParameters"}, {"isEnabled", true}, {"numberOfParameters", 1}, {"nominalStepSize", 0.1}}));
    }

    DialCollection makeCollection(JsonType config_){
      config_["dialInputList"] = {{{"parameterSetName", _parameterSets_.front().getName()}, {"parameterIndex", 0}}};
      DialCollection collection(&_parameterSets_);
      collection.configure(ConfigReader(config_));
      return collection;
    }

    DialCollection makeLoadingCollection(bool extrapolate_ = true, const std::string& options_ = ""){
      return makeCollection({{"dialType", "Spline"}, {"dialBranchData", "graph"},
                             {"allowDialExtrapolation", extrapolate_}, {"options", options_}});
    }

    template<typename T> void checkSharedSpline(){
      auto collection = makeLoadingCollection();
      std::vector<DialUtils::DialPoint> points{{-1, 2, -2}, {0, 1, 0}, {1, 2, 2}, {2, 5, 4}};
      auto build = [&](){
        auto dial = std::make_unique<T>();
        dial->buildDial(points);
        return dial;
      };
      const auto first = collection.storeEventDial(build());
      EXPECT_EQ(first, collection.storeEventDial(build()));
      // Equal knots with different Hermite slopes are different curves.
      points[1].slope = 0.125;
      auto changedSlope = build();
      if( changedSlope->getDialData() != collection.getDialInterfaceList()[first].getDialBaseRef()->getDialData() ){
        EXPECT_NE(first, collection.storeEventDial(std::move(changedSlope)));
      }
      points[1].slope = 0;
      auto extrapolated = build();
      extrapolated->setAllowExtrapolation(true);
      EXPECT_NE(first, collection.storeEventDial(std::move(extrapolated)));
      points[1].y += 0.125;
      EXPECT_NE(first, collection.storeEventDial(build()));
      collection.clear();
      EXPECT_EQ(0, collection.storeEventDial(build()));
    }

  private:
    std::vector<ParameterSet> _parameterSets_{1};
  };
}

TEST_F(DialLoading, SharesLightweightSplines){
  checkSharedSpline<UniformSpline>();
  checkSharedSpline<GeneralSpline>();
  checkSharedSpline<CompactSpline>();
  checkSharedSpline<MonotonicSpline>();
}

TEST_F(DialLoading, ConcurrentDuplicates){
  auto collection = makeLoadingCollection();
  std::vector<std::future<size_t>> results;
  for( int i = 0; i < 4; ++i ){
    results.emplace_back(std::async(std::launch::async, [&](){
      size_t index = 0;
      for( int j = 0; j < 100; ++j ){
        auto dial = std::make_unique<Graph>();
        dial->buildDial(std::vector<DialUtils::DialPoint>{{0, 1, 0}, {1, 2, 0}});
        index = collection.storeEventDial(std::move(dial));
      }
      return index;
    }));
  }
  for( auto& result : results ){ EXPECT_EQ(0, result.get()); }
  EXPECT_EQ(1, collection.getDialInterfaceList().size());
}

TEST_F(DialLoading, ConcurrentDistinctSignaturesSurviveIndexGrowth){
  auto collection = makeLoadingCollection();
  const size_t count = 4096;
  auto build = [](size_t value_){
    auto dial = std::make_unique<Graph>();
    // Exactly representable values exercise aligned floating-point hashes.
    dial->buildDial(std::vector<DialUtils::DialPoint>{{0, 1, 0}, {1, 1. + value_ / 4096., 0}});
    return dial;
  };
  std::vector<std::future<std::vector<size_t>>> results;
  for( size_t worker = 0; worker < 4; ++worker ){
    results.emplace_back(std::async(std::launch::async, [&, worker](){
      std::vector<size_t> indices(count);
      for( size_t i = 0; i < count; ++i ){
        const auto value = (i + worker * 997) % count;
        indices[value] = collection.storeEventDial(build(value));
      }
      return indices;
    }));
  }
  const auto reference = results.front().get();
  for( size_t worker = 1; worker < results.size(); ++worker ){
    EXPECT_EQ(reference, results[worker].get());
  }
  EXPECT_EQ(count, collection.getDialInterfaceList().size());
  // Look up every signature again after all table growth and concurrent inserts.
  for( size_t value = 0; value < count; ++value ){
    EXPECT_EQ(reference[value], collection.storeEventDial(build(value)));
    const auto* dial = collection.getDialInterfaceList()[reference[value]].getDialBaseRef();
    EXPECT_EQ(build(value)->getDialData(), dial->getDialData());
  }
}

TEST_F(DialLoading, SignedZeroSignaturesShareAnInterface){
  auto collection = makeLoadingCollection();
  auto build = [](double zero_){
    auto dial = std::make_unique<Graph>();
    dial->buildDial(std::vector<DialUtils::DialPoint>{{zero_, 1, 0}, {1, 2, 0}});
    return dial;
  };
  EXPECT_EQ(collection.storeEventDial(build(-0.)), collection.storeEventDial(build(0.)));
  EXPECT_EQ(1, collection.getDialInterfaceList().size());
}

TEST_F(DialLoading, SimplifiesAffineAndPreservesDomain){
  TGraph graph;
  for( int i = 0; i < 5; ++i ){ graph.SetPoint(i, i, 2 * i + 1); }
  for( bool extrapolate : {false, true} ){
    auto collection = makeLoadingCollection(extrapolate);
    auto dial = collection.makeDial(&graph);
    ASSERT_NE(nullptr, dynamic_cast<Graph*>(dial.get()));
    EXPECT_EQ(4, dial->getDialData().size());
    DialInputBuffer buffer;
    buffer.getInputBuffer().resize(1);
    for( double x : {-1., 0., 0.25, 2.5, 4., 5.} ){
      buffer.getInputBuffer()[0] = x;
      double effectiveX = extrapolate ? x : std::max(0., std::min(4., x));
      EXPECT_NEAR(2 * effectiveX + 1, dial->evalResponse(buffer), 1e-12);
    }
  }
  for( int i = 0; i < 5; ++i ){ graph.SetPoint(i, i, i); }
  auto extrapolated = makeLoadingCollection(true).makeDial(&graph);
  EXPECT_NE(nullptr, dynamic_cast<Norm*>(extrapolated.get()));
  auto bounded = makeLoadingCollection(false).makeDial(&graph);
  EXPECT_NE(nullptr, dynamic_cast<Graph*>(bounded.get()));
}

TEST_F(DialLoading, KeepsCurvedSlopesAndRootSplines){
  double x[]{0, 1, 2, 3};
  double y[]{0, 1, 2, 3};
  TSpline3 curved("curved", x, y, 4, "b1e1", 0., 0.);
  auto dial = makeLoadingCollection().makeDial(&curved);
  EXPECT_EQ(nullptr, dynamic_cast<Norm*>(dial.get()));
  EXPECT_EQ(nullptr, dynamic_cast<Graph*>(dial.get()));
  auto collection = makeLoadingCollection(true, "ROOT");
  auto first = collection.makeDial(&curved);
  ASSERT_NE(nullptr, dynamic_cast<RootSpline*>(first.get()));
  const auto index = collection.storeEventDial(std::move(first));
  EXPECT_NE(index, collection.storeEventDial(collection.makeDial(&curved)));
}

TEST_F(DialLoading, PreservesExactSplineBounds){
  struct BoundedSpline : UniformSpline {
    void setUpperBound(double upper_){ _splineBounds_.max = upper_; }
  };
  auto collection = makeLoadingCollection();
  auto first = std::make_unique<BoundedSpline>();
  first->buildDial(std::vector<DialUtils::DialPoint>{{0, 1, 0}, {1, 2, 2}, {2, 5, 4}});
  auto other = std::make_unique<BoundedSpline>(*first);
  other->setUpperBound(std::nextafter(2., 3.));
  ASSERT_EQ(first->getDialData(), other->getDialData());
  auto index = collection.storeEventDial(std::move(first));
  EXPECT_NE(index, collection.storeEventDial(std::move(other)));
}

TEST_F(DialLoading, SharesBinnedCurvesWithIndependentInputs){
  auto collection = makeCollection({{"dialType", "Norm"}});
  auto& interfaces = collection.getDialInterfaceList();
  interfaces.clear();
  interfaces.resize(3);
  BinSet binSet;
  binSet.getBinList().resize(3);
  collection.setDialBinSet(std::move(binSet));
  const auto& bins = collection.getBinning();
  std::vector<DialInputBuffer> inputs(3);
  std::vector<DialResponseSupervisor> supervisors(3);
  for( size_t i = 0; i < interfaces.size(); ++i ){
    auto dial = std::make_unique<UniformSpline>();
    auto points = std::vector<DialUtils::DialPoint>{{0, 1, 0}, {1, 2, 2}, {2, 5, 4}};
    if( i == 2 ){ points[1].slope = .25; }
    dial->buildDial(points);
    interfaces[i].getDial().dialPtr = std::move(dial);
    inputs[i].getInputBuffer() = {double(i)};
    interfaces[i].setInputBufferRef(&inputs[i]);
    interfaces[i].setResponseSupervisorRef(&supervisors[i]);
    interfaces[i].setDialBinRef(&bins[i]);
  }
  collection.deduplicateBinnedDials();
  ASSERT_EQ(3, interfaces.size());
  EXPECT_EQ(interfaces[0].getDialBaseRef(), interfaces[1].getDialBaseRef());
  EXPECT_NE(interfaces[0].getDialBaseRef(), interfaces[2].getDialBaseRef());
  for( size_t i = 0; i < interfaces.size(); ++i ){
    EXPECT_EQ(&bins[i], interfaces[i].getDialBinRef());
    EXPECT_EQ(&inputs[i], interfaces[i].getInputBufferRef());
    EXPECT_EQ(&supervisors[i], interfaces[i].getResponseSupervisorRef());
    EXPECT_DOUBLE_EQ(1 + i * i, interfaces[i].evalResponse());
  }
  inputs[0].getInputBuffer()[0] = .5;
  EXPECT_DOUBLE_EQ(1.25, interfaces[0].evalResponse());
  EXPECT_DOUBLE_EQ(2., interfaces[1].evalResponse());

  // Copying keeps the historical clone semantics; moving keeps sharing alive.
  auto copy = interfaces[1];
  EXPECT_NE(copy.getDialBaseRef(), interfaces[1].getDialBaseRef());
  auto survivor = std::move(interfaces[1]);
  interfaces.clear();
  EXPECT_DOUBLE_EQ(2., survivor.evalResponse());
  EXPECT_DOUBLE_EQ(2., copy.evalResponse());
}

TEST_F(DialLoading, LeavesBinnedRootSplinesUnique){
  auto collection = makeCollection({{"dialType", "Norm"}});
  BinSet binSet;
  binSet.getBinList().resize(2);
  collection.setDialBinSet(std::move(binSet));
  auto& interfaces = collection.getDialInterfaceList();
  interfaces.resize(2);
  for( auto& interface : interfaces ){
    auto dial = std::make_unique<RootSpline>();
    dial->buildDial(std::vector<DialUtils::DialPoint>{{0, 1, 0}, {1, 2, 2}, {2, 5, 4}});
    interface.getDial().dialPtr = std::move(dial);
  }
  collection.deduplicateBinnedDials();
  EXPECT_NE(interfaces[0].getDialBaseRef(), interfaces[1].getDialBaseRef());
}


TEST(DialDefinitions, RootGraphAnalyticGradient) {
  const double x[]{-1., 0., 2., 3.};
  const double y[]{2., 1., 5., 4.};
  for( bool sorted : {false, true} ){
    TGraph graph(4, x, y);
    if( sorted ){ graph.SetBit(TGraph::kIsSortedX); }
    RootGraph dial;
    dial.setGraph(graph);
    ASSERT_TRUE(dial.hasAnalyticGradient());
    DialInputBuffer input;
    input.getInputBuffer().resize(1);
    for( bool extrapolate : {false, true} ){
      dial.setAllowExtrapolation(extrapolate);
      for( double point : {-2., -.5, .5, 2.5, 4.} ){
        input.getInputBuffer()[0] = point + 1e-5;
        const double up = dial.evalResponse(input);
        input.getInputBuffer()[0] = point - 1e-5;
        const double down = dial.evalResponse(input);
        input.getInputBuffer()[0] = point;
        EXPECT_NEAR((up - down) / 2e-5, dial.evalGradient(input, 0), 1e-9);
        EXPECT_EQ(0., dial.evalGradient(input, 1));
      }
      for( double point : {-1., 0., 2., 3.} ){
        input.getInputBuffer()[0] = point;
        double expected = point == 0. ? 2. : -1.;
        if( not extrapolate and (point == -1. or point == 3.) ){ expected = 0.; }
        EXPECT_DOUBLE_EQ(expected, dial.evalGradient(input, 0));
      }
    }
    // A graph with only one point is constant, including extrapolation.
    graph.Set(1);
    dial.setGraph(graph);
    EXPECT_EQ(0., dial.evalGradient(input, 0));
  }
  // ROOT accepts unsorted graphs; preserve its segment selection off knots.
  const double unsortedX[]{2., -1., 3., 0.};
  const double unsortedY[]{5., 2., 4., 1.};
  RootGraph dial;
  dial.setGraph(TGraph(4, unsortedX, unsortedY));
  dial.setAllowExtrapolation(true);
  DialInputBuffer input;
  input.getInputBuffer() = {0.5};
  EXPECT_DOUBLE_EQ(2., dial.evalGradient(input, 0));
  input.getInputBuffer()[0] = -2.;
  EXPECT_DOUBLE_EQ(-1., dial.evalGradient(input, 0));
  input.getInputBuffer()[0] = 4.;
  EXPECT_DOUBLE_EQ(-1., dial.evalGradient(input, 0));
}

TEST(DialDefinitions, RootSplineAnalyticGradient) {
  double x[]{-1., 0., 2., 3.};
  double y[]{2., 1., 5., 4.};
  TSpline3 spline("gradient", x, y, 4);
  RootSpline dial;
  dial.setSpline(spline);
  ASSERT_TRUE(dial.hasAnalyticGradient());
  DialInputBuffer input;
  input.getInputBuffer().resize(1);
  for( bool extrapolate : {false, true} ){
    dial.setAllowExtrapolation(extrapolate);
    for( double point : {-2., -.5, 0., .5, 2., 2.5, 4.} ){
      input.getInputBuffer()[0] = point + 1e-5;
      const double up = dial.evalResponse(input);
      input.getInputBuffer()[0] = point - 1e-5;
      const double down = dial.evalResponse(input);
      input.getInputBuffer()[0] = point;
      EXPECT_NEAR((up - down) / 2e-5, dial.evalGradient(input, 0), 1e-8);
      EXPECT_EQ(0., dial.evalGradient(input, 1));
    }
    for( double point : {-1., 3.} ){
      input.getInputBuffer()[0] = point;
      EXPECT_DOUBLE_EQ(extrapolate ? spline.Derivative(point) : 0., dial.evalGradient(input, 0));
    }
  }
}


TEST(DialDefinitions, RootFormulaAnalyticGradient){
#ifndef GUNDAM_TEST_HAS_CLAD
  GTEST_SKIP() << "ROOT was built without Clad";
#endif
  RootFormula dial;
  dial.setFormulaStr("[a]*exp([b])+[a]*[a]");
  dial.setInputNames({"b", "a", "unused"});
  ASSERT_TRUE(dial.hasAnalyticGradient());
  auto clone = dial.clone();
  DialInputBuffer input;
  input.getInputBuffer() = {.3, 1.2, 0.};
  EXPECT_NEAR(1.2 * std::exp(.3), dial.evalGradient(input, 0), 1e-12);
  EXPECT_NEAR(std::exp(.3) + 2.4, clone->evalGradient(input, 1), 1e-12);
  EXPECT_EQ(0., dial.evalGradient(input, 2));
  EXPECT_NEAR(1.2 * std::exp(.3) + 1.44, dial.evalResponse(input), 1e-12);
}

TEST(DialDefinitions, SourceKnotPositions) {
    const std::vector<double> uniformPositions{-2.0, -0.5, 1.0, 2.5};
    const std::vector<double> irregularPositions{-2.0, -0.25, 0.5, 2.5};
    for( const auto& positions : {uniformPositions, irregularPositions} ){
        TGraph graph;
        for( size_t i = 0; i < positions.size(); ++i ){
            graph.SetPoint(int(i), positions[i], 1.0 + i*i);
        }
        const auto points = DialUtils::getPointList(&graph);
        auto check = [&](const DialBase& dial_){
            EXPECT_EQ(dial_.getSourceKnotPositions(), positions);
            EXPECT_EQ(dial_.clone()->getSourceKnotPositions(), positions);
            DialInterface interface;
            EXPECT_TRUE(interface.getSourceKnotPositions().empty());
            interface.setDial(DialBaseObject(dial_));
            EXPECT_EQ(interface.getSourceKnotPositions(), positions);
        };
        Graph graphDial;
        EXPECT_TRUE(graphDial.getSourceKnotPositions().empty());
        graphDial.buildDial(points);
        check(graphDial);
        GeneralSpline generalSpline;
        EXPECT_TRUE(generalSpline.getSourceKnotPositions().empty());
        generalSpline.buildDial(points);
        check(generalSpline);
        RootGraph rootGraph;
        rootGraph.setGraph(graph);
        check(rootGraph);
        RootSpline rootSpline;
        rootSpline.buildDial(points);
        check(rootSpline);
        if( positions == uniformPositions ){
            UniformSpline uniformSpline;
            CompactSpline compactSpline;
            MonotonicSpline monotonicSpline;
            EXPECT_TRUE(uniformSpline.getSourceKnotPositions().empty());
            EXPECT_TRUE(compactSpline.getSourceKnotPositions().empty());
            EXPECT_TRUE(monotonicSpline.getSourceKnotPositions().empty());
            uniformSpline.buildDial(points);
            compactSpline.buildDial(points);
            monotonicSpline.buildDial(points);
            check(uniformSpline);
            check(compactSpline);
            check(monotonicSpline);
        }
    }
    EXPECT_TRUE(Norm().getSourceKnotPositions().empty());
}

// Copies share graph metadata, but binding one event must not replace another
// event's curves. Editing a collection copy must also preserve its source.
TEST(CompositeDial, CopiesShareDefinitionAndKeepEventBindingsIndependent) {
  CompositeDial source(ConfigReader(JsonType{{"nodes", {
      {{"name", "leaf"}, {"dialType", "Graph"},
       {"dialInputList", {{{"parameterName", "p"}}}}}}}, {"output", "leaf"}}), {"p"});
  source.getNodes()[0].collectionIndex = 0;
  CompositeDial first(source), second(source);
  const auto& sourceNodes = static_cast<const CompositeDial&>(source).getNodes();
  EXPECT_EQ(&sourceNodes, &static_cast<const CompositeDial&>(first).getNodes());
  EXPECT_EQ(&sourceNodes, &static_cast<const CompositeDial&>(second).getNodes());

  std::vector<ParameterSet> parameters(1);
  parameters[0].getParameterList().emplace_back(&parameters[0]);
  DialInputBuffer buffer;
  buffer.setParSetRef(&parameters);
  DialInputBuffer::ParameterReference reference;
  reference.parSetIndex = 0;
  reference.parIndex = 0;
  buffer.addParameterReference(reference);
  buffer.initialise();
  DialResponseSupervisor supervisor;
  DialInterface interface;
  interface.setInputBufferRef(&buffer);
  interface.setResponseSupervisorRef(&supervisor);
  Graph twice, threeTimes;
  twice.buildDial(std::vector<DialUtils::DialPoint>{{0., 0., 0.}, {2., 4., 0.}});
  threeTimes.buildDial(std::vector<DialUtils::DialPoint>{{0., 0., 0.}, {2., 6., 0.}});
  interface.setDial(DialBaseObject(twice));
  first.bind([&](int){ return &interface; });
  interface.setDial(DialBaseObject(threeTimes));
  second.bind([&](int){ return &interface; });
  DialInputBuffer input;
  input.setInputValues({1.});
  EXPECT_DOUBLE_EQ(first.evalResponse(input), 2.);
  EXPECT_DOUBLE_EQ(second.evalResponse(input), 3.);
  auto cloned = first.clone();
  EXPECT_DOUBLE_EQ(cloned->evalResponse(input), 2.);
  EXPECT_EQ(&sourceNodes, &static_cast<const CompositeDial&>(first).getNodes());
  EXPECT_EQ(&sourceNodes, &static_cast<const CompositeDial&>(second).getNodes());
  EXPECT_FALSE(source.isBound());
  // Equal configurations share immutable snapshots, even with unset limits.
  ASSERT_EQ(first.getNodeBindings()[0].settings, second.getNodeBindings()[0].settings);
  supervisor.setMaxResponse(1.);
  second.bind([&](int){ return &interface; });
  EXPECT_NE(first.getNodeBindings()[0].settings, second.getNodeBindings()[0].settings);
  EXPECT_DOUBLE_EQ(first.evalResponse(input), 2.);
  EXPECT_DOUBLE_EQ(second.evalResponse(input), 1.);
  EXPECT_DOUBLE_EQ(cloned->evalResponse(input), 2.);
  supervisor.setMaxResponse(std::nan("unset"));
  second.bind([&](int){ return &interface; });
  EXPECT_EQ(first.getNodeBindings()[0].settings, second.getNodeBindings()[0].settings);
  buffer.getInputParameterIndicesList()[0].mirrorEdges = {0., .5};
  second.bind([&](int){ return &interface; });
  EXPECT_NE(first.getNodeBindings()[0].settings, second.getNodeBindings()[0].settings);
  EXPECT_DOUBLE_EQ(first.evalResponse(input), 2.);
  EXPECT_DOUBLE_EQ(second.evalResponse(input), 0.);
  second.getNodes()[0].collectionIndex = 7;
  EXPECT_EQ(sourceNodes[0].collectionIndex, 0);
  EXPECT_EQ(static_cast<const CompositeDial&>(first).getNodes()[0].collectionIndex, 0);
  EXPECT_EQ(static_cast<const CompositeDial&>(second).getNodes()[0].collectionIndex, 7);
}
