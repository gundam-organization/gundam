//
// Created by Nadrino on 22/02/2024.
//

#include "JointProbability.h"
#include "JointProbabilitySnapshot.h"
#include "PoissonLogLikelihood.h"
#include "PluginJointProbability.h"
#include "LeastSquares.h"
#include "ChiSquared.h"
#include "BarlowBeeston.h"
#include "BarlowBeestonLiteGaussian.h"
#include "BarlowBeestonLitePoisson.h"
#include "BarlowBeestonBanff2020.h"
#include "BarlowBeestonBanff2022.h"
#include "BarlowBeestonBanff2022Sfgd.h"

#include "Logger.h"

#include <mutex>
#include <typeinfo>


namespace JointProbability{

  void JointProbabilityBase::updateZeroPredictionBinsAtPriorFlag(const std::vector<SamplePair>& samplePairList_){
    _binFlagsListPerSample_.clear();
    _binFlagsListPerSample_.resize(samplePairList_.size());

    for( auto& samplePair : samplePairList_ ){
      auto& modelHist = samplePair.model->getHistogram();
      auto& binFlagsList = _binFlagsListPerSample_[samplePair.model->getIndex()];
      binFlagsList.clear();
      binFlagsList.resize(modelHist.getNbBins());

      for( int iBin = 0 ; iBin < modelHist.getNbBins() ; iBin++ ){
        auto& binFlags = binFlagsList[iBin];
        binFlags.isZeroPredictionAtPrior = false;

        if( not _ignoreBinsWithZeroPredictionAtPrior_ ){ continue; }

        const auto& binContent = modelHist.getBinContentList()[iBin];
        if( binContent.sumWeights != 0. ){ continue; }

        binFlags.isZeroPredictionAtPrior = true;
        LogNotice << "Ignoring bin with zero prediction at prior: "
                   << samplePair.model->getName()
                   << "/" << modelHist.getBinContextList()[iBin].getBin().getSummary()
                   << std::endl;
      }
    }
  }

  JointProbabilityBase* makeJointProbability(const std::string& type_){

    std::string enumTypeStr{type_};

    auto jType{JointProbabilityType::toEnum( type_, true )};

    if( jType == JointProbabilityType::EnumOverflow  ){
      LogError << "Unknown JointProbabilityType: " << type_ << std::endl << "Available: " << JointProbabilityType::generateEnumStrList() << std::endl;
      std::exit(EXIT_FAILURE);
    }

    return makeJointProbability( jType );
  }
  JointProbabilityBase* makeJointProbability(JointProbabilityType type_){
    std::unique_ptr<JointProbabilityBase> out{nullptr};

    switch( type_.value ){
      case JointProbabilityType::Plugin:
        out = std::make_unique<PluginJointProbability>();
        break;
      case JointProbabilityType::Chi2:
        out = std::make_unique<ChiSquared>();
        break;
      case JointProbabilityType::PoissonLLH:
        out = std::make_unique<PoissonLogLikelihood>();
        break;
      case JointProbabilityType::LeastSquares:
        out = std::make_unique<LeastSquares>();
        break;
      case JointProbabilityType::BarlowBeestonLitePoisson:
        out = std::make_unique<BarlowBeestonLitePoisson>();
        break;
      case JointProbabilityType::BarlowBeestonLiteGaussian:
        out = std::make_unique<BarlowBeestonLiteGaussian>();
        break;
      case JointProbabilityType::BarlowBeeston:
        out = std::make_unique<BarlowBeeston>();
        break;
      case JointProbabilityType::BarlowLLH_BANFF_OA2020:
        out = std::make_unique<BarlowBeestonBanff2020>();
        break;
      case JointProbabilityType::BarlowLLH_BANFF_OA2021:
        out = std::make_unique<BarlowBeestonBanff2022>();
        break;
      case JointProbabilityType::BarlowLLH_BANFF_OA2021_SFGD:
        out = std::make_unique<BarlowBeestonBanff2022Sfgd>();
        break;
      default:
        LogThrow( "Unknown JointProbabilityType: " << type_.toString() );
    }

    return out.release();
  }

  JointProbabilitySnapshot snapshotJointProbability(const JointProbabilityBase& probability_, const SamplePair& sample_) {
    JointProbabilitySnapshot out;
    if( typeid(probability_) == typeid(PoissonLogLikelihood) ){
      out.kind = JointProbabilitySnapshot::Kind::Poisson;
      const auto& poisson = static_cast<const PoissonLogLikelihood&>(probability_);
      out.zeroDataTolerance = poisson.getZeroDataTolerance();
      out.ignoreZeroPrediction = poisson.isIgnoringZeroPrediction();
    }
    else if( typeid(probability_) == typeid(LeastSquares) ){
      out.kind = JointProbabilitySnapshot::Kind::LeastSquares;
      out.lsqPoissonianApproximation = static_cast<const LeastSquares&>(probability_).lsqPoissonianApproximation;
    }
    else if( typeid(probability_) == typeid(BarlowBeestonLiteGaussian) ){
      out.kind = JointProbabilitySnapshot::Kind::BarlowBeestonLiteGaussian;
      out.throwIfInfLlh = false;
    }
    else if( typeid(probability_) == typeid(BarlowBeestonLitePoisson) ){
      out.kind = JointProbabilitySnapshot::Kind::BarlowBeestonLitePoisson;
      out.throwIfInfLlh = false;
    }
    else if( typeid(probability_) == typeid(BarlowBeestonBanff2022) ){
      const auto& barlow = static_cast<const BarlowBeestonBanff2022&>(probability_);
      out.kind = JointProbabilitySnapshot::Kind::BarlowBeeston2022;
      out.usePoissonLikelihood = barlow.usePoissonLikelihood;
      out.useNominalVariance = barlow.BBNoUpdateWeights;
      out.throwIfInfLlh = barlow.throwIfInfLlh;
      out.fractionalErrorLimit = barlow.fractionalErrorLimit;
      out.expectedValueMinimum = barlow.expectedValueMinimum;
      if( out.useNominalVariance ){
        std::lock_guard<std::mutex> guard(barlow._mutex_);
        const auto nominal = barlow.nomMcUncertList.find(sample_.model);
        const auto& bins = sample_.model->getHistogram().getBinContentList();
        for( std::size_t i = 0; i < bins.size(); ++i ){
          const double error = nominal == barlow.nomMcUncertList.end()
              ? bins[i].sqrtSumSqWeights : nominal->second.at(i);
          out.nominalVariances.push_back(error * error);
        }
      }
    }
    return out;
  }

}
