//
// Created by Nadrino on 19/05/2021.
//

#include "BinSet.h"
#include "GundamUtils.h"
#include "ConfigUtils.h"

#include "Logger.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <map>
#include <numeric>
#include <string>
#include <sstream>
#include <stdexcept>


void BinSet::setVerbosity( int maxLogLevel_){ Logger::setMaxLogLevel(maxLogLevel_); }

void BinSet::configureImpl() {
  _binList_.clear();

  if( _config_.getConfig().is_structured() ){
    // config like -> should already be unfolded
    this->readBinningConfig( _config_ );
  }
  else if( _config_.getConfig().is_string() ){
    _filePath_ = GenericToolbox::expandEnvironmentVariables( _config_.getConfig().get<std::string>() );
    if( not GenericToolbox::isFile(_filePath_) ){
      LogError << GET_VAR_NAME_VALUE(_filePath_) << ": file not found." << std::endl;
      throw std::runtime_error(GET_VAR_NAME_VALUE(_filePath_) + ": file not found.");
    }

    if( GenericToolbox::hasExtension(_filePath_, "txt") ){ this->readTxtBinningDefinition(); }
  }
  else{
    LogThrow("Unknown binning config entry: " << _config_);
  }

  this->sortBinEdges();
  if( _sortBins_ ){ this->sortBins(); }
  this->checkBinning();
}
void BinSet::initializeImpl(){
  _config_.printUnusedKeys();
}
void BinSet::checkBinning() const{

  auto getVariableNames = [](const Bin& bin_){
    std::vector<std::string> names;
    names.reserve(bin_.getEdgesList().size());
    for( const auto& edge : bin_.getEdgesList() ){ names.emplace_back(edge.varName); }
    std::sort(names.begin(), names.end());
    return names;
  };
  if( _binList_.empty() ){ return; }
  const auto expectedVariables = getVariableNames(_binList_.front());
  for( const auto& bin : _binList_ ){
    const auto variableNames = getVariableNames(bin);
    auto duplicate = std::adjacent_find(variableNames.begin(), variableNames.end());
    LogThrowIf(duplicate != variableNames.end(),
               "Duplicate variable in bin #" << bin.getIndex() << ": " << *duplicate);
    LogThrowIf(variableNames != expectedVariables,
               "All bins must define the same variables. Bin #" << bin.getIndex()
               << " defines " << GenericToolbox::toString(variableNames)
               << "; expected " << GenericToolbox::toString(expectedVariables)
               << " as in bin #" << _binList_.front().getIndex() << ".");
  }
  if( _binList_.size() < 2 ){ return; }

  // Bins in distinct intervals on any disjoint axis cannot overlap.
  // Group by those intervals before checking pairs on the remaining axes.
  std::vector<std::vector<size_t>> groupKeys(_binList_.size());
  for( const auto& name : expectedVariables ){
    const auto& first = _binList_.front().getVarEdges(name);
    std::map<std::pair<double, double>, std::vector<size_t>> intervals;
    for( size_t i = 0; i < _binList_.size(); ++i ){
      const auto& edge = _binList_[i].getVarEdges(name);
      // Keep the original overlap check for mixed points and ranges.
      if( edge.isConditionVar != first.isConditionVar or std::isnan(edge.min)
          or std::isnan(edge.max) or edge.min > edge.max
          or ((edge.min == edge.max) != edge.isConditionVar) ){
        intervals.clear();
        break;
      }
      intervals[{edge.min, edge.max}].emplace_back(i);
    }
    if( intervals.size() < 2 ){ continue; }

    const auto overlaps = std::adjacent_find(intervals.begin(), intervals.end(), [](const auto& left_, const auto& right_){
      return left_.first.second > right_.first.first or left_.first.first == right_.first.first;
    });
    if( overlaps != intervals.end() ){ continue; }

    size_t intervalIndex{0};
    for( const auto& [bounds, positions] : intervals ){
      for( const auto position : positions ){ groupKeys[position].emplace_back(intervalIndex); }
      ++intervalIndex;
    }
  }

  std::vector<size_t> positions(_binList_.size());
  std::iota(positions.begin(), positions.end(), 0);
  if( not groupKeys.front().empty() ){
    std::stable_sort(positions.begin(), positions.end(),
                     [&](size_t left_, size_t right_){ return groupKeys[left_] < groupKeys[right_]; });
  }

  bool hasErrors{false};
  for( auto left = positions.begin(); left != positions.end(); ++left ){
    for( auto right = std::next(left);
         right != positions.end() and groupKeys[*left] == groupKeys[*right]; ++right ){
      if( _binList_[*left].isOverlapping(_binList_[*right]) ){
        LogError << "BIN OVERLAP DETECTED" << std::endl;
        LogError << _binList_[*left].getSummary() << std::endl;
        LogError << _binList_[*right].getSummary() << std::endl;
        hasErrors = true;
      }
    }
  }

  LogThrowIf(hasErrors);

}
std::string BinSet::getSummary() const{
  std::stringstream ss;
  ss << "DataBinSet";
  if( not _name_.empty() ) ss << "(" << _name_ << ")";
  ss << ": holding " << _binList_.size() << " bins.";


  for( auto& bin : _binList_ ){
    ss << std::endl << GenericToolbox::indentString("#" + std::to_string(bin.getIndex()) + ": " + bin.getSummary(), 2);
  }

  return ss.str();
}

// deprecated
void BinSet::sortBins(){

  /// DON'T SORT THE BINS FOR DIALS!!! THE ORDER MIGHT REFER TO THE COV MATRIX DEFINITION

  auto varNameList{this->buildVariableNameList()};
  std::function<bool(const Bin&, const Bin&)> sortFct = [&](const Bin& bin1_, const Bin& bin2_){

    // returns: does bin1 goes first?
    for( auto& varName : varNameList ){
      auto* edges1 = bin1_.getVarEdgesPtr(varName);
      auto* edges2 = bin2_.getVarEdgesPtr(varName);

      // Ensure a consistent order when one bin is missing a variable
      if( edges1 == nullptr and edges2 == nullptr ){ continue; }

      // Only one is missing?
      if( edges1 == nullptr ){ return true; } // missing variable bins goes first
      if( edges2 == nullptr ){ return false; } // missing variable bins goes first

      if( edges1->min < edges2->min ){ return true; } // edges1 goes first
      if( edges1->min > edges2->min ){ return false; } // edges2 goes first

      // otherwise, they are equal, get to another var
    }

    return false; // default (edges2 goes first)
  };

  std::sort(_binList_.begin(), _binList_.end(), sortFct);

  // update indices
  for( int iBin = 0 ; iBin < int(_binList_.size()) ; iBin++ ){
    _binList_[iBin].setIndex( iBin );
  }
}


void BinSet::sortBinEdges(){
  for( auto& bin : _binList_ ){
    std::sort(
        bin.getEdgesList().begin(), bin.getEdgesList().end(),
        []( const Bin::Edges& edges1_, const Bin::Edges& edges2_){
          // returns true if edges1_ goes first.

          // the conditional vars go first
          if( edges1_.isConditionVar and not edges2_.isConditionVar ){ return true; }
          if( not edges1_.isConditionVar and edges2_.isConditionVar ){ return false; }

          // otherwise classify by var name
          return GenericToolbox::toLowerCase(edges1_.varName) < GenericToolbox::toLowerCase(edges2_.varName);
        }
    );
    // update the indices
    for( int iEdges = 0 ; iEdges < int(bin.getEdgesList().size()) ; iEdges++ ){ bin.getEdgesList()[iEdges].index = iEdges; }
  }
}
std::vector<std::string> BinSet::buildVariableNameList() const{
  std::vector<std::string> out;
  for( auto& bin : _binList_ ){
    GenericToolbox::mergeInVector(out, bin.buildVariableNameList(), false);
  }
  return out;
}


void BinSet::readTxtBinningDefinition(){

  auto lines = GenericToolbox::dumpFileAsVectorString(_filePath_);

  std::vector<std::string> expectedVariableList;
  std::vector<std::string> expectedVariableTitleList;
  std::vector<bool> expectedVariableIsRangeList;
  int nbExpectedValues{0};

  for( auto& line : lines ){

    if( line.empty() ){ continue; }

    int offSet = 0;
    char firstChar = line[offSet];
    while( firstChar == ' ' ){
      offSet++;
      if( offSet >= line.size() ){
        firstChar = '#'; // consider it as a comment
        break;
      }
      firstChar = line[offSet];
    }
    if( firstChar == '#' ) continue;

    // stripping comments
    line = GenericToolbox::splitString(line, "#")[0];
    GenericToolbox::trimInputString(line, " "); // removing trailing spaces
    GenericToolbox::removeEscapeCodes(line);

    std::vector<std::string> lineElements = GenericToolbox::splitString(line, " ", true);
    if( lineElements.empty() ){ continue; }

    if( lineElements.at(0) == "variables:" ){

      nbExpectedValues = 0;
      expectedVariableIsRangeList.clear();
      expectedVariableTitleList.clear();
      expectedVariableList.clear();

      for( size_t iElement = 1 ; iElement < lineElements.size() ; iElement++ ){

        if( not expectedVariableList.empty() and lineElements.at(iElement) == expectedVariableList.back() ){
          LogThrowIf(
              expectedVariableIsRangeList.back(),
              "Same variable appear more than 2 times: " << GenericToolbox::toString(lineElements)
          );
          expectedVariableIsRangeList.back() = true;
          nbExpectedValues += 1;
        }
        else{

          if( GenericToolbox::doesElementIsInVector(lineElements.at(iElement), expectedVariableList) ){
            LogError << lineElements.at(iElement) << " is already set: " << GenericToolbox::toString(lineElements) << std::endl;
            throw std::runtime_error("Invalid bin definition line.");
          }

          expectedVariableList.emplace_back( lineElements.at(iElement) );
          expectedVariableIsRangeList.push_back(false);
          nbExpectedValues += 1;
        }

      }

      for( size_t iVar = 0 ; iVar < expectedVariableList.size() ; iVar++ ){
        expectedVariableTitleList.emplace_back(expectedVariableList.at(iVar));
        if( expectedVariableIsRangeList.at(iVar) ){
          expectedVariableTitleList.back() += " (range)";
        }
        else{
          expectedVariableTitleList.back() += " (point)";
        }
      }
    }
    else if( expectedVariableList.empty() ){
      LogError << "Can't fill bin info while variables have not been set" << std::endl;
      throw std::runtime_error("Can't fill bin info while variables have not been set");
    }
    else{

      if( int(lineElements.size()) != nbExpectedValues ){
        LogError << "(" << GET_VAR_NAME_VALUE(lineElements.size()) << ") != (" << GET_VAR_NAME_VALUE(nbExpectedValues) << ")" << std::endl;
        LogError << "Expected: " << GenericToolbox::toString(expectedVariableTitleList) << std::endl;
        LogError << "Got: " << GenericToolbox::toString(lineElements) << std::endl;
        throw std::runtime_error("lineElements.size() != nbExpectedValues");
      }

      size_t iElement = 0;
      _binList_.emplace_back(_binList_.size());
      for( size_t iVar = 0; iVar < expectedVariableList.size() ; iVar++ ){

        if( expectedVariableIsRangeList.at(iVar) ){
          _binList_.back().addBinEdge(
              expectedVariableList[iVar],
              std::stod(lineElements.at(iElement)),
              std::stod(lineElements.at(iElement+1))
          );
          iElement += 2;
        }
        else{
          _binList_.back().setIsZeroWideRangesTolerated(true);
          _binList_.back().addBinEdge(
              expectedVariableList[iVar],
              std::stod(lineElements.at(iElement)),
              std::stod(lineElements.at(iElement))
          );
          iElement += 1;
        }

      }

    }
  }

}

void BinSet::readBinningConfig( const ConfigReader& binning_){

  auto binning = binning_;
  binning.clearFields();
  binning.defineFields({
    {"binList"},
    {"binningDefinition" },
    {"sortBins"},
  });

  binning.fillValue(_sortBins_, "sortBins");

  if( binning.hasField("binningDefinition") ){

    auto binningDefinition = binning.fetchValue<ConfigReader>("binningDefinition");
    struct Dimension{
      int nBins{0};
      int nModulo{1};
      std::string var{};
      bool isEdgesDiscreteValues{false};
      std::vector<double> edgesList{};
    };
    std::vector<Dimension> dimensionList{};
    dimensionList.reserve( binningDefinition.getConfig().size() );

    for( auto& binDefEntry : binningDefinition.loop() ){
      dimensionList.emplace_back();
      auto& dim = dimensionList.back();

      binDefEntry.defineFields({
        {FieldFlag::MANDATORY, {"name"}},
        {{"edges"}},
        {{"values"}},
        {{"nBins"}},
        {{"min"}},
        {{"max"}},
      });
      binDefEntry.checkConfiguration();

      binDefEntry.fillValue(dim.var, "name");

      if( binDefEntry.hasField("edges") ){
        binDefEntry.fillValue(dim.edgesList, "edges");
      }
      else if( binDefEntry.hasField("values") ){
        binDefEntry.fillValue(dim.edgesList, "values");
        dim.isEdgesDiscreteValues = true;
      }
      else if( binDefEntry.hasField("nBins") ){
        // TH1D-like definition
        // those config options are mandatory in that context
        auto nBins( binDefEntry.fetchValue<int>("nBins") );
        auto minVal( binDefEntry.fetchValue<double>("min") );
        auto maxVal( binDefEntry.fetchValue<double>("max") );

        double step{(maxVal - minVal)/nBins};
        LogThrowIf( step <= 0, "Invalid binning: " << binDefEntry.toString() );

        dim.edgesList.reserve( nBins + 1 );
        double edgeValue{minVal};
        for( int iBin = 0 ; iBin < nBins ; iBin++ ){
          dim.edgesList.emplace_back( edgeValue );
          edgeValue += step;
        }
        dim.edgesList.emplace_back( edgeValue );
      }
      else{
        LogThrow("Unrecognised binning definition: " << binningDefinition);
      }

      dim.nBins = int( dim.edgesList.size() );
      if( not dim.isEdgesDiscreteValues ){ dim.nBins--; }

      LogThrowIf(dim.nBins == 0, "Invalid edgesList for binEdgeEntry: " << binDefEntry);
    }

    int nBinsTotal{1};
    for( int iDim = int( dimensionList.size() )-1 ; iDim >= 0 ; iDim-- ){
      dimensionList[iDim].nModulo = nBinsTotal;
      nBinsTotal *= dimensionList[iDim].nBins;
    }

    _binList_.reserve( nBinsTotal );
    for( int iBin = 0 ; iBin < nBinsTotal ; iBin++ ){
      JsonType binDefConfig{};
      auto& edgesListConfig = binDefConfig["edgesList"];

      for( auto& dim : dimensionList ){
        edgesListConfig.emplace_back(); auto& edge = edgesListConfig.back();
        edge["name"] = dim.var;

        int edgeIndex = ( iBin/dim.nModulo ) % dim.nBins;

        if( dim.isEdgesDiscreteValues ){
          edge["value"] = dim.edgesList[edgeIndex];
        }
        else{
          edge["bounds"].emplace_back( dim.edgesList[edgeIndex] );
          edge["bounds"].emplace_back( dim.edgesList[edgeIndex+1] );
        }
      }

      _binList_.emplace_back( _binList_.size() );
      _binList_.back().configure( ConfigUtils::ConfigReader(binDefConfig) );
    }

  }

  for( auto& binDef : binning.loop("binList") ){
    _binList_.emplace_back( _binList_.size() );
    _binList_.back().configure( binDef );
  }

}
