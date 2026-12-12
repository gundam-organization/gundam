//
// Created by Nadrino on 27/09/2024.
//

#include "RootUtils.h"

#include "GenericToolbox.Fs.h"
#include "GenericToolbox.Root.h"

#include "TCanvas.h"
#include "TDirectory.h"
#include "TFile.h"
#include "TLeaf.h"
#include "TObject.h"
#include "TTree.h"

#include <algorithm>
#include <cmath>

namespace RootUtils{

  BinnedDialsPath parseBinnedDialsPath(const ConfigUtils::ConfigReader& config_){
    auto filePath = config_.fetchValue<std::string>("dialsFilePath", "");
    auto treePath = config_.fetchValue<std::string>("dialsTreePath", "");
    auto branch = config_.fetchValue<std::string>("dialsBranch", "");
    LogThrowIf(config_.hasField("dialsBranch") and branch.empty(), "dialsBranch must not be empty");

    // Merge redundant declarations only when they identify the same source.
    auto mergePath = [](std::string& target_, const std::string& value_, const char* field_){
      LogThrowIf(value_.empty(), "Empty " << field_ << " in binned dial path");
      LogThrowIf(not target_.empty() and target_ != value_, "Conflicting " << field_ << " in binned dial definition");
      target_ = value_;
    };
    const auto branchSeparator = treePath.rfind(':');
    if( branchSeparator != std::string::npos ){
      mergePath(branch, treePath.substr(branchSeparator + 1), "dialsBranch");
      treePath.resize(branchSeparator);
      LogThrowIf(treePath.empty(), "Empty dialsTreePath in binned dial path");
    }
    if( config_.hasField("binnedDialsPath") ){
      const auto path = config_.fetchValue<std::string>("binnedDialsPath");
      const auto source = GenericToolbox::parseRootObjectPath(path);
      const auto sourceSeparator = source.objectPath.rfind(':');
      LogThrowIf(not source.hasObjectPath or sourceSeparator == std::string::npos,
                 "binnedDialsPath must use file.root:tree:branch syntax: " << path);
      mergePath(filePath, source.filePath, "dialsFilePath");
      mergePath(treePath, source.objectPath.substr(0, sourceSeparator), "dialsTreePath");
      mergePath(branch, source.objectPath.substr(sourceSeparator + 1), "dialsBranch");
    }
    return {std::move(filePath), std::move(treePath), std::move(branch)};
  }

  void TreeBinning::configure(TTree& tree_, ConfigUtils::ConfigReader definition_){
    LogThrowIf(not definition_.getConfig().is_array() or definition_.getConfig().empty(),
               "dialsBinningDefinition must be a non-empty list");
    const std::vector<std::string> numericTypes{
        "Bool_t", "Char_t", "UChar_t", "Short_t", "UShort_t", "Int_t", "UInt_t",
        "Long_t", "ULong_t", "Long64_t", "ULong64_t", "Float_t", "Double_t", "Float16_t", "Double32_t"};
    auto getScalarLeaf = [&](const std::string& name_) -> TLeaf* {
      auto* branch = tree_.GetBranch(name_.c_str());
      LogThrowIf(name_.empty() or branch == nullptr,
                 "Could not find binning branch " << name_ << " in " << tree_.GetName());
      LogThrowIf(branch->GetListOfLeaves()->GetEntries() != 1,
                 "Binning branch " << name_ << " must contain one numeric scalar");
      auto* leaf = static_cast<TLeaf*>(branch->GetListOfLeaves()->At(0));
      LogThrowIf(leaf->GetLeafCount() != nullptr or leaf->GetLenStatic() != 1
                 or leaf->InheritsFrom("TLeafC")
                 or std::find(numericTypes.begin(), numericTypes.end(), leaf->GetTypeName()) == numericTypes.end(),
                 "Binning branch " << name_ << " must contain one numeric scalar");
      tree_.SetBranchStatus(name_.c_str(), true);
      return leaf;
    };

    _dimensions_.clear();
    for( auto entry : definition_.loop() ){
      entry.clearFields();
      entry.defineFields({{"name"}, {"valueBranch"}, {"minValueBranch"}, {"maxBranchValue"}});
      entry.checkConfiguration();
      const auto name = entry.fetchValue<std::string>("name");
      LogThrowIf(name.empty(), "dialsBinningDefinition requires a non-empty name");
      LogThrowIf(std::any_of(_dimensions_.begin(), _dimensions_.end(),
                            [&](const Dimension& dim_){ return dim_.name == name; }),
                 "Duplicate binning variable " << name);
      const bool isValue = entry.hasField("valueBranch");
      LogThrowIf(isValue ? (entry.hasField("minValueBranch") or entry.hasField("maxBranchValue"))
                         : (not entry.hasField("minValueBranch") or not entry.hasField("maxBranchValue")),
                 "Binning variable " << name << " requires either valueBranch or both minValueBranch and maxBranchValue");
      auto* minLeaf = getScalarLeaf(entry.fetchValue<std::string>(isValue ? "valueBranch" : "minValueBranch"));
      auto* maxLeaf = isValue ? nullptr : getScalarLeaf(entry.fetchValue<std::string>("maxBranchValue"));
      _dimensions_.push_back({name, minLeaf, maxLeaf});
    }
  }

  void TreeBinning::loadEntry(Long64_t entry_) const{
    for( const auto& dimension : _dimensions_ ){
      LogThrowIf(dimension.minLeaf->GetBranch()->GetEntry(entry_) <= 0
                 or (dimension.maxLeaf != nullptr and dimension.maxLeaf->GetBranch()->GetEntry(entry_) <= 0),
                 "Could not read binning variable " << dimension.name << " at tree entry " << entry_);
    }
  }

  void TreeBinning::readBounds(Long64_t entry_, Bounds& bounds_) const{
    bounds_.clear();
    for( const auto& dimension : _dimensions_ ){
      const auto min = dimension.minLeaf->GetValue();
      const auto max = dimension.maxLeaf == nullptr ? min : dimension.maxLeaf->GetValue();
      LogThrowIf(dimension.maxLeaf == nullptr ? not std::isfinite(min)
                 : (std::isnan(min) or std::isnan(max) or min >= max),
                 "Invalid bin bounds for " << dimension.name << " at tree entry " << entry_
                 << ": [" << min << ", " << max << "]");
      bounds_.emplace_back(min, max);
    }
  }

  Bin TreeBinning::makeBin(int index_, const Bounds& bounds_) const{
    Bin bin(index_);
    bin.setIsZeroWideRangesTolerated(true);
    for( std::size_t i = 0; i < _dimensions_.size(); ++i ){
      bin.addBinEdge(_dimensions_[i].name, bounds_[i].first, bounds_[i].second);
    }
    return bin;
  }

  void writeCanvas(TDirectory* dir_, TCanvas* canvas_, const std::string& saveName_, bool forceWriteFile_){
    if( dir_ == nullptr or canvas_ == nullptr ){ return; }
    if( auto* file = dir_->GetFile() ){
      canvas_->SetTitle(GenericToolbox::getFileName(file->GetName()).c_str());
    }
    GenericToolbox::writeInTFileWithObjTypeExt(dir_, canvas_, saveName_, forceWriteFile_);
  }

  bool ObjectReader::quiet{false};
  bool ObjectReader::throwIfNotFound{false};
  bool ObjectReader::readObject(TDirectory* f_, const std::string& objPath_){
    return readObject<TObject>(f_, objPath_);
  }

}

