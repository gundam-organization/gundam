//
// Created by Adrien BLANCHET on 14/05/2022.
//

#include "DataDispenser.h"
#include "DatasetDefinition.h"
#include "DatasetTreeChain.h"
#include "LoaderUtils.h"

#include "Propagator.h"
#include "GundamGlobals.h"

#include "ConfigUtils.h"
#include "FormulaUtils.h"

#include "DialCollection.h"
#include "TabulatedDialFactory.h"
#include "KrigedDialFactory.h"

#include "GundamUtils.h"

#include "GenericToolbox.Utils.h"
#include "GenericToolbox.Root.h"
#include "GenericToolbox.Map.h"
#include "Logger.h"

#include "TTreeFormulaManager.h"
#include "TClonesArray.h"
#include "TChain.h"
#include "THn.h"
#include <TArray.h>
#include <TBranchElement.h>
#include <TLeafObject.h>
#include <TClass.h>
#include <TDirectory.h>
#include <TGraph.h>

#ifdef GUNDAM_HAS_RNTUPLE
#include <ROOT/RNTuple.hxx>
#include <ROOT/RNTupleReader.hxx>
#include <TUUID.h>
#include <filesystem>
#endif

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <future>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <sys/stat.h>

#if defined(__unix__) || defined(__APPLE__)
#include <dirent.h>
#include <fcntl.h>
#include <sys/resource.h>
#endif

namespace {

  struct RootFileAndTreePath{
    std::string filePath{};
    std::string treePath{};
  };

  RootFileAndTreePath resolveRootFileAndTreePath(
      const std::string& configuredPath_,
      const std::string& defaultTreePath_
  ){
    RootFileAndTreePath out;
    out.filePath = GenericToolbox::expandEnvironmentVariables(configuredPath_);

    out.treePath = defaultTreePath_;
    const auto path = GenericToolbox::parseRootObjectPath(out.filePath);
    out.filePath = path.filePath;
    if( path.hasObjectPath ){ out.treePath = path.objectPath; }

    LogExitIf(out.treePath.empty(), "TTree path not set for ROOT file: " << configuredPath_);
    return out;
  }

#ifdef GUNDAM_HAS_RNTUPLE
  // Materialize once for all selection and fill threads. Keep the configured
  // paths intact so a subsequent load can reopen the original inputs.
  struct TemporaryTrees{
    std::vector<std::filesystem::path> paths;

    ~TemporaryTrees(){
      for( const auto& path : paths ){
        std::error_code error;
        std::filesystem::remove(path, error);
        if( error ){ LogWarning << "Could not remove " << path << ": " << error.message() << std::endl; }
      }
    }

    void convert(const ROOT::RNTuple& ntuple_, std::string& inputPath_){
      LogInfo << "Preparing temporary tree for RNTuple " << inputPath_ << std::endl;
      auto reader = ROOT::RNTupleReader::Open(ntuple_);
      const auto& entry = reader->GetModel().GetDefaultEntry();
      const auto path = std::filesystem::temp_directory_path() / (std::string("gundam-") + TUUID().AsString() + ".root");
      TFile output(path.c_str(), "CREATE");
      LogThrowIf(output.IsZombie(), "Cannot create temporary file " << path);
      paths.push_back(path);
      TTree tree("events", "GUNDAM RNTuple input");
      static const std::map<std::string, char> leafTypes{
          {"bool", 'O'}, {"char", 'B'}, {"std::int8_t", 'B'}, {"std::uint8_t", 'b'},
          {"std::int16_t", 'S'}, {"std::uint16_t", 's'}, {"std::int32_t", 'I'}, {"std::uint32_t", 'i'},
          {"std::int64_t", 'L'}, {"std::uint64_t", 'l'}, {"float", 'F'}, {"double", 'D'}
      };
      const auto& descriptor = reader->GetDescriptor();
      for( const auto& field : descriptor.GetFieldIterable(descriptor.GetFieldZero()) ){
        const auto& name = field.GetFieldName();
        const auto& type = field.GetTypeName();
        const auto leaf = leafTypes.find(type);
        if( leaf == leafTypes.end() ){
          LogWarning << "Skipping unsupported RNTuple field " << name << " (" << type << ") in " << inputPath_ << std::endl;
          continue;
        }
        auto* address = entry.GetPtr<void>(name).get();
        auto* branch = tree.Branch(name.c_str(), address, (name + "/" + leaf->second).c_str());
        LogThrowIf(not branch, "Cannot create branch for " << name << " in " << inputPath_);
      }
      LogThrowIf(tree.GetNbranches() == 0, "No supported scalar fields in " << inputPath_);
      for( auto index : reader->GetEntryRange() ){
        reader->LoadEntry(index);
        LogThrowIf(tree.Fill() < 0, "Failed to write temporary tree " << path);
      }
      LogThrowIf(tree.Write() <= 0 or output.TestBit(TFile::kWriteError), "Failed to save temporary tree " << path);
      inputPath_ = path.string() + ":events";
    }
  };
#endif

  bool hasFormulaReferences(const std::string& formula_){
    return not FormulaUtils::extractFormulaReferenceNames(formula_).empty();
  }

  bool parseBracketToken(
      const std::string& formula_,
      size_t openingBracketPos_,
      size_t& closingBracketPos_,
      std::string& token_
  ){
    if( openingBracketPos_ >= formula_.size() or formula_[openingBracketPos_] != '[' ){ return false; }
    closingBracketPos_ = formula_.find(']', openingBracketPos_ + 1);
    LogExitIf(
        closingBracketPos_ == std::string::npos,
        "Invalid formula reference in \"" << formula_ << "\": missing closing ']'."
    );
    token_ = formula_.substr(openingBracketPos_ + 1, closingBracketPos_ - openingBracketPos_ - 1);
    return true;
  }

  std::string registerTreeExpressionAlias(
      DataDispenserCache& cache_,
      const std::string& treeExpression_
  ){
    auto existingAlias = cache_.eventFormulaTreeExpressionAliases.find(treeExpression_);
    if( existingAlias != cache_.eventFormulaTreeExpressionAliases.end() ){ return existingAlias->second; }

    std::string alias = "__gundam_formula_tree_expr_" + std::to_string(cache_.eventFormulaTreeExpressionAliases.size());
    cache_.eventFormulaTreeExpressionAliases[treeExpression_] = alias;

    cache_.addVarRequestedForIndexing(alias);
    cache_.variableDictEvalList.emplace_back();
    cache_.variableDictEvalList.back().name = alias;
    cache_.variableDictEvalList.back().expr = treeExpression_;
    cache_.variableDictEvalList.back().backend = DataDispenserCache::VariableDictEntry::TreeBufferExpression;

    return alias;
  }

  bool isGeneratedTreeExpressionAlias(const DataDispenserCache& cache_, const std::string& name_){
    return std::any_of(
        cache_.eventFormulaTreeExpressionAliases.begin(),
        cache_.eventFormulaTreeExpressionAliases.end(),
        [&](const auto& entry_){ return entry_.second == name_; }
    );
  }

  std::vector<std::string> filterDisplayedVariableNames(
      const DataDispenserCache& cache_,
      const std::vector<std::string>& variableNameList_
  ){
    std::vector<std::string> out;
    out.reserve(variableNameList_.size());
    for( const auto& varName : variableNameList_ ){
      if( isGeneratedTreeExpressionAlias(cache_, varName) ){ continue; }
      out.emplace_back(varName);
    }
    return out;
  }

  std::string resolveTreeArrayIndexToken(
      const std::string& token_,
      const std::map<std::string, std::string>& variableDict_
  ){
    auto dictEntry = variableDict_.find(token_);
    if( dictEntry == variableDict_.end() ){ return token_; }
    return FormulaUtils::resolveFormulaReferences(
        dictEntry->second,
        variableDict_,
        FormulaUtils::FormulaResolutionMode::StrictVariableDictOnly
    );
  }

  std::string buildTreeArrayExpression(
      const std::string& branchName_,
      const std::string& formula_,
      size_t firstIndexOpeningBracketPos_,
      size_t& expressionEnd_,
      const std::map<std::string, std::string>& variableDict_
  ){
    std::string output = branchName_;
    expressionEnd_ = firstIndexOpeningBracketPos_;

    while( expressionEnd_ < formula_.size() and formula_[expressionEnd_] == '[' ){
      size_t closingBracketPos{0};
      std::string token;
      parseBracketToken(formula_, expressionEnd_, closingBracketPos, token);
      output += "[" + resolveTreeArrayIndexToken(token, variableDict_) + "]";
      expressionEnd_ = closingBracketPos + 1;
    }

    return output;
  }

  std::string replaceAliasedTreeExpressions(
      const std::string& formula_,
      const std::map<std::string, std::string>& treeExpressionAliases_
  ){
    std::string output = formula_;
    for( const auto& entry : treeExpressionAliases_ ){
      auto firstArrayBracketPos = entry.first.find('[');
      auto bracketExpression = (
          firstArrayBracketPos == std::string::npos ?
          "[" + entry.first + "]" :
          "[" + entry.first.substr(0, firstArrayBracketPos) + "]" + entry.first.substr(firstArrayBracketPos)
      );

      GenericToolbox::replaceSubstringInsideInputString(output, bracketExpression, "[" + entry.second + "]");
    }
    return output;
  }

  std::string registerAndReplaceTreeArrayReferences(
      DataDispenserCache& cache_,
      const std::string& formula_,
      const std::map<std::string, std::string>& variableDict_
  ){
    std::string output;
    output.reserve(formula_.size());

    size_t cursor{0};
    while( cursor < formula_.size() ){
      if( std::isalpha(static_cast<unsigned char>(formula_[cursor])) or formula_[cursor] == '_' ){
        auto identifierBegin = cursor;
        cursor++;
        while(
            cursor < formula_.size()
            and (std::isalnum(static_cast<unsigned char>(formula_[cursor])) or formula_[cursor] == '_')
        ){
          cursor++;
        }

        if( cursor < formula_.size() and formula_[cursor] == '[' ){
          size_t expressionEnd = cursor;
          auto treeExpression = buildTreeArrayExpression(
              formula_.substr(identifierBegin, cursor - identifierBegin),
              formula_,
              cursor,
              expressionEnd,
              variableDict_
          );
          auto alias = registerTreeExpressionAlias(cache_, treeExpression);
          output += "[" + alias + "]";
          cursor = expressionEnd;
          continue;
        }

        output.append(formula_, identifierBegin, cursor - identifierBegin);
        continue;
      }

      if( formula_[cursor] != '[' ){
        output += formula_[cursor];
        cursor++;
        continue;
      }

      auto openingBracketPos = cursor;
      if( openingBracketPos == std::string::npos ){
        output.append(formula_, cursor, std::string::npos);
        break;
      }

      size_t firstClosingBracketPos{0};
      std::string firstToken;
      parseBracketToken(formula_, openingBracketPos, firstClosingBracketPos, firstToken);

      if(
          not FormulaUtils::extractFormulaReferenceNames("[" + firstToken + "]").empty()
          and variableDict_.find(firstToken) != variableDict_.end()
      ){
        output.append(formula_, cursor, firstClosingBracketPos - cursor + 1);
        cursor = firstClosingBracketPos + 1;
        continue;
      }

      if(
          FormulaUtils::extractFormulaReferenceNames("[" + firstToken + "]").empty()
          or firstClosingBracketPos + 1 >= formula_.size()
          or formula_[firstClosingBracketPos + 1] != '['
      ){
        output.append(formula_, cursor, firstClosingBracketPos - cursor + 1);
        cursor = firstClosingBracketPos + 1;
        continue;
      }

      size_t expressionEnd = firstClosingBracketPos + 1;
      auto treeExpression = buildTreeArrayExpression(
          firstToken,
          formula_,
          firstClosingBracketPos + 1,
          expressionEnd,
          variableDict_
      );
      auto alias = registerTreeExpressionAlias(cache_, treeExpression);

      output.append(formula_, cursor, openingBracketPos - cursor);
      output += "[" + alias + "]";
      cursor = expressionEnd;
    }

    return output;
  }

  bool isActiveVariableDictName(const DataDispenserCache& cache_, const std::string& name_){
    for( const auto& entry : cache_.variableDictEvalList ){
      if( entry.name == name_ ){ return true; }
    }
    return false;
  }

  const DataDispenserCache::VariableDictEntry* getActiveVariableDictEntry(const DataDispenserCache& cache_, const std::string& name_){
    for( const auto& entry : cache_.variableDictEvalList ){
      if( entry.name == name_ ){ return &entry; }
    }
    return nullptr;
  }

  bool doesVariableDictEntryNeedTreeValue(const DataDispenserCache::VariableDictEntry* entry_){
    return (
        entry_ != nullptr
        and entry_->backend == DataDispenserCache::VariableDictEntry::LibraryTransform
        and GenericToolbox::doesElementIsInVector(entry_->name, entry_->transformPtr->fetchRequestedVars())
    );
  }

  bool isEventBufferOnlyVariable(const DataDispenserCache& cache_, const std::string& name_){
    auto* entry = getActiveVariableDictEntry(cache_, name_);
    return (
        entry != nullptr
        and (
            entry->backend == DataDispenserCache::VariableDictEntry::EventBufferFormula
            or (
                entry->backend == DataDispenserCache::VariableDictEntry::LibraryTransform
                and not doesVariableDictEntryNeedTreeValue(entry)
            )
        )
    );
  }

  const std::string& getVariableExpression(
      const DataDispenserCache& cache_,
      const std::map<std::string, std::string>& variableDict_,
      const std::string& variable_
  ){
    auto* activeEntry = getActiveVariableDictEntry(cache_, variable_);
    if( activeEntry != nullptr ){
      if( activeEntry->backend == DataDispenserCache::VariableDictEntry::TreeBufferExpression ){
        return activeEntry->expr;
      }
      return variable_;
    }
    try{ return variableDict_.at(variable_); } catch( ... ) {}
    return variable_;
  }

  std::string getVariableDisplayExpression(
      const DataDispenserCache::VariableDictEntry* entry_
  ){
    if( entry_ == nullptr ){ return ""; }
    if( entry_->backend != DataDispenserCache::VariableDictEntry::LibraryTransform ){ return entry_->expr; }

    const auto& transform = *entry_->transformPtr;
    auto libraryFileName = GenericToolbox::getFileName(transform.getLibraryFile(), true);
    if( transform.getName().empty() or transform.getName() == transform.getOutputVariableName() ){
      return "evalFromLib(\"" + libraryFileName + "\")";
    }

    return "evalFromLib(\"" + transform.getName() + "\", \"" + libraryFileName + "\")";
  }

  void addVariablesRequestedByFormula(
      DataDispenserCache& cache_,
      const std::string& formula_,
      const std::map<std::string, std::string>& variableDict_,
      const std::map<std::string, EventVarTransformLib>& variableDictTransform_,
      bool strictFormulaReferences_,
      std::set<std::string>& variableDictStack_
  );

  void addVariableDictRequestedByName(
      DataDispenserCache& cache_,
      const std::string& name_,
      const std::map<std::string, std::string>& variableDict_,
      const std::map<std::string, EventVarTransformLib>& variableDictTransform_,
      std::set<std::string>& variableDictStack_
  ){
    auto dictEntry = variableDict_.find(name_);
    auto transformEntry = variableDictTransform_.find(name_);
    if( dictEntry == variableDict_.end() and transformEntry == variableDictTransform_.end() ){
      cache_.addVarRequestedForIndexing(name_);
      return;
    }

    if( isActiveVariableDictName(cache_, name_) ){ return; }
    LogExitIf(
        variableDictStack_.count(name_) != 0,
        "Cyclic variableDict reference detected while preparing variable \"" << name_ << "\"."
    );

    variableDictStack_.insert(name_);
    if( dictEntry != variableDict_.end() ){
      addVariablesRequestedByFormula(cache_, dictEntry->second, variableDict_, variableDictTransform_, true, variableDictStack_);
    }
    else{
      for( const auto& inputVarName : transformEntry->second.fetchRequestedVars() ){
        if( inputVarName == name_ ){
          cache_.addVarRequestedForIndexing(inputVarName);
          continue;
        }
        addVariableDictRequestedByName(cache_, inputVarName, variableDict_, variableDictTransform_, variableDictStack_);
      }
    }
    variableDictStack_.erase(name_);

    cache_.addVarRequestedForIndexing(name_);
    cache_.variableDictEvalList.emplace_back();
    cache_.variableDictEvalList.back().name = name_;
    if( dictEntry != variableDict_.end() ){
      cache_.variableDictEvalList.back().expr = dictEntry->second;
      cache_.variableDictEvalList.back().backend = (
          hasFormulaReferences(dictEntry->second) ?
          DataDispenserCache::VariableDictEntry::EventBufferFormula :
          DataDispenserCache::VariableDictEntry::TreeBufferExpression
      );
    }
    else{
      cache_.variableDictEvalList.back().backend = DataDispenserCache::VariableDictEntry::LibraryTransform;
      cache_.variableDictEvalList.back().transformPtr = &transformEntry->second;
    }
  }

  void addVariablesRequestedByFormula(
      DataDispenserCache& cache_,
      const std::string& formula_,
      const std::map<std::string, std::string>& variableDict_,
      const std::map<std::string, EventVarTransformLib>& variableDictTransform_,
      bool strictFormulaReferences_,
      std::set<std::string>& variableDictStack_
  ){
    if( formula_.empty() ){ return; }

    auto formula = registerAndReplaceTreeArrayReferences(cache_, formula_, variableDict_);

    for( const auto& referenceName : FormulaUtils::extractFormulaReferenceNames(formula) ){
      auto dictEntry = variableDict_.find(referenceName);
      if( dictEntry != variableDict_.end() ){
        addVariableDictRequestedByName(cache_, referenceName, variableDict_, variableDictTransform_, variableDictStack_);
      }
      else if( variableDictTransform_.find(referenceName) != variableDictTransform_.end() ){
        addVariableDictRequestedByName(cache_, referenceName, variableDict_, variableDictTransform_, variableDictStack_);
      }
      else if( isActiveVariableDictName(cache_, referenceName) ){
        cache_.addVarRequestedForIndexing(referenceName);
      }
      else{
        LogExitIf(
            strictFormulaReferences_,
            "Unknown variableDict reference [" << referenceName << "] in formula \"" << formula_ << "\"."
        );
        cache_.addVarRequestedForIndexing(referenceName);
      }
    }

    for( const auto& bareVarName : FormulaUtils::extractBareVariableNames(formula) ){
      cache_.addVarRequestedForIndexing(bareVarName);
    }
  }

  void addVariablesRequestedByFormula(
      DataDispenserCache& cache_,
      const std::string& formula_,
      const std::map<std::string, std::string>& variableDict_,
      const std::map<std::string, EventVarTransformLib>& variableDictTransform_,
      bool strictFormulaReferences_
  ){
    std::set<std::string> variableDictStack;
    addVariablesRequestedByFormula(cache_, formula_, variableDict_, variableDictTransform_, strictFormulaReferences_, variableDictStack);
  }

  void compileEventFormula(
      ThreadSharedData::VariableBuffer::EventFormula& eventFormula_,
      const std::string& formulaStr_,
      const std::vector<std::string>& eventVariableNameList_
  ){
    eventFormula_.evaluator.setFormulaStr(FormulaUtils::convertBareVariablesToFormulaParameters(formulaStr_));
    eventFormula_.evaluator.setInputNames(eventVariableNameList_);
  }

  void compileRuntimeFormula(
      ThreadSharedData::VariableBuffer::RuntimeFormula& formula_,
      GenericToolbox::TreeBuffer& treeBuffer_,
      const std::string& formulaStr_,
      const std::vector<std::string>& eventVariableNameList_,
      const std::map<std::string, std::string>& treeExpressionAliases_
  ){
    formula_ = ThreadSharedData::VariableBuffer::RuntimeFormula();
    if( formulaStr_.empty() ){ return; }

    auto formulaStr = replaceAliasedTreeExpressions(formulaStr_, treeExpressionAliases_);

    if( hasFormulaReferences(formulaStr) ){
      formula_.backend = ThreadSharedData::VariableBuffer::RuntimeFormula::EventBufferFormula;
      compileEventFormula(formula_.eventFormula, formulaStr, eventVariableNameList_);
      return;
    }

    if( FormulaUtils::extractBareVariableNames(formulaStr).empty() ){
      formula_.backend = ThreadSharedData::VariableBuffer::RuntimeFormula::EventBufferFormula;
      compileEventFormula(formula_.eventFormula, formulaStr, eventVariableNameList_);
      return;
    }

    formula_.backend = ThreadSharedData::VariableBuffer::RuntimeFormula::TreeBufferExpression;
    ThreadSharedData::VariableBuffer::storeTempIndex(
        formula_.treeExpression,
        treeBuffer_.addExpression(formulaStr)
    );
  }

  void unfoldRuntimeFormula(
      ThreadSharedData::VariableBuffer::RuntimeFormula& formula_,
      const std::vector<std::shared_ptr<GenericToolbox::TreeBuffer::ExpressionBuffer>>& expressionBufferList_
  ){
    if( formula_.backend != ThreadSharedData::VariableBuffer::RuntimeFormula::TreeBufferExpression ){ return; }
    ThreadSharedData::VariableBuffer::unfoldTempIndex(formula_.treeExpression, expressionBufferList_);
  }

  void evalVariableDict(Event& event_, std::vector<ThreadSharedData::VariableBuffer::VariableDictBuffer>& variableDictEvalList_){
    for( auto& entry : variableDictEvalList_ ){
      if( entry.isLibraryTransform ){
        entry.transform.evalAndStore(event_);
      }
      else{
        event_.getVariables().getVarList()[entry.outputVarIndex].set(entry.formula.eval(event_));
      }
    }
  }

}


void DataDispenser::applyTemplates(ConfigReader& config_, const std::vector<DatasetDefinitionTemplate>& templates_){
  config_.defineFields({{"useTemplates"}});
  if( not config_.hasField("useTemplates") ){ return; }

  ConfigUtils::ConfigBuilder configBuilder;
  for( auto& reference : config_.loop("useTemplates") ){
    reference.clearFields();
    reference.defineFields({
      {FieldFlag::MANDATORY, "name"},
      {"isEnabled"},
    });
    reference.checkConfiguration();
    if( not reference.fetchValue("isEnabled", true) ){ continue; }
    const auto name = reference.fetchValue<std::string>("name");
    auto templateIt = std::find_if(templates_.begin(), templates_.end(),
                                  [&name](const DatasetDefinitionTemplate& template_){ return template_.getName() == name; });
    LogThrowIf(templateIt == templates_.end(), "Unknown data dispenser template: " << name);
    auto templateConfig = templateIt->getConfig().getConfig();
    templateConfig.erase("name");
    if( not templateConfig.empty() ){ configBuilder.override(templateConfig); }
  }
  auto ownConfig = config_.getConfig();
  ownConfig.erase("useTemplates");
  if( not ownConfig.empty() ){ configBuilder.override(ownConfig); }
  config_.setConfig(configBuilder.getConfig());
}

void DataDispenser::prepareConfig(ConfigReader &config_){
  config_.clearFields();
  config_.defineFields({
    {"name"},
    {"tree"},
    {"filePathList"},
    {"debugNbMaxEventsToLoad"},
    {"fromHistContent"},
    {"dummyVariablesList"},
    {"useReweightEngine", {"useMcContainer"}},
    {"variablesTransform"},
    {"eventVariableAsWeight"},
    {"additionalLeavesStorage"},
    {"dialIndexFormula"},
    {"overridePropagatorConfig"},
    {"selectionCutFormula"},
    {"allowMultipleSamplesPerEntry"},
    {"enableDialInputCache"},
    {"nominalWeightFormula", {"nominalTreeWeightFormula"}},
    {"variableDict", {"overrideLeafDict"}},
    {"fromModel", {"fromMc"}},
    {"evalModelAt"},
  });
  config_.checkConfiguration();
}
void DataDispenser::configureImpl(){
  DataDispenser::prepareConfig(_config_);

  _config_.fillValue(_parameters_.name, "name");

  // histograms don't need other parameters
  if( _config_.hasField("fromHistContent" ) ) {
    LogDebugIf(GundamGlobals::isDebug()) << "Dataset \"" << _parameters_.name << "\" will be defined with histogram data." << std::endl;
    auto fromHistConfig(_config_.fetchValue<ConfigReader>("fromHistContent"));

    fromHistConfig.defineFields({
      {"fromRootFile"},
      {"sampleList"},
    });

    _parameters_.fromHistContent.isEnabled = true;
    _parameters_.fromHistContent.rootFilePath = fromHistConfig.fetchValue<std::string>("fromRootFile");

    auto sampleListConfig(fromHistConfig.loop("sampleList"));
    _parameters_.fromHistContent.sampleHistList.reserve(sampleListConfig.size());
    for( auto& sampleConfig : sampleListConfig ){
      sampleConfig.defineFields({
        {FieldFlag::MANDATORY, "name"},
        {FieldFlag::MANDATORY, "hist"},
        {"axisList", {"axis"}},
      });

      auto& sampleHist = _parameters_.fromHistContent.addSampleHist(sampleConfig.fetchValue<std::string>("name"));
      sampleConfig.fillValue(sampleHist.hist, "hist");
      sampleConfig.fillValue(sampleHist.axisList, "axisList");
    }

    return;
  }

  _parameters_.variableDict.clear();
  _parameters_.variableDictTransform.clear();
  for( auto& entry : _config_.loop("variableDict") ){
    entry.defineFields({
      {FieldFlag::MANDATORY, "name", {"eventVar"}},
      {"expr", {"expression", "leafVar"}},
      {"evalFromLib"},
    });
    entry.checkConfiguration();
    auto varName = entry.fetchValue<std::string>("name");
    bool hasExpr = entry.hasField("expr");
    bool hasEvalFromLib = entry.hasField("evalFromLib");
    LogExitIf(hasExpr == hasEvalFromLib, "variableDict entry \"" << varName << "\" must define exactly one of: expr, evalFromLib.");
    LogExitIf(
        _parameters_.variableDict.count(varName) != 0 or _parameters_.variableDictTransform.count(varName) != 0,
        "Duplicate variableDict entry: " << varName
    );

    if( hasExpr ){
      _parameters_.variableDict[ varName ] = entry.fetchValue<std::string>("expr");
    }
    else{
      auto evalFromLibConfig = entry.fetchValue<ConfigReader>("evalFromLib");
      auto& transform = _parameters_.variableDictTransform[varName];
      transform.configureFromVariableDict(varName, evalFromLibConfig);
    }
  }

  int index{0};
  for( auto& varTransform : _config_.loop("variablesTransform") ){
    EventVarTransformLib transform;
    transform.configure(varTransform);
    transform.setIndex(index++);
    if( not transform.isEnabled() ){ continue; }

    auto varName = transform.getOutputVariableName();
    LogExitIf(varName.empty(), "variablesTransform entry has an empty outputVariableName.");
    LogExitIf(
        _parameters_.variableDict.count(varName) != 0 or _parameters_.variableDictTransform.count(varName) != 0,
        "Deprecated variablesTransform output \"" << varName << "\" collides with an existing variableDict entry."
    );
    LogNotice << "Deprecated config field \"variablesTransform\" defines \"" << varName
               << "\". Please use variableDict/evalFromLib instead." << std::endl;
    _parameters_.variableDictTransform[varName] = transform;
  }

  _config_.fillValue(_parameters_.eventVariableAsWeight, "eventVariableAsWeight");

  // options
  _config_.fillValue(_parameters_.globalTreePath, "tree");
  _parameters_.filePathList.clear();
  const auto* filePathListConfig = _config_.getConfigEntry("filePathList").second;
  if( filePathListConfig != nullptr ){
    LogExitIf(not filePathListConfig->is_array(), "filePathList must be a list.");
    _parameters_.filePathList.reserve(filePathListConfig->size());

    std::set<std::string> expectedFriendNameSet;
    bool hasEnabledFilePathEntry{false};
    for( size_t iEntry = 0; iEntry < filePathListConfig->size(); ++iEntry ){
      const auto& filePathConfig = filePathListConfig->at(iEntry);
      _parameters_.filePathList.emplace_back();
      auto& filePathEntry = _parameters_.filePathList.back();

      // Keep the legacy list(string) syntax fully compatible.
      if( filePathConfig.is_string() ){
        filePathEntry.path = GenericToolbox::Json::get<std::string>(filePathConfig);
      }
      else{
        LogExitIf(not filePathConfig.is_object(), "filePathList/" << iEntry << " must be a string or an object.");
        ConfigReader entryConfig(filePathConfig);
        entryConfig.setParentPath(GenericToolbox::joinPath(_config_.getParentPath(), "filePathList", iEntry));
        entryConfig.defineFields({
          {FieldFlag::MANDATORY, "name"},
          {FieldFlag::MANDATORY, "path"},
          {"isEnabled"},
          {"friendList"},
        });
        entryConfig.checkConfiguration();
        filePathEntry.name = entryConfig.fetchValue<std::string>("name");
        filePathEntry.path = entryConfig.fetchValue<std::string>("path");
        entryConfig.fillValue(filePathEntry.isEnabled, "isEnabled");

        for( auto& friendConfig : entryConfig.loop("friendList") ){
          friendConfig.defineFields({
            {FieldFlag::MANDATORY, "name"},
            {FieldFlag::MANDATORY, "path"},
            {"isEnabled"},
            {"treeList"},
          });
          friendConfig.checkConfiguration();

          DataDispenserParameters::FilePathEntry::FriendTree friendEntry;
          friendEntry.name = friendConfig.fetchValue<std::string>("name");
          friendEntry.path = friendConfig.fetchValue<std::string>("path");
          friendConfig.fillValue(friendEntry.isEnabled, "isEnabled");
          if( friendConfig.getConfigEntry("treeList").second != nullptr ){
            auto treeList = friendConfig.fetchValue<std::vector<std::string>>("treeList");
            LogExitIf(treeList.empty(), "Friend \"" << friendEntry.name << "\": treeList must not be empty.");
            LogExitIf(
                GenericToolbox::parseRootObjectPath(friendEntry.path).hasObjectPath,
                "Friend \"" << friendEntry.name << "\": path must contain only the ROOT file path when treeList is provided."
            );
            for( const auto& treePath : treeList ){
              LogExitIf(treePath.empty(), "Friend \"" << friendEntry.name << "\": treeList contains an empty tree path.");
              auto treeEntry = friendEntry;
              // The group name identifies the config entry; each tree has its own ROOT alias.
              treeEntry.name = treePath;
              treeEntry.path += ":" + treePath;
              filePathEntry.friendList.emplace_back(std::move(treeEntry));
            }
          }
          else{
            filePathEntry.friendList.emplace_back(std::move(friendEntry));
          }
        }
      }
      std::set<std::string> friendNameSet;
      for( const auto& friendEntry : filePathEntry.friendList ){
        LogExitIf(
            not friendNameSet.emplace(friendEntry.name).second,
            "Duplicate friend name \"" << friendEntry.name << "\" in filePathList/" << iEntry
        );
      }
      if( not filePathEntry.isEnabled ){ continue; }

      std::set<std::string> enabledFriendNameSet;
      for( const auto& friendEntry : filePathEntry.friendList ){
        if( friendEntry.isEnabled ){ enabledFriendNameSet.emplace(friendEntry.name); }
      }
      if( not hasEnabledFilePathEntry ){
        expectedFriendNameSet = std::move(enabledFriendNameSet);
        hasEnabledFilePathEntry = true;
      }
      else{
        LogExitIf(
            enabledFriendNameSet != expectedFriendNameSet,
            "Every enabled filePathList entry must define the same enabled friend names, so that the friend TChains remain aligned."
        );
      }
    }
  }
  _config_.fillValue(_parameters_.additionalVarsStorage, "additionalLeavesStorage");
  _config_.fillValue(_parameters_.dummyVariablesList, "dummyVariablesList");
  _config_.fillValue(_parameters_.useReweightEngine, "useReweightEngine");
  _config_.fillValue(_parameters_.debugNbMaxEventsToLoad, "debugNbMaxEventsToLoad");
  _config_.fillValue(_parameters_.dialIndexFormula, "dialIndexFormula");
  _config_.fillValue(_parameters_.overridePropagatorConfig, "overridePropagatorConfig");
  _config_.fillValue(_parameters_.evalModelAt, "evalModelAt");
  _config_.fillValue(_parameters_.allowMultipleSamplesPerEntry, "allowMultipleSamplesPerEntry");
  _config_.fillValue(_parameters_.enableDialInputCache, "enableDialInputCache");

  _config_.fillFormula(_parameters_.selectionCutFormulaStr, "selectionCutFormula", "&&");
  _config_.fillFormula(_parameters_.nominalWeightFormulaStr, "nominalWeightFormula", "*");

}
void DataDispenser::initializeImpl(){

  _config_.printUnusedKeys();

  for( auto& entry: _parameters_.variableDictTransform ){
    entry.second.initialize();
  }

}

void DataDispenser::load(Propagator& propagator_){
  LogInfo << "Loading dataset: " << getTitle() << std::endl;
  LogExitIf(not this->isInitialized(), "Can't load while not initialized.");
  LogExitIf(not propagator_.isInitialized(), "Can't load while propagator_ is not initialized.");

  _cache_.clear();
  _nbThreadsForLoad_ = 0;
  _cache_.propagatorPtr = &propagator_;

  if( not _parameters_.overridePropagatorConfig.empty() ){
    ConfigUtils::ConfigBuilder configHandler( _cache_.propagatorPtr->getConfig().getConfig() );
    configHandler.override( _parameters_.overridePropagatorConfig );

    if( not _cache_.propagatorPtr->isConfiguredWith(configHandler.getConfig()) ){
      ConfigReader ch( configHandler.getConfig() );
      ch.setParentPath(_cache_.propagatorPtr->getConfig().getParentPath());
      _cache_.propagatorPtr->setConfig(ch);

      LogNotice << "Re-configuring the propagator with overriden parameters..." << std::endl;
      _cache_.propagatorPtr->configure();
      _cache_.propagatorPtr->initialize();
    }
  }

  this->buildSampleToFillList();

  if( _cache_.samplesToFillList.empty() ){
    LogWarning << "No samples were selected for dataset: " << getTitle() << std::endl;
    return;
  }

  if( _parameters_.fromHistContent.isEnabled ){
    this->loadFromHistContent();
    return;
  }

  _cache_.inputFiles = _parameters_.filePathList;
#ifdef GUNDAM_HAS_RNTUPLE
  TemporaryTrees temporaryTrees;
#endif
  auto prepareInput = [&](std::string& path_, const std::string& description_){
    const auto source = resolveRootFileAndTreePath(path_, _parameters_.globalTreePath);
    TDirectory::TContext context;
    std::unique_ptr<TFile> file(TFile::Open(source.filePath.c_str(), "READ"));
    LogExitIf(not GenericToolbox::doesTFileIsValid(file.get()), "Could not open " << description_ << ": " << source.filePath);
    if( file->Get<TTree>(source.treePath.c_str()) ){ return; }
#ifdef GUNDAM_HAS_RNTUPLE
    std::unique_ptr<ROOT::RNTuple> ntuple(file->Get<ROOT::RNTuple>(source.treePath.c_str()));
    if( ntuple ){
      temporaryTrees.convert(*ntuple, path_);
      return;
    }
#endif
    LogExit("Could not open " << description_ << ": " << source.filePath << " with TTree " << source.treePath);
  };
  for( auto& fileEntry : _cache_.inputFiles ){
    if( not fileEntry.isEnabled ){ continue; }
    prepareInput(fileEntry.path, "ROOT file");
    for( auto& friendEntry : fileEntry.friendList ){
      if( friendEntry.isEnabled ){ prepareInput(friendEntry.path, "friend \"" + friendEntry.name + "\""); }
    }
  }

  this->selectLoadThreadCount();
  this->checkFileDescriptorLimit();
  this->parseStringParameters();
  this->fetchRequestedLeaves();
  this->doEventSelection();
  this->preAllocateMemory();
  this->readAndFill();

  LogInfo << "Loaded " << getTitle() << std::endl;
  if (this->_unbinnedEvents_.getValue() > 0) {
#ifdef GUNDAM_EXIT_ON_UNBINNED_EVENTS
    // Exit since the fitted results will be "wrong".
    LogError << "Invalid event selection or likelihood definition"
             << std::endl
             << "Events selected, but not included in a likelihood bin: "
             << this->_unbinnedEvents_.getValue()
             << std::endl;
    LogExit("Incorrect event selection or likelihood binning");
#else
    LogNotice << "Mismatch between event selection and likelihood definitions"
             << std::endl
             << "Events selected, but not included in likelihood: "
             << this->_unbinnedEvents_.getValue()
             << std::endl;
#endif
 }

}
std::string DataDispenser::getTitle(){
  std::stringstream ss;
  if( _owner_ != nullptr ) ss << _owner_->getName();
  ss << "/" << _parameters_.name;
  return ss.str();
}

void DataDispenser::buildSampleToFillList(){
  LogInfo << "Fetching samples to fill..." << std::endl;

  for( auto& sample : _cache_.propagatorPtr->getSampleSet().getSampleList() ){
    if( not sample.isEnabled() ) continue;
    if( sample.isDatasetValid(_owner_->getName()) ){
      _cache_.samplesToFillList.emplace_back(&sample);
    }
  }

  if( _cache_.samplesToFillList.empty() ){
    LogInfo << "No sample selected." << std::endl;
    return;
  }
}
void DataDispenser::parseStringParameters() {

  auto replaceToyIndexFct = [&](std::string& formula_){
    if( GenericToolbox::hasSubStr(formula_, "<I_TOY>") ){
      LogExitIf(_cache_.propagatorPtr->getIThrow()==-1, "<I_TOY> not set.");
      GenericToolbox::replaceSubstringInsideInputString(formula_, "<I_TOY>", std::to_string(_cache_.propagatorPtr->getIThrow()));
    }
  };

  if( not _parameters_.variableDict.empty() ){
    for( auto& entryDict : _parameters_.variableDict ){ replaceToyIndexFct(entryDict.second); }
    LogInfo << "Variable dictionary: " << GenericToolbox::toString(_parameters_.variableDict) << std::endl;
  }

  replaceToyIndexFct(_parameters_.dialIndexFormula);
  replaceToyIndexFct(_parameters_.nominalWeightFormulaStr);
  replaceToyIndexFct(_parameters_.selectionCutFormulaStr);

  // add surrounding parenthesis to force the LeafForm to treat it as a TFormula
  if(not _parameters_.dialIndexFormula.empty()){ _parameters_.dialIndexFormula = "(" + _parameters_.dialIndexFormula + ")"; }
  if(not _parameters_.nominalWeightFormulaStr.empty()){ _parameters_.nominalWeightFormulaStr = "(" + _parameters_.nominalWeightFormulaStr + ")"; }
  if(not _parameters_.selectionCutFormulaStr.empty()){ _parameters_.selectionCutFormulaStr = "(" + _parameters_.selectionCutFormulaStr + ")"; }
}
void DataDispenser::doEventSelection(){
  LogInfo << "Performing event selection..." << std::endl;

  LogInfo << "Event selection..." << std::endl;

  // Could lead to weird behaviour of ROOT object otherwise:
  ROOT::EnableThreadSafety();

  // how meaning buffers?
  int nThreads{getNbParallelCpu()};
  if( _owner_->isDevSingleThreadEventSelection() ) { nThreads = 1; }

  Long64_t nEntries{0};
  {
    auto treeChain{this->openChain(true)};
    nEntries = treeChain->GetEntries();
  }
  LogExitIf(nEntries == 0, "TChain is empty.");
  LogInfo << "Will read " << nEntries << " event entries." << std::endl;

  _cache_.threadSelectionResults.resize(nThreads);
  for( auto& threadResults : _cache_.threadSelectionResults ){
    threadResults.sampleNbOfEvents.resize(_cache_.samplesToFillList.size(), 0);
    threadResults.entrySampleIndexList.reserve(nEntries);
    // for (auto& sampleIdxList : threadResults.entrySampleIndexList){ sampleIdxList.clear(); sampleIdxList.reserve(1); }
  }

  if( not _owner_->isDevSingleThreadEventSelection() ) {
    GenericToolbox::ParallelWorker threadPool;
    threadPool.setNThreads( getNbParallelCpu() );
    threadPool.addJob(__METHOD_NAME__, [this](int iThread_){ this->eventSelectionFunction(iThread_); });
    threadPool.runJob(__METHOD_NAME__);
    threadPool.removeJob(__METHOD_NAME__);
  }
  else {
    this->eventSelectionFunction(-1);
  }

  LogInfo << "Merging thread results..." << std::endl;
  _cache_.sampleNbOfEvents.resize(_cache_.samplesToFillList.size(), 0);

  // get minimum overhead with low capacity
  // _cache_.entrySampleIndexList.reserve(nEntries);
  // for (auto& sampleIdxList : _cache_.entrySampleIndexList){ sampleIdxList.clear(); sampleIdxList.reserve(1); }

  for( auto& threadResults : _cache_.threadSelectionResults ){
    // merging nEvents

    for( int iSample = 0 ; iSample < int(_cache_.sampleNbOfEvents.size()) ; iSample++ ){
      _cache_.sampleNbOfEvents[iSample] += threadResults.sampleNbOfEvents[iSample];
    }

    _cache_.entrySampleIndexList.append_move(std::move(threadResults.entrySampleIndexList));

  }

  LogInfo << "Freeing up thread buffers..." << std::endl;
  _cache_.threadSelectionResults.clear();

  // get total amount
  for(size_t iSample = 0 ; iSample < _cache_.samplesToFillList.size() ; iSample++ ){
    _cache_.totalNbEvents += _cache_.sampleNbOfEvents[iSample];
  }

  if( _owner_->isShowSelectedEventCount() ){
    LogInfo << "Events passing selection cuts:" << std::endl;
    GenericToolbox::TablePrinter t;
    t << "Sample" << GenericToolbox::TablePrinter::NextColumn;
    t << "Selection" << GenericToolbox::TablePrinter::NextColumn;
    t << "# of events" << GenericToolbox::TablePrinter::NextLine;
    for(size_t iSample = 0 ; iSample < _cache_.samplesToFillList.size() ; iSample++ ){
      t << _cache_.samplesToFillList[iSample]->getName() << GenericToolbox::TablePrinter::NextColumn;
      t << _cache_.samplesToFillList[iSample]->getSelectionCutsStr() << GenericToolbox::TablePrinter::NextColumn;
      t << _cache_.sampleNbOfEvents[iSample] << GenericToolbox::TablePrinter::NextLine;
    }
    t.addSeparatorLine();
    t << "Total" << GenericToolbox::TablePrinter::NextColumn;
    t << "" << GenericToolbox::TablePrinter::NextColumn;
    t << _cache_.totalNbEvents << GenericToolbox::TablePrinter::NextLine;
    t.printTable();
  }

}
void DataDispenser::fetchRequestedLeaves(){
  LogInfo << "Poll all objects for requested variables..." << std::endl;

  if( _parameters_.useReweightEngine ){
    LogInfo << "Selecting dial collections..." << std::endl;
    for( auto& dialCollection : _cache_.propagatorPtr->getDialCollectionList() ){
      if( not dialCollection.isEnabled() ){ continue; }
      if( not dialCollection.isDatasetValid( _owner_->getName() ) ){ continue; }
      bool parentValid = true;
      for( int parent = dialCollection.getCompositeParentIndex() ; parent >= 0 ; ){
        const auto& parentCollection = _cache_.propagatorPtr->getDialCollectionList().at(parent);
        if( not parentCollection.isEnabled() or not parentCollection.isDatasetValid(_owner_->getName()) ){
          parentValid = false;
          break;
        }
        parent = parentCollection.getCompositeParentIndex();
      }
      if( not parentValid ){ continue; }
      _cache_.dialCollectionsRefList.emplace_back( &dialCollection );
    }
  }

  if( not _cache_.dialCollectionsRefList.empty() ) {
    std::vector<std::string> indexRequests;
    for( auto& dialCollection : _cache_.dialCollectionsRefList ) {
      if( const auto& definition = dialCollection->getEventFormulaDefinition() ){
        for( const auto& name : definition->eventVariables ){
          std::set<std::string> variableDictStack;
          addVariableDictRequestedByName(_cache_, name, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
          GenericToolbox::addIfNotInVector(name, _cache_.propagatorPtr->getSampleSet().getEventVariableNameList());
        }
      }
      auto applyConditionFormulaStr = dialCollection->getApplyConditionStr();
      if( not applyConditionFormulaStr.empty() ) {
        addVariablesRequestedByFormula(_cache_, applyConditionFormulaStr, _parameters_.variableDict, _parameters_.variableDictTransform, false);
        LogInfo << "DialCollection \"" << dialCollection->getTitle()
                << "\" applyCondition: \"" << applyConditionFormulaStr << "\"" << std::endl;
      }
      if( not dialCollection->getDialLeafName().empty() ){
        GenericToolbox::addIfNotInVector(dialCollection->getDialLeafName(), indexRequests);
      }
      if( not dialCollection->getDialInterfaceList().empty() ){
        for( const auto& bin : dialCollection->getBinning() ){
          for( const auto& edges : bin.getEdgesList() ){
            GenericToolbox::addIfNotInVector(edges.varName, indexRequests);
          }
        }
      }
      for( auto& leafName : dialCollection->getExtraLeafNames()) {
        GenericToolbox::addIfNotInVector(leafName, indexRequests);
      }
    }
    LogInfo << "DialCollection requests for indexing: " << GenericToolbox::toString(indexRequests) << std::endl;
    for( auto& var : indexRequests ){
      std::set<std::string> variableDictStack;
      addVariableDictRequestedByName(_cache_, var, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
    }
  }

  // Variable dial targets must be available even when they are not binning axes.
  for( const auto& name : _cache_.propagatorPtr->getSampleSet().getEventVariableNameList() ){
    std::set<std::string> variableDictStack;
    addVariableDictRequestedByName(_cache_, name, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
  }

  // Sample binning variables are also stored when dynamic binning is enabled.
  {
    std::vector<std::string> varForIndexingListBuffer{};
    for (const auto& sample : _cache_.propagatorPtr->getSampleSet().getSampleList()) {
      for (const auto& binContext : sample.getHistogram().getBinContextList()) {
        for (const auto& edges : binContext.getBin().getEdgesList()) {
          GenericToolbox::addIfNotInVector(edges.varName, varForIndexingListBuffer);
          if( sample.isUseDynamicBinning() or sample.getHistogram().isBinningResponseEnabled() ){
            GenericToolbox::addIfNotInVector(edges.varName, _cache_.propagatorPtr->getSampleSet().getEventVariableNameList());
          }
        }
      }
      if( not sample.getSelectionCutsStr().empty() ){
        addVariablesRequestedByFormula(_cache_, sample.getSelectionCutsStr(), _parameters_.variableDict, _parameters_.variableDictTransform, false);
      }
      auto sampleWeightFormulaStr = sample.getSampleWeightFormulaStr();
      if( not sampleWeightFormulaStr.empty() ){
        addVariablesRequestedByFormula(_cache_, sampleWeightFormulaStr, _parameters_.variableDict, _parameters_.variableDictTransform, false);
        LogInfo << "Sample \"" << sample.getName() << "\" weight formula: \"" << sampleWeightFormulaStr << "\"" << std::endl;
      }
    }
    const auto& additiveResponse = _cache_.propagatorPtr->getAdditiveResponse();
    for( const auto* sample : _cache_.samplesToFillList ){
      GenericToolbox::mergeInVector(varForIndexingListBuffer, additiveResponse.getBinningVariables(sample->getIndex()), false);
    }
    LogInfo << "Samples variable request for indexing: " << GenericToolbox::toString(varForIndexingListBuffer) << std::endl;
    for( auto &var: varForIndexingListBuffer ){
      std::set<std::string> variableDictStack;
      addVariableDictRequestedByName(_cache_, var, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
    }
  }

  // for event weight
  if( not _parameters_.eventVariableAsWeight.empty() ){
    LogInfo << "Variable for event weight: " << _parameters_.eventVariableAsWeight << std::endl;
    std::set<std::string> variableDictStack;
    addVariableDictRequestedByName(_cache_, _parameters_.eventVariableAsWeight, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
  }

  // plotGen -> for storage as we need those in prefit and postfit
  if( _plotGeneratorPtr_ != nullptr ){
    std::vector<std::string> varForStorageListBuffer{};
    varForStorageListBuffer = _plotGeneratorPtr_->fetchListOfVarToPlot(_parameters_.isData);
    if( not _parameters_.isData ){
      for( auto& var : _plotGeneratorPtr_->fetchListOfSplitVarNames() ){
        GenericToolbox::addIfNotInVector(var, varForStorageListBuffer);
      }
    }
    LogInfo << "PlotGenerator variable request for storage: " << GenericToolbox::toString(varForStorageListBuffer) << std::endl;
    for( auto& var : varForStorageListBuffer ) {
      std::set<std::string> variableDictStack;
      addVariableDictRequestedByName(_cache_, var, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
      GenericToolbox::addIfNotInVector(var, _cache_.propagatorPtr->getSampleSet().getEventVariableNameList());
    }
  }

  // storage requested by user
  {
    std::vector<std::string> varForStorageListBuffer{};
    varForStorageListBuffer = _parameters_.additionalVarsStorage;
    LogInfo << "Additional var requests for storage:" << GenericToolbox::toString(varForStorageListBuffer) << std::endl;
    for (auto &var: varForStorageListBuffer) {
      std::set<std::string> variableDictStack;
      addVariableDictRequestedByName(_cache_, var, _parameters_.variableDict, _parameters_.variableDictTransform, variableDictStack);
      GenericToolbox::addIfNotInVector(var, _cache_.propagatorPtr->getSampleSet().getEventVariableNameList());
    }
  }

  addVariablesRequestedByFormula(_cache_, _parameters_.selectionCutFormulaStr, _parameters_.variableDict, _parameters_.variableDictTransform, false);
  addVariablesRequestedByFormula(_cache_, _parameters_.nominalWeightFormulaStr, _parameters_.variableDict, _parameters_.variableDictTransform, false);
  addVariablesRequestedByFormula(_cache_, _parameters_.dialIndexFormula, _parameters_.variableDict, _parameters_.variableDictTransform, false);

  // LogInfo << "Vars requested for indexing: " << GenericToolbox::toString(_cache_.varsRequestedForIndexing, false) << std::endl;
  LogInfo << "Vars requested for storage: " << GenericToolbox::toString(_cache_.propagatorPtr->getSampleSet().getEventVariableNameList(), false) << std::endl;

  // Now build the var to leaf translation
  for( auto& var : _cache_.varsRequestedForIndexing ){
    _cache_.varToLeafDict[var].first = var;    // default is the same name
    _cache_.varToLeafDict[var].second = false; // is dummy branch?

    // strip brackets
    _cache_.varToLeafDict[var].first = GenericToolbox::stripBracket(_cache_.varToLeafDict[var].first, '[', ']');

    // look for override requests
    if(
        GenericToolbox::isIn(_cache_.varToLeafDict[var].first, _parameters_.variableDict)
        and not isActiveVariableDictName(_cache_, var)
    ){
      // leafVar will actually be the override leaf name while event will keep the original name
      _cache_.varToLeafDict[var].first = _parameters_.variableDict[_cache_.varToLeafDict[var].first];
      _cache_.varToLeafDict[var].first = GenericToolbox::stripBracket(_cache_.varToLeafDict[var].first, '[', ']');
    }

    if( isActiveVariableDictName(_cache_, var) and not doesVariableDictEntryNeedTreeValue(getActiveVariableDictEntry(_cache_, var)) ){
      _cache_.varToLeafDict[var].second = true;
    }
  }

}
void DataDispenser::preAllocateMemory(){
  LogInfo << "Pre-allocating memory..." << std::endl;
  /// \brief The following lines are necessary since the events might get
  /// resized while being in multi-thread Because std::vector is insuring
  /// continuous memory allocation, a resize sometimes lead to the full moving
  /// of a vector memory. This is not thread safe, so better ensure the vector
  /// won't have to do this by allocating the right event size.

  auto treeChain = openChain();
  GenericToolbox::TreeBuffer treeBuffer;
  treeBuffer.setTree(treeChain.get());

  for( auto& var : _cache_.varsRequestedForIndexing ){
    if( isEventBufferOnlyVariable(_cache_, var) ){ continue; }
    treeBuffer.addExpression( getVariableExpression( var ) );
  }
  treeBuffer.initialize();

  Event eventPlaceholder;
  eventPlaceholder.getIndices().dataset = _owner_->getDataSetIndex();
  eventPlaceholder.getVariables().setVarNameList( _cache_.propagatorPtr->getSampleSet().getEventVariableNameList() );

  std::vector<const GenericToolbox::TreeBuffer::ExpressionBuffer*> expList{};
  for( auto& storageVar : *eventPlaceholder.getVariables().getNameListPtr() ){
    if( isEventBufferOnlyVariable(_cache_, storageVar) ){
      expList.emplace_back(nullptr);
      continue;
    }
    expList.emplace_back( treeBuffer.getExpressionBuffer(getVariableExpression( storageVar )) );
  }

  for( size_t iExp = 0 ; iExp < expList.size() ; iExp++ ){
    if( expList[iExp] == nullptr ){ eventPlaceholder.getVariables().getVarList()[iExp].set(0.); }
    else{ eventPlaceholder.getVariables().getVarList()[iExp].set(expList[iExp]->getBuffer()); }
  }

  LogInfo << "Reserving event memory..." << std::endl;
  {
    GenericToolbox::TablePrinter t;
    t << "Sample" << GenericToolbox::TablePrinter::NextColumn
    << "# of events" << GenericToolbox::TablePrinter::NextColumn
    << "Memory" << GenericToolbox::TablePrinter::NextLine;

    size_t nTotal{0};
    size_t reservedBytes{0};

    _cache_.sampleIndexOffsetList.resize(_cache_.samplesToFillList.size());
    _cache_.sampleEventListPtrToFill.resize(_cache_.samplesToFillList.size());
    for( size_t iSample = 0 ; iSample < _cache_.sampleNbOfEvents.size() ; iSample++ ){
      _cache_.sampleEventListPtrToFill[iSample] = &_cache_.samplesToFillList[iSample]->getEventList();
      _cache_.sampleIndexOffsetList[iSample] = _cache_.sampleEventListPtrToFill[iSample]->size();
      _cache_.samplesToFillList[iSample]->reserveEventMemory(
          _owner_->getDataSetIndex(), _cache_.sampleNbOfEvents[iSample], eventPlaceholder, true
      );

      nTotal += _cache_.sampleNbOfEvents[iSample];
      const auto bytes = _cache_.sampleNbOfEvents[iSample] != 0
          ? _cache_.sampleEventListPtrToFill[iSample]->back().getSize() * _cache_.sampleNbOfEvents[iSample] : 0;
      reservedBytes += bytes;

      t << _cache_.samplesToFillList[iSample]->getName() << GenericToolbox::TablePrinter::NextColumn
      << _cache_.sampleNbOfEvents[iSample] << GenericToolbox::TablePrinter::NextColumn
      << GenericToolbox::parseSizeUnits(static_cast<double>(bytes))
      << GenericToolbox::TablePrinter::NextLine;
    }
    t.addSeparatorLine();
    t << "Total" << GenericToolbox::TablePrinter::NextColumn
      << nTotal << GenericToolbox::TablePrinter::NextColumn
      << GenericToolbox::parseSizeUnits(static_cast<double>(reservedBytes))
      << GenericToolbox::TablePrinter::NextLine;

    t.printTable();
  }


  size_t nTotalSlots{0};
  for( auto& dialCollection : _cache_.dialCollectionsRefList ){
    LogScopeIndent;

    // Branch dials grow on demand in storeEventDial, according to unique count.
    if (dialCollection->isEventByEvent() and not dialCollection->hasDialBranchData()) {
      // Only increase the size.  It's probably zero before
      // starting, but add the original size... just in case.
      dialCollection->getDialInterfaceList().resize(
          dialCollection->getDialInterfaceList().size()
          + _cache_.totalNbEvents
      );
      nTotalSlots += _cache_.totalNbEvents;
    }
  }

  if( nTotalSlots != 0 ) {
    LogInfo << "Created "  << nTotalSlots << " slots (" << _cache_.totalNbEvents << " per set) for event-by-event dials:" << std::endl;
  }

  // Only the event slots must stay at stable addresses while workers fill them.
  // Dial lists are allocated after selection, with their actual number of dials.
  _cache_.propagatorPtr->getEventDialCache().allocateCacheEntries(_cache_.totalNbEvents, 0);
}
class DataDispenser::BinningLookup{
public:
  void bind(const Binning& bins_, const std::vector<std::string>& variableNames_){
    _bins_ = bindBinningVariables(bins_, variableNames_);
    if( _bins_.size() < 2 ){ return; }

    for( const auto& bin : _bins_ ){
      if( not bin.hasHalfOpenRanges() ){ return; }
      for( const auto& edge : bin.getEdgesList() ){
        if( edge.varIndexCache < 0 ){ return; }
      }
    }

    // Distinct projections on a grid axis must be disjoint.
    // Repeated projections share an interval and preserve the original bin order.
    size_t smallestMaxSliceSize = _bins_.size();
    std::vector<Axis> gridAxes;
    std::vector<size_t> cellByBin(_bins_.size());
    size_t cellCount{1};
    // Bound the memory used by a sparse grid. More sparse layouts use one axis.
    const size_t maxCells = _bins_.size() * 8;
    for( const auto& edge : _bins_.front().getEdgesList() ){
      std::map<std::pair<double, double>, std::vector<int>> slices;
      for( size_t position = 0; position < _bins_.size(); ++position ){
        const auto* axisEdge = _bins_[position].getVarEdgesPtr(edge.varName);
        if( axisEdge == nullptr or std::isnan(axisEdge->min) or std::isnan(axisEdge->max)
            or axisEdge->min > axisEdge->max ){
          slices.clear();
          break;
        }
        slices[{axisEdge->min, axisEdge->max}].emplace_back(position);
      }

      Axis axis;
      axis.variableIndex = edge.varIndexCache;
      size_t maxSliceSize{0};
      for( const auto& [bounds, positions] : slices ){
        const auto [low, high] = bounds;
        if( not axis.intervals.empty() ){
          const auto& previous = axis.intervals.back();
          // A zero-width interval includes its single point.
          if( previous.high > low or previous.low == low ){ break; }
        }
        maxSliceSize = std::max(maxSliceSize, positions.size());
        axis.intervals.push_back({low, high});
      }
      if( axis.intervals.empty() or axis.intervals.size() != slices.size() ){
        cellCount = 0;
        continue;
      }

      axis.prepareUniformLookup();
      // Flatten the tuple of interval indices into a single grid cell index.
      if( cellCount > maxCells / slices.size() ){ cellCount = 0; }
      if( cellCount != 0 ){
        size_t intervalIndex{0};
        for( const auto& [bounds, positions] : slices ){
          for( const int position : positions ){
            cellByBin[position] = cellByBin[position] * slices.size() + intervalIndex;
          }
          ++intervalIndex;
        }
        cellCount *= slices.size();
        gridAxes.emplace_back(axis);
      }

      if( maxSliceSize < smallestMaxSliceSize ){
        smallestMaxSliceSize = maxSliceSize;
        _sliceAxis_ = std::move(axis);
        _binsBySlice_.clear();
        for( auto& [bounds, positions] : slices ){
          _binsBySlice_.emplace_back(std::move(positions));
        }
      }
    }

    if( cellCount < _bins_.size() ){ return; }
    std::vector<int> binsByCell(cellCount, -1);
    for( size_t position = 0; position < _bins_.size(); ++position ){
      auto& slot = binsByCell[cellByBin[position]];
      if( slot != -1 ){ return; }
      slot = position;
    }
    _gridAxes_ = std::move(gridAxes);
    _binsByCell_ = std::move(binsByCell);
    _sliceAxis_ = {};
    _binsBySlice_.clear();
  }

  [[nodiscard]] bool empty() const{ return _bins_.empty(); }
  [[nodiscard]] bool usesGrid() const{ return not _binsByCell_.empty(); }
  [[nodiscard]] bool isIndexed() const{ return usesGrid() or not _binsBySlice_.empty(); }

  [[nodiscard]] int findBinIndex(const VariableCollection& variables_) const{
    if( usesGrid() ){
      size_t cell{0};
      for( const auto& axis : _gridAxes_ ){
        const double value = variables_.getVarList()[axis.variableIndex].getVarAsDouble();
        if( std::isnan(value) ){ return variables_.findBinIndex(_bins_); }
        const int interval = axis.findInterval(value);
        if( interval < 0 ){ return -1; }
        cell = cell * axis.intervals.size() + interval;
      }
      return _binsByCell_[cell];
    }

    if( not isIndexed() ){ return variables_.findBinIndex(_bins_); }
    const double value = variables_.getVarList()[_sliceAxis_.variableIndex].getVarAsDouble();
    if( std::isnan(value) ){ return variables_.findBinIndex(_bins_); }
    const int slice = _sliceAxis_.findInterval(value);
    if( slice < 0 ){ return -1; }
    for( const int position : _binsBySlice_[slice] ){
      if( variables_.isInBin(_bins_[position]) ){ return position; }
    }
    return -1;
  }

private:
  struct Interval{
    double low;
    double high;

    [[nodiscard]] bool contains(double value_) const{
      return low == high ? value_ == low : low <= value_ and value_ < high;
    }
  };

  struct Axis{
    int variableIndex{-1};
    double inverseWidth{0.};
    std::vector<Interval> intervals;

    void prepareUniformLookup(){
      if( intervals.size() < 2 ){ return; }
      const double width = (intervals.back().high - intervals.front().low) / intervals.size();
      if( width <= 0. or not std::isfinite(width) or not std::isfinite(1. / width) ){ return; }
      for( size_t i = 0; i < intervals.size(); ++i ){
        const auto& interval = intervals[i];
        if( interval.low == interval.high or (i != 0 and intervals[i-1].high != interval.low)
            or std::abs((interval.low - intervals.front().low) / width - i) > 0.125 ){ return; }
      }
      inverseWidth = 1. / width;
    }

    [[nodiscard]] int findInterval(double value_) const{
      if( intervals.size() == 1 ){ return intervals.front().contains(value_) ? 0 : -1; }
      if( inverseWidth != 0. ){
        const double estimate = (value_ - intervals.front().low) * inverseWidth;
        if( estimate >= 0. and estimate < intervals.size() ){
          const auto i = static_cast<size_t>(estimate);
          // Check the actual bounds, including when rounding crosses a bin edge.
          if( intervals[i].contains(value_) ){ return i; }
        }
      }
      auto interval = std::upper_bound(intervals.begin(), intervals.end(), value_,
                                       [](double value_, const Interval& candidate_){ return value_ < candidate_.low; });
      if( interval == intervals.begin() ){ return -1; }
      --interval;
      return interval->contains(value_) ? int(std::distance(intervals.begin(), interval)) : -1;
    }
  };

  Binning _bins_;
  Axis _sliceAxis_;
  std::vector<std::vector<int>> _binsBySlice_;
  std::vector<Axis> _gridAxes_;
  std::vector<int> _binsByCell_;
};

void DataDispenser::readAndFill(){
  LogInfo << "Reading dataset and loading..." << std::endl;
  this->_unbinnedEvents_.setValue(0);

  if( not _parameters_.nominalWeightFormulaStr.empty() ){
    LogInfo << "Nominal weight: \"" << _parameters_.nominalWeightFormulaStr << "\"" << std::endl;
  }
  if( not _parameters_.dialIndexFormula.empty() ){
    LogInfo << "Dial index for TClonesArray: \"" << _parameters_.dialIndexFormula << "\"" << std::endl;
  }

  LogInfo << "Loading and indexing..." << std::endl;
  const auto& manager = _cache_.propagatorPtr->getBinningManager();
  std::vector<BinningLookup> binnings(manager.size());
  auto bind = [&](BinningId id_){
    auto& bins = binnings.at(id_);
    if( bins.empty() ){
      bins.bind(manager.getBinning(id_), _cache_.varsRequestedForIndexing);
    }
  };
  for( const auto* sample : _cache_.samplesToFillList ){ bind(sample->getHistogram().getBinningId()); }
  for( auto* dial : _cache_.dialCollectionsRefList ){
    if( not dial->getDialInterfaceList().empty() ){ bind(dial->getBinningId()); }
  }
  const auto nonEmpty = std::count_if(binnings.begin(), binnings.end(),
                                      [](const auto& binning_){ return not binning_.empty(); });
  const auto indexed = std::count_if(binnings.begin(), binnings.end(),
                                     [](const auto& binning_){ return binning_.isIndexed(); });
  const auto grids = std::count_if(binnings.begin(), binnings.end(),
                                   [](const auto& binning_){ return binning_.usesGrid(); });
  LogInfo << "Loading with " << nonEmpty << " distinct non-empty binnings ("
          << grids << " direct grids, " << indexed - grids << " indexed by one axis)" << std::endl;
  if(not _owner_->isDevSingleThreadEventLoaderAndIndexer() and getNbParallelCpu() > 1 ){
    threadSharedDataList.resize(getNbParallelCpu() );
    ROOT::EnableThreadSafety(); // EXTREMELY IMPORTANT
    GenericToolbox::ParallelWorker threadPool;
    threadPool.setNThreads( getNbParallelCpu() );
    threadPool.addJob(__METHOD_NAME__, [&](int iThread_){ this->runEventFillThreads(iThread_, binnings); });
    threadPool.runJob(__METHOD_NAME__);
    threadPool.removeJob(__METHOD_NAME__);
  }
  else{
    threadSharedDataList.resize(1);
    this->runEventFillThreads(-1, binnings); // for better debug breakdown
  }

  // All reader and event-filler threads have joined. The events and dials now
  // own their data, so the ROOT readers are no longer needed for propagation.
  LogInfo << "Releasing ROOT readers and loading buffers..." << std::endl;
  for( auto& threadSharedData : threadSharedDataList ){
    if( threadSharedData.treeChain == nullptr ){ continue; }
    // Disconnect ROOT while TreeBuffer's branch storage and notifier are alive.
    // ResetBranchAddresses also disconnects the friend trees.
    threadSharedData.treeChain->SetNotify(nullptr);
    threadSharedData.treeChain->ResetBranchAddresses();
  }
  // TreeBuffer/formulas are destroyed before their TChain (member order in
  // ThreadSharedData), which also releases the owned friend chains and files.
  std::vector<ThreadSharedData>{}.swap(threadSharedDataList);

  LogInfo << "Shrinking lists..." << std::endl;
  for( size_t iSample = 0 ; iSample < _cache_.samplesToFillList.size() ; iSample++ ){
    _cache_.samplesToFillList[iSample]->shrinkEventList( _cache_.sampleIndexOffsetList[iSample] );
  }

}
void DataDispenser::loadFromHistContent(){
  LogNotice << "Creating dummy PhysicsEvent entries for loading hist content" << std::endl;

  // non-trivial as we need to propagate systematics. Need to merge with the original data loader, but not straight forward?
  LogExitIf( _parameters_.useReweightEngine, "Hist loader not implemented for MC containers" );

  // counting events
  _cache_.sampleNbOfEvents.resize(_cache_.samplesToFillList.size());
  _cache_.sampleIndexOffsetList.resize(_cache_.samplesToFillList.size());
  _cache_.sampleEventListPtrToFill.resize(_cache_.samplesToFillList.size());

  Event eventPlaceholder;
  eventPlaceholder.getIndices().dataset = (_owner_->getDataSetIndex());
  eventPlaceholder.getWeights().current = (0); // default.

  // claiming event memory
  for( size_t iSample = 0 ; iSample < _cache_.samplesToFillList.size() ; iSample++ ){

    std::vector<std::string> varNameList;
    for( auto& binContext : _cache_.samplesToFillList[iSample]->getHistogram().getBinContextList() ){
      GenericToolbox::mergeInVector(varNameList, binContext.getBin().buildVariableNameList(), false);
    }
    _cache_.propagatorPtr->getSampleSet().getEventVariableNameList() = varNameList;

    eventPlaceholder.getVariables().setVarNameList(
      _cache_.propagatorPtr->getSampleSet().getEventVariableNameList()
    );

    // one event per bin
    _cache_.sampleNbOfEvents[iSample] = _cache_.samplesToFillList[iSample]->getHistogram().getNbBins();

    _cache_.sampleEventListPtrToFill[iSample] = &_cache_.samplesToFillList[iSample]->getEventList();
    _cache_.sampleIndexOffsetList[iSample] = _cache_.sampleEventListPtrToFill[iSample]->size();
    _cache_.samplesToFillList[iSample]->reserveEventMemory( _owner_->getDataSetIndex(), _cache_.sampleNbOfEvents[iSample], eventPlaceholder );

    // indexing according to the binning
    for( size_t iEvent=_cache_.sampleIndexOffsetList[iSample] ; iEvent < _cache_.samplesToFillList[iSample]->getEventList().size() ; iEvent++ ){
      _cache_.samplesToFillList[iSample]->getEventList()[iEvent].getIndices().bin = int( iEvent );
    }
  }

  LogInfo << "Reading external hist files..." << std::endl;

  // read hist content from file
  LogInfo << "Opening: " << _parameters_.fromHistContent.rootFilePath << std::endl;
  auto* fHist = GenericToolbox::openExistingTFile(_parameters_.fromHistContent.rootFilePath);

  for( auto& sample : _cache_.samplesToFillList ){
    _cache_.propagatorPtr->getEventDialCache().allocateCacheEntries(sample->getHistogram().getNbBins(), 0);
  }

  for( auto& sample : _cache_.samplesToFillList ){
    LogScopeIndent;

    auto* sampleHistDef = _parameters_.fromHistContent.getSampleHistPtr(sample->getName());
    LogContinueIf(sampleHistDef== nullptr, "Could not find sample histogram: " << sample->getName());

    LogInfo << "Filling sample \"" << sample->getName() << "\" using hist with name: " << sampleHistDef->hist << std::endl;

    auto* histObj = fHist->Get( sampleHistDef->hist.c_str() );
    LogExitIf( histObj == nullptr, "Could not find TObject \"" << sampleHistDef->hist << "\" within " << fHist->GetPath() );

    if( sample->getHistogram().isBinningResponseEnabled() ){
      // Imported bin contents already define the data histogram. Dummy events
      // retain their assigned bin; they must not undergo another binning response.
      LogInfo << "Disabling binning response for sample \"" << sample->getName()
              << "\" loaded from histogram content." << std::endl;
      sample->getHistogram().configureBinningResponse(ConfigReader(JsonType{{"isEnabled", false}}));
    }

    if( histObj->InheritsFrom("THnD") ){
      auto* hist = (THnD*) histObj;
      int nBins = 1;
      for( int iDim = 0 ; iDim < hist->GetNdimensions() ; iDim++ ){
        nBins *= hist->GetAxis(iDim)->GetNbins();
      }

      LogWarningIf( nBins != sample->getHistogram().getNbBins() )
          << "Mismatching bin number for " << sample->getName() << ":" << std::endl
          << GET_VAR_NAME_VALUE(nBins) << std::endl
          << GET_VAR_NAME_VALUE(sample->getHistogram().getNbBins()) << std::endl;

      for( int iBin = 0 ; iBin < sample->getHistogram().getNbBins() ; iBin++ ){
        auto target = sample->getHistogram().getBinContextList()[iBin].getBin().generateBinTarget( sampleHistDef->axisList );
        auto histBinIndex = hist->GetBin( target.data() ); // bad fetch..?

        sample->getEventList()[iBin].getIndices().sample = sample->getIndex();
        for( size_t iVar = 0 ; iVar < target.size() ; iVar++ ){
          sample->getEventList()[iBin].getVariables().fetchVariable(sampleHistDef->axisList[iVar]).set(target[iVar]);
        }
        sample->getEventList()[iBin].getWeights().base = (hist->GetBinContent(histBinIndex));
        sample->getEventList()[iBin].getWeights().resetCurrentWeight();

        // Every dummy event needs a cache entry, even without attached dials.
        auto* eventDialCacheEntry = _cache_.propagatorPtr->getEventDialCache().fetchNextCacheEntry();
        eventDialCacheEntry->event.sampleIndex = std::size_t(sample->getIndex());
        eventDialCacheEntry->event.eventIndex = _cache_.sampleIndexOffsetList[sample->getIndex()]++;
      }
    }
    else if(histObj->InheritsFrom("TH1D")){
      auto* hist = (TH1D*) histObj;
      int nBins = hist->GetNbinsX();
      LogWarningIf( nBins != sample->getHistogram().getNbBins() )
          << "Mismatching bin number for " << sample->getName() << ":" << std::endl
          << GET_VAR_NAME_VALUE(nBins) << std::endl
          << GET_VAR_NAME_VALUE(sample->getHistogram().getNbBins()) << std::endl;

      for( int iBin = 0 ; iBin < sample->getHistogram().getNbBins() ; iBin++ ){
        sample->getEventList()[iBin].getIndices().sample = sample->getIndex();
        sample->getEventList()[iBin].getWeights().base = (hist->GetBinContent(iBin+1));
        sample->getEventList()[iBin].getWeights().resetCurrentWeight();

        auto* eventDialCacheEntry = _cache_.propagatorPtr->getEventDialCache().fetchNextCacheEntry();
        auto sampleEventIndex = _cache_.sampleIndexOffsetList[sample->getIndex()]++;

        // Get the next free event in our buffer
        Event *eventPtr = &(*_cache_.sampleEventListPtrToFill[sample->getIndex()])[sampleEventIndex];

        // Now the event is ready. Let's index the dials:
        // there should always be a cache entry even if no dials are applied.
        // This cache is actually used to write MC events with dials in output tree
        eventDialCacheEntry->event.sampleIndex = std::size_t(sample->getIndex());
        eventDialCacheEntry->event.eventIndex = sampleEventIndex;
      }
    }

  }

  fHist->Close();
}

void DataDispenser::selectLoadThreadCount(){
  const int maxThreads = getNbParallelCpu();
  if( maxThreads <= 2 ){
    _nbThreadsForLoad_ = maxThreads;
    LogInfo << "Using " << maxThreads << " reader(s) for event selection and loading; skipping raw I/O probe"
            << " (at most two readers allowed)." << std::endl;
    return;
  }
  if( _owner_->isDevSingleThreadEventSelection() and _owner_->isDevSingleThreadEventLoaderAndIndexer() ){
    return;
  }

  // TODO: disable this test?
  return;

  // File metadata is sufficient for small inputs; do not read payload data just
  // to decide how to read it. Include enabled friends and count each file once.
  constexpr Long64_t probeSizeThreshold{500LL * 1000 * 1000}; // 500 MB
  std::set<std::string> filePaths;
  for( const auto& fileEntry : _cache_.inputFiles ){
    if( not fileEntry.isEnabled ){ continue; }
    filePaths.insert(resolveRootFileAndTreePath(fileEntry.path, _parameters_.globalTreePath).filePath);
    for( const auto& friendEntry : fileEntry.friendList ){
      if( not friendEntry.isEnabled ){ continue; }
      filePaths.insert(resolveRootFileAndTreePath(friendEntry.path, _parameters_.globalTreePath).filePath);
    }
  }

  struct InputFile{
    std::string path;
    Long64_t size;
  };
  std::vector<InputFile> inputFiles;
  std::set<std::pair<dev_t, ino_t>> fileIds;
  Long64_t totalBytes{0};
  for( const auto& filePath : filePaths ){
    struct stat fileInfo{};
    // Unknown sizes retain the configured limit rather than treating them as zero.
    if( ::stat(filePath.c_str(), &fileInfo) != 0 or not S_ISREG(fileInfo.st_mode) or fileInfo.st_size < 0 ){
      LogWarning << "Cannot determine input size for " << filePath
                 << "; keeping the configured loading thread limit." << std::endl;
      return;
    }
    // A friend may share a physical file with the main tree or another friend.
    if( not fileIds.emplace(fileInfo.st_dev, fileInfo.st_ino).second ){ continue; }
    if( fileInfo.st_size > std::numeric_limits<Long64_t>::max() - totalBytes ){ return; }
    totalBytes += fileInfo.st_size;
    if( fileInfo.st_size > 0 ){ inputFiles.push_back({filePath, fileInfo.st_size}); }
  }

  if( totalBytes < probeSizeThreshold ){
    _nbThreadsForLoad_ = 2;
    LogInfo << "Input files total " << totalBytes
            << " bytes (< 500 MB): using two readers for event selection and loading; skipping raw I/O probe."
            << std::endl;
    return;
  }

  // Keep at least two readers to overlap I/O with decompression and processing.
  std::vector<int> candidates;
  for( int nReaders = 2; nReaders <= std::min(4, maxThreads); ++nReaders ){
    candidates.push_back(nReaders);
  }
  // Above four readers, try 6, 8, 12, 16, 24, ... and the exact limit.
  for( Long64_t scale = 4; candidates.back() < maxThreads; scale *= 2 ){
    candidates.push_back(int(std::min(Long64_t(maxThreads), scale + scale / 2)));
    if( candidates.back() < maxThreads ){
      candidates.push_back(int(std::min(Long64_t(maxThreads), 2 * scale)));
    }
  }

  // Each candidate gets a separate part of every physical file, including
  // friends. Four rounds use 1 + 2 + 4 + 8 slots: no probe range is read twice.
  // This reduces warming by our own reads, but cannot bypass an existing OS cache.
  constexpr Long64_t initialProbeBytes{16LL * 1024 * 1024};
  constexpr int maxProbeAttempts{4};
  constexpr Long64_t slotsPerCandidate{(1LL << maxProbeAttempts) - 1};
  const Long64_t slots = slotsPerCandidate * Long64_t(candidates.size());
  const Long64_t baseBytes = std::min(initialProbeBytes, totalBytes / slots);
  LogInfo << "Benchmarking raw input I/O across " << inputFiles.size()
          << " physical files (main and enabled friends), " << totalBytes << " bytes." << std::endl;

  using Clock = std::chrono::steady_clock;
  const auto probeStart = Clock::now();
  std::vector<double> rates(candidates.size());
  try{
    for( int round = 0; round < maxProbeAttempts; ++round ){
      LogInfo << "Raw I/O probe attempt " << round + 1 << "/" << maxProbeAttempts << std::endl;
      const Long64_t roundSlots = 1LL << round;
      const Long64_t roundOffset = roundSlots - 1;
      const Long64_t targetBytes = baseBytes * roundSlots;
      double shortestSeconds = std::numeric_limits<double>::max();
      for( size_t iCandidate = 0; iCandidate < candidates.size(); ++iCandidate ){
        const int nReaders = candidates[iCandidate];
        const auto start = Clock::now();
        std::vector<std::future<Long64_t>> readers;
        // Open independent streams just like the independent TChains used by
        // the real loader. Every reader also reads its share of the friend files.
        for( int iReader = 0; iReader < nReaders; ++iReader ){
          readers.emplace_back(std::async(std::launch::async, [&, iReader]{
            std::vector<char> buffer(1024 * 1024);
            Long64_t bytesRead{0};
            for( const auto& file : inputFiles ){
              const Long64_t bytes = Long64_t(
                  static_cast<long double>(targetBytes) * file.size / totalBytes / nReaders
              );
              if( bytes == 0 ){ continue; }
              const long double slot = slotsPerCandidate * iCandidate + roundOffset
                                       + static_cast<long double>(roundSlots) * iReader / nReaders;
              const auto offset = static_cast<std::streamoff>(file.size * slot / slots);
              std::ifstream stream(file.path, std::ios::binary);
              stream.seekg(offset);
              Long64_t remaining = bytes;
              while( remaining > 0 ){
                const auto chunk = static_cast<std::streamsize>(
                    std::min(remaining, Long64_t(buffer.size()))
                );
                stream.read(buffer.data(), chunk);
                if( stream.gcount() != chunk ){
                  throw std::runtime_error("Raw I/O probe could not read " + file.path);
                }
                remaining -= chunk;
              }
              bytesRead += bytes;
            }
            return bytesRead;
          }));
        }
        Long64_t bytesRead{0};
        // Join every reader before propagating failures (all lambdas reference
        // the current candidate's locals).
        std::exception_ptr failure;
        for( auto& reader : readers ){
          try{ bytesRead += reader.get(); }
          catch(...){ if( not failure ){ failure = std::current_exception(); } }
        }
        if( failure ){ std::rethrow_exception(failure); }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        shortestSeconds = std::min(shortestSeconds, seconds);
        rates[iCandidate] = seconds > 0 ? double(bytesRead) / seconds : 0.;
        LogInfo << "Raw I/O probe: " << nReaders << " reader(s), " << bytesRead
                << " bytes in " << seconds << " s, " << rates[iCandidate] / 1.e6 << " MB/s." << std::endl;
      }
      // Repeat with equal, larger byte budgets for every candidate when reads
      // were too short. The total bytes are bounded, even on slow storage.
      if( shortestSeconds >= 0.2
          or std::chrono::duration<double>(Clock::now() - probeStart).count() >= 2. ){
        break;
      }
      if( round + 1 < maxProbeAttempts ){
        LogInfo << "Raw I/O probe measurements are shorter than 200 ms; data may be in the filesystem cache"
                << " (or storage may be very fast). Retrying in different file regions with a larger read volume."
                << std::endl;
      }
      else{
        LogInfo << "Raw I/O probe reached the maximum of " << maxProbeAttempts
                << " attempts; short measurements may still be influenced by the filesystem cache." << std::endl;
      }
    }
  }
  catch( const std::exception& error ){
    LogWarning << "Raw I/O probe failed: " << error.what()
               << "; keeping the configured loading thread limit." << std::endl;
    return;
  }

  const double threshold = 0.9;
  const double bestRate = *std::max_element(rates.begin(), rates.end());
  if( bestRate <= 0 ){ return; }
  for( size_t iCandidate = 0; iCandidate < candidates.size(); ++iCandidate ){
    if( rates[iCandidate] < threshold * bestRate ){ continue; }
    _nbThreadsForLoad_ = candidates[iCandidate];
    break;
  }
  LogInfo << "Raw I/O probe selected " << _nbThreadsForLoad_
          << " reader(s) for event selection and loading (at least " << threshold*100
          << "% of best measured throughput)." << std::endl;
}

void DataDispenser::checkFileDescriptorLimit() const{
#if defined(__unix__) || defined(__APPLE__)
  struct rlimit fileLimit{};
  if( getrlimit(RLIMIT_NOFILE, &fileLimit) != 0 or fileLimit.rlim_cur == RLIM_INFINITY ){ return; }

  size_t nbFilesPerReader{0};
  for( const auto& fileEntry : _cache_.inputFiles ){
    if( not fileEntry.isEnabled ){ continue; }
    std::set<std::string> files{resolveRootFileAndTreePath(fileEntry.path, _parameters_.globalTreePath).filePath};
    for( const auto& friendEntry : fileEntry.friendList ){
      if( not friendEntry.isEnabled ){ continue; }
      files.insert(resolveRootFileAndTreePath(friendEntry.path, _parameters_.globalTreePath).filePath);
    }
    nbFilesPerReader = std::max(nbFilesPerReader, files.size());
  }
  const int nbReaders = (
      _owner_->isDevSingleThreadEventSelection() and _owner_->isDevSingleThreadEventLoaderAndIndexer()
  ) ? 1 : getNbParallelCpu();
  const auto nbInputFiles = static_cast<rlim_t>(nbReaders) * nbFilesPerReader;

  rlim_t nbOpenFiles{0};
  if( auto* directory = opendir("/dev/fd") ){
    const int directoryFd = dirfd(directory);
    while( const auto* entry = readdir(directory) ){
      if( entry->d_name[0] < '0' or entry->d_name[0] > '9' ){ continue; }
      if( std::strtol(entry->d_name, nullptr, 10) != directoryFd ){ ++nbOpenFiles; }
    }
    closedir(directory);
  }
  else{
    // Some POSIX systems do not expose /dev/fd.
    for( rlim_t fd = 0; fd < fileLimit.rlim_cur; ++fd ){
      if( fcntl(static_cast<int>(fd), F_GETFD) != -1 ){ ++nbOpenFiles; }
    }
  }

  LogExitIf(
      nbOpenFiles >= fileLimit.rlim_cur or nbInputFiles > fileLimit.rlim_cur - nbOpenFiles,
      "Open-file limit is insufficient for dataset " << _owner_->getName()
      << ": " << nbReaders << " reader(s) x up to " << nbFilesPerReader << " distinct input files require "
      << nbInputFiles << " additional file descriptors; " << nbOpenFiles << " are already open, and the soft limit is "
      << fileLimit.rlim_cur << ". Friend trees in the same file share one file descriptor per reader. "
      << "Increase the open-file limit before launching GUNDAM (ulimit -n), or reduce nbMaxThreadsForLoad."
  );
#endif
}

int DataDispenser::getNbParallelCpu() const{
  int nThreads = GundamGlobals::getNbCpuThreads(_owner_->getNbMaxThreadsForLoad());
  return _nbThreadsForLoad_ > 0 ? std::min(nThreads, _nbThreadsForLoad_) : nThreads;
}
const std::string& DataDispenser::getVariableExpression(const std::string& variable_) const {
  return ::getVariableExpression(_cache_, _parameters_.variableDict, variable_);
}
std::shared_ptr<TChain> DataDispenser::openChain(bool verbose_) const{
  LogInfoIf(verbose_) << "Opening ROOT files containing events..." << std::endl;

  auto treeChain = std::make_shared<DatasetTreeChain>();
  for( const auto& fileEntry : _cache_.inputFiles ){
    if( not fileEntry.isEnabled ){ continue; }
    const auto source = resolveRootFileAndTreePath(fileEntry.path, _parameters_.globalTreePath);
    if( verbose_ ){
      LogScopeIndent;
      LogInfo << source.filePath << ":" << source.treePath << std::endl;
    }

    // Share metadata reads too: a file with many friend trees is opened once
    // for this entry, instead of once per friend. These files close before
    // the reader loads its first entry.
    std::map<std::string, std::unique_ptr<TFile>> files;
    auto fetchTree = [&](const RootFileAndTreePath& path_){
      auto& file = files[path_.filePath];
      if( file == nullptr ){
        TDirectory::TContext context;
        file.reset(TFile::Open(path_.filePath.c_str(), "READ"));
      }
      LogThrowIf(file == nullptr or file->IsZombie(), "Could not open input file " << path_.filePath);
      auto* tree = file->Get<TTree>(path_.treePath.c_str());
      LogThrowIf(tree == nullptr, "Missing input tree " << path_.treePath << " in " << path_.filePath);
      return tree;
    };
    const Long64_t sourceNbEntries = fetchTree(source)->GetEntries();
    std::vector<DatasetTreeChain::FriendTree> friends;
    for( const auto& friendEntry : fileEntry.friendList ){
      if( not friendEntry.isEnabled ){ continue; }
      const auto friendSource = resolveRootFileAndTreePath(friendEntry.path, _parameters_.globalTreePath);
      const Long64_t friendNbEntries = fetchTree(friendSource)->GetEntries();
      LogThrowIf(friendNbEntries != sourceNbEntries,
                 "Friend \"" << friendEntry.name << "\" in " << friendSource.filePath << " has " << friendNbEntries
                 << " entries, while its main tree in " << source.filePath << " has " << sourceNbEntries
                 << ". Friends must be entry-aligned.");
      friends.push_back({friendEntry.name, friendSource.filePath, friendSource.treePath});
    }
    const Long64_t nbEntries = _parameters_.fractionOfEntries == 1. ? sourceNbEntries
        : Long64_t(double(sourceNbEntries) * _parameters_.fractionOfEntries);
    treeChain->addFile(source.filePath, source.treePath, sourceNbEntries, std::move(friends), nbEntries);
  }
  if( treeChain->GetEntries() > 0 ){
    LogThrowIf(treeChain->LoadTree(0) < 0, "Could not load the first input tree and its friends.");
  }

  return treeChain;
}

void DataDispenser::eventSelectionFunction(int iThread_){

  int nThreads{getNbParallelCpu()};
  if( iThread_ == -1 ){ iThread_ = 0; nThreads = 1; }

  // Opening ROOT files and make a TChain
  auto treeChain{this->openChain()};

  // Create the memory buffer for the TChain
  GenericToolbox::TreeBuffer tb;
  tb.setTree( treeChain.get() );

  DataDispenserCache selectionCache;
  addVariablesRequestedByFormula(
      selectionCache,
      _parameters_.selectionCutFormulaStr,
      _parameters_.variableDict,
      _parameters_.variableDictTransform,
      false
  );
  for( auto* samplePtr : _cache_.samplesToFillList ){
    addVariablesRequestedByFormula(
        selectionCache,
        samplePtr->getSelectionCutsStr(),
        _parameters_.variableDict,
        _parameters_.variableDictTransform,
        false
    );
  }
  LogInfoIf(iThread_ == 0) << "Selection variable requests: "
                           << GenericToolbox::toString(filterDisplayedVariableNames(selectionCache, selectionCache.varsRequestedForIndexing), false)
                           << std::endl;

  Event eventSelectionBuffer;
  eventSelectionBuffer.getIndices().dataset = _owner_->getDataSetIndex();
  eventSelectionBuffer.getVariables().setVarNameList(selectionCache.varsRequestedForIndexing);

  std::vector<const GenericToolbox::TreeBuffer::ExpressionBuffer*> varIndexingList;
  varIndexingList.reserve(selectionCache.varsRequestedForIndexing.size());

  // global cut
  ThreadSharedData::VariableBuffer::RuntimeFormula selectionCutFormula;
  LogInfoIf(iThread_ == 0 and not _parameters_.selectionCutFormulaStr.empty()) << "Global selection cut: \"" << _parameters_.selectionCutFormulaStr << "\"" << std::endl;
  compileRuntimeFormula(
      selectionCutFormula,
      tb,
      _parameters_.selectionCutFormulaStr,
      selectionCache.varsRequestedForIndexing,
      selectionCache.eventFormulaTreeExpressionAliases
  );

  // sample cuts
  struct SampleCut{
    int sampleIndex{-1};
    ThreadSharedData::VariableBuffer::RuntimeFormula formula{};
  };
  std::vector<SampleCut> sampleCutList;
  sampleCutList.reserve( _cache_.samplesToFillList.size() );

  for( int iSample = 0; iSample < int(_cache_.samplesToFillList.size()) ; iSample++ ){
    auto* samplePtr = _cache_.samplesToFillList[iSample];
    sampleCutList.emplace_back();
    sampleCutList.back().sampleIndex = iSample;

    std::string selectionCut = samplePtr->getSelectionCutsStr();
    if( selectionCut.empty() ){ continue; }
    compileRuntimeFormula(
        sampleCutList.back().formula,
        tb,
        selectionCut,
        selectionCache.varsRequestedForIndexing,
        selectionCache.eventFormulaTreeExpressionAliases
    );
  }

  std::vector<ThreadSharedData::VariableBuffer::VariableDictBuffer> variableDictEvalList;
  variableDictEvalList.reserve(selectionCache.variableDictEvalList.size());
  for( const auto& variableDictEntry : selectionCache.variableDictEvalList ){
    variableDictEvalList.emplace_back();
    variableDictEvalList.back().name = variableDictEntry.name;
    variableDictEvalList.back().outputVarIndex = GenericToolbox::findElementIndex(
        variableDictEntry.name,
        selectionCache.varsRequestedForIndexing
    );
    LogExitIf(variableDictEvalList.back().outputVarIndex == -1, "Missing variableDict output variable: " << variableDictEntry.name);
    if( variableDictEntry.backend == DataDispenserCache::VariableDictEntry::LibraryTransform ){
      variableDictEvalList.back().isLibraryTransform = true;
      variableDictEvalList.back().transform = *variableDictEntry.transformPtr;
    }
    else{
      compileRuntimeFormula(
          variableDictEvalList.back().formula,
          tb,
          variableDictEntry.expr,
          selectionCache.varsRequestedForIndexing,
          selectionCache.eventFormulaTreeExpressionAliases
      );
    }
  }

  for( auto& var : selectionCache.varsRequestedForIndexing ){
    varIndexingList.emplace_back();
    if( isActiveVariableDictName(selectionCache, var) and not doesVariableDictEntryNeedTreeValue(getActiveVariableDictEntry(selectionCache, var)) ){
      ThreadSharedData::VariableBuffer::storeTempIndex(varIndexingList.back(), -1);
      continue;
    }
    ThreadSharedData::VariableBuffer::storeTempIndex(
        varIndexingList.back(),
        tb.addExpression(::getVariableExpression(selectionCache, _parameters_.variableDict, var))
    );
  }

  tb.initialize();

  unfoldRuntimeFormula(selectionCutFormula, tb.getExpressionBufferList());
  for( auto& sampleCut : sampleCutList ){ unfoldRuntimeFormula(sampleCut.formula, tb.getExpressionBufferList()); }
  for( auto& variableDictEntry : variableDictEvalList ){
    if( variableDictEntry.isLibraryTransform ){ continue; }
    unfoldRuntimeFormula(variableDictEntry.formula, tb.getExpressionBufferList());
  }
  for( auto& varInd : varIndexingList ){ ThreadSharedData::VariableBuffer::unfoldTempIndex(varInd, tb.getExpressionBufferList()); }

  GenericToolbox::VariableMonitor readSpeed("bytes");

  // Multi-thread index splitting
  Long64_t nEvents = treeChain->GetEntries();
  Long64_t iGlobal = 0;

  auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices( iThread_, nThreads, nEvents );

  // Load the branches
  treeChain->LoadTree( bounds.beginIndex );

  // for each event, which sample is active?
  std::string progressTitle = "Performing event selection on " + this->getTitle() + "...";
  std::stringstream ssProgressTitle;
  TFile *lastFilePtr{nullptr};

  auto& threadSelectionResults = _cache_.threadSelectionResults[iThread_];

  for ( Long64_t iEntry = bounds.beginIndex ; iEntry < bounds.endIndex ; iEntry++ ) {
    auto row = threadSelectionResults.entrySampleIndexList.emplace_back();
    if( iThread_ == 0 ){
      readSpeed.addQuantity(treeChain->GetEntry(iEntry)*nThreads);
      if (GenericToolbox::showProgressBar(iGlobal, nEvents)) {
        ssProgressTitle.str("");

        ssProgressTitle << LogInfo.getPrefixString() << "Read from disk: "
                        << GenericToolbox::padString(GenericToolbox::parseSizeUnits(readSpeed.getTotalAccumulated()), 8) << " ("
                        << GenericToolbox::padString(GenericToolbox::parseSizeUnits(readSpeed.evalTotalGrowthRate()), 8) << "/s)";

        int cpuPercent = int(GenericToolbox::getCpuUsageByProcess());
        ssProgressTitle << " / CPU efficiency: " << GenericToolbox::padString(std::to_string(cpuPercent/nThreads), 3,' ')
                        << "%" << std::endl;

        ssProgressTitle << LogInfo.getPrefixString() << progressTitle;
        GenericToolbox::displayProgressBar(iGlobal, nEvents, ssProgressTitle.str());
      }
      iGlobal += nThreads;
    }
    else{
      treeChain->GetEntry(iEntry);
    }
    tb.saveExpressions();

    for( size_t iVar = 0 ; iVar < varIndexingList.size() ; iVar++ ){
      if( varIndexingList[iVar] == nullptr ){ continue; }
      eventSelectionBuffer.getVariables().getVarList()[iVar].set(varIndexingList[iVar]->getBuffer());
    }
    evalVariableDict(eventSelectionBuffer, variableDictEvalList);

    if ( selectionCutFormula.isEnabled() ){
      if( selectionCutFormula.eval(eventSelectionBuffer) == 0 ){
        // skip it
        continue;
      }
    }

    bool sampleHasBeenFound{false};
    for( auto& sampleCut : sampleCutList ){

      if(  not sampleCut.formula.isEnabled()  // no cut?
           or sampleCut.formula.eval(eventSelectionBuffer) != 0 // pass cut?
          ){
        if( not _parameters_.allowMultipleSamplesPerEntry and sampleHasBeenFound ){
          LogError << "Entry #" << iEntry << "already has a sample." << std::endl;
          LogExit("Multi-sample event isn't enabled. By default, `allowMultipleSamplesPerEntry: false` by default.");
        }
        sampleHasBeenFound = true;
        row.emplace_back(sampleCut.sampleIndex);
        threadSelectionResults.sampleNbOfEvents[sampleCut.sampleIndex]++;
      }
      else{
        // don't pass cut?
//          LogTrace << "Event #" << treeChain->GetFileNumber() << ":" << treeChain->GetReadEntry()
//                   << " rejected as sample " << sampleCut.sampleIndex << " because of "
//                   << lCollection.getLeafFormList()[sampleCut.cutIndex].getSummary() << std::endl;
      }
    }

  } // iEvent

  if( iThread_ == 0 ){ GenericToolbox::displayProgressBar(nEvents, nEvents, ssProgressTitle.str()); }

}

void DataDispenser::runEventFillThreads(int iThread_, const std::vector<BinningLookup>& binnings_){

  int nThreads = getNbParallelCpu();
  if( iThread_ == -1 ){ iThread_ = 0; nThreads = 1; } // special mode

  // init shared data
  auto& threadSharedData = threadSharedDataList[iThread_];
  threadSharedData = ThreadSharedData(); // force reinitialization

  // open the TChain now
  threadSharedData.treeChain = this->openChain();
  threadSharedData.nbEntries = threadSharedData.treeChain->GetEntries();

  threadSharedData.treeBuffer.setTree(threadSharedData.treeChain.get());

  // nominal weight
  compileRuntimeFormula(
      threadSharedData.buffer.nominalWeightFormula,
      threadSharedData.treeBuffer,
      _parameters_.nominalWeightFormulaStr,
      _cache_.varsRequestedForIndexing,
      _cache_.eventFormulaTreeExpressionAliases
  );

  // dial array index
  compileRuntimeFormula(
      threadSharedData.buffer.dialIndexFormula,
      threadSharedData.treeBuffer,
      _parameters_.dialIndexFormula,
      _cache_.varsRequestedForIndexing,
      _cache_.eventFormulaTreeExpressionAliases
  );

  threadSharedData.buffer.dialApplyConditionFormulaList.resize(_cache_.dialCollectionsRefList.size());
  for( size_t iDialCollection = 0 ; iDialCollection < _cache_.dialCollectionsRefList.size() ; iDialCollection++ ){
    auto applyConditionFormulaStr = _cache_.dialCollectionsRefList[iDialCollection]->getApplyConditionStr();
    if( applyConditionFormulaStr.empty() ){ continue; }
    compileRuntimeFormula(
        threadSharedData.buffer.dialApplyConditionFormulaList[iDialCollection],
        threadSharedData.treeBuffer,
        applyConditionFormulaStr,
        _cache_.varsRequestedForIndexing,
        _cache_.eventFormulaTreeExpressionAliases
    );
  }

  threadSharedData.buffer.sampleWeightFormulaList.resize(_cache_.samplesToFillList.size());
  for( size_t iSample = 0 ; iSample < _cache_.samplesToFillList.size() ; iSample++ ){
    auto sampleWeightFormulaStr = _cache_.samplesToFillList[iSample]->getSampleWeightFormulaStr();
    if( sampleWeightFormulaStr.empty() ){ continue; }
    compileRuntimeFormula(
        threadSharedData.buffer.sampleWeightFormulaList[iSample],
        threadSharedData.treeBuffer,
        sampleWeightFormulaStr,
        _cache_.varsRequestedForIndexing,
        _cache_.eventFormulaTreeExpressionAliases
    );
  }

  threadSharedData.buffer.variableDictEvalList.reserve(_cache_.variableDictEvalList.size());
  for( const auto& variableDictEntry : _cache_.variableDictEvalList ){
    threadSharedData.buffer.variableDictEvalList.emplace_back();
    threadSharedData.buffer.variableDictEvalList.back().name = variableDictEntry.name;
    threadSharedData.buffer.variableDictEvalList.back().outputVarIndex = GenericToolbox::findElementIndex(
        variableDictEntry.name,
        _cache_.varsRequestedForIndexing
    );
    LogExitIf(threadSharedData.buffer.variableDictEvalList.back().outputVarIndex == -1, "Missing variableDict output variable: " << variableDictEntry.name);
    if( variableDictEntry.backend == DataDispenserCache::VariableDictEntry::LibraryTransform ){
      threadSharedData.buffer.variableDictEvalList.back().isLibraryTransform = true;
      threadSharedData.buffer.variableDictEvalList.back().transform = *variableDictEntry.transformPtr;
    }
    else{
      compileRuntimeFormula(
          threadSharedData.buffer.variableDictEvalList.back().formula,
          threadSharedData.treeBuffer,
          variableDictEntry.expr,
          _cache_.varsRequestedForIndexing,
          _cache_.eventFormulaTreeExpressionAliases
      );
    }
  }

  // variables definition
  for( auto& var : _cache_.varsRequestedForIndexing ){
    threadSharedData.buffer.varIndexingList.emplace_back();
    if( isActiveVariableDictName(_cache_, var) and not doesVariableDictEntryNeedTreeValue(getActiveVariableDictEntry(_cache_, var)) ){
      ThreadSharedData::VariableBuffer::storeTempIndex(threadSharedData.buffer.varIndexingList.back(), -1);
      continue;
    }
    ThreadSharedData::VariableBuffer::storeTempIndex(
      threadSharedData.buffer.varIndexingList.back(),
      threadSharedData.treeBuffer.addExpression(getVariableExpression(var))
    );
  }
  for( auto& var : _cache_.propagatorPtr->getSampleSet().getEventVariableNameList() ){
    threadSharedData.buffer.varStorageList.emplace_back();
    if( isActiveVariableDictName(_cache_, var) and not doesVariableDictEntryNeedTreeValue(getActiveVariableDictEntry(_cache_, var)) ){
      ThreadSharedData::VariableBuffer::storeTempIndex(threadSharedData.buffer.varStorageList.back(), -1);
      continue;
    }
    ThreadSharedData::VariableBuffer::storeTempIndex(
      threadSharedData.buffer.varStorageList.back(),
      threadSharedData.treeBuffer.addExpression(getVariableExpression(var))
    );
  }

  threadSharedData.treeBuffer.initialize();

  // grab ptr address now
  unfoldRuntimeFormula(threadSharedData.buffer.nominalWeightFormula, threadSharedData.treeBuffer.getExpressionBufferList());
  unfoldRuntimeFormula(threadSharedData.buffer.dialIndexFormula, threadSharedData.treeBuffer.getExpressionBufferList());
  for( auto& dialApplyCondition : threadSharedData.buffer.dialApplyConditionFormulaList ){ unfoldRuntimeFormula(dialApplyCondition, threadSharedData.treeBuffer.getExpressionBufferList()); }
  for( auto& sampleWeight : threadSharedData.buffer.sampleWeightFormulaList ){ unfoldRuntimeFormula(sampleWeight, threadSharedData.treeBuffer.getExpressionBufferList()); }
  for( auto& variableDictEntry : threadSharedData.buffer.variableDictEvalList ){
    if( variableDictEntry.isLibraryTransform ){ continue; }
    unfoldRuntimeFormula(variableDictEntry.formula, threadSharedData.treeBuffer.getExpressionBufferList());
  }
  for( auto& varInd: threadSharedData.buffer.varIndexingList ){ ThreadSharedData::VariableBuffer::unfoldTempIndex(varInd, threadSharedData.treeBuffer.getExpressionBufferList()); }
  for( auto& varSto: threadSharedData.buffer.varStorageList ){ ThreadSharedData::VariableBuffer::unfoldTempIndex(varSto, threadSharedData.treeBuffer.getExpressionBufferList()); }

  // event variable as weight
  if( not _parameters_.eventVariableAsWeight.empty() ){
    for( size_t iVar = 0 ; iVar < _cache_.varsRequestedForIndexing.size() ; iVar++ ){
      if( _cache_.varsRequestedForIndexing[iVar] == _parameters_.eventVariableAsWeight ) {
        threadSharedData.buffer.eventVarAsWeightIndex = int(iVar);
        break;
      }
    }

    LogExitIf(threadSharedData.buffer.eventVarAsWeightIndex == -1, "Could not find variable: " << _parameters_.eventVariableAsWeight);
  }

  // start event filler
  // create thread
  std::shared_ptr<std::future<void>> eventFillerThread{nullptr};
  eventFillerThread = std::make_shared<std::future<void>>(
      std::async( std::launch::async, [this, iThread_, &binnings_]{ this->loadEvent(iThread_, binnings_); } )
  );


  // start TChain reader
  auto bounds = GenericToolbox::ParallelWorker::getThreadBoundIndices( iThread_, nThreads, threadSharedData.nbEntries );

  // IO speed monitor
  GenericToolbox::VariableMonitor readSpeed("bytes");
  std::string progressTitle = "Loading and indexing...";
  std::stringstream ssProgressBar;

  // make sure we're ready to start the loop
  threadSharedData.isEventFillerReady.waitUntilEqual( true );

  // Load the first TTree / need to wait for the event filler to finish hooking branches
  threadSharedData.treeChain->LoadTree(bounds.beginIndex);

  for( Long64_t iEntry = bounds.beginIndex ; iEntry < bounds.endIndex ; iEntry++ ){

    // before load, check if it has a sample
    bool hasSample = not _cache_.entrySampleIndexList[iEntry].empty();
    if( not hasSample ){ continue; }

    Int_t nBytes{ threadSharedData.treeChain->GetEntry(iEntry) };
    threadSharedData.treeBuffer.saveExpressions();

    threadSharedData.isEntryBufferReady.setValue(true); // loaded! -> let the other thread get everything it needs

    if( iThread_ == 0 ){
      readSpeed.addQuantity(nBytes * nThreads);

      if( GenericToolbox::showProgressBar(iEntry*nThreads, threadSharedData.nbEntries) ){

        ssProgressBar.str("");

        ssProgressBar << LogInfo.getPrefixString() << "Reading from disk: "
                      << GenericToolbox::padString(GenericToolbox::parseSizeUnits(readSpeed.getTotalAccumulated()), 8) << " ("
                      << GenericToolbox::padString(GenericToolbox::parseSizeUnits(readSpeed.evalTotalGrowthRate()), 8) << "/s)";

        int cpuPercent = int(GenericToolbox::getCpuUsageByProcess());
        ssProgressBar << " / CPU efficiency: " << GenericToolbox::padString(std::to_string(cpuPercent/nThreads), 3,' ')
                      << "% / RAM: " << GundamUtils::getProcessMemoryUsageSummary() << std::endl;

        ssProgressBar << LogInfo.getPrefixString() << "Data size per entry: " << GenericToolbox::parseSizeUnits(readSpeed.getLastValue());
        ssProgressBar << " / Using " << nThreads << " threads" << std::endl;

        ssProgressBar << LogInfo.getPrefixString() << progressTitle;
        GenericToolbox::displayProgressBar(
            iEntry*nThreads,
            threadSharedData.nbEntries,
            ssProgressBar.str()
        );
      }
    }

    // make sure the event filler thread has received the signal for the last entry
    threadSharedData.isEntryBufferReady.waitUntilEqual( false );

    // make sure currentEntry don't get updated while it hasn't been read by the other thread
    threadSharedData.requestReadNextEntry.waitUntilEqualThenToggle( true );

    // was the event loader stopped?
    if( not threadSharedData.isEventFillerReady.getValue() ){ break; }

  }

  threadSharedData.isDoneReading.setValue( true ); // trigger the loop break
  threadSharedData.isEntryBufferReady.setValue(true ); // release

  // wait for the event filler threads to stop
  eventFillerThread->get();

  // printout last p-bar
  if( iThread_ == 0 ){
    GenericToolbox::displayProgressBar(
        threadSharedData.nbEntries,
        threadSharedData.nbEntries,
        ssProgressBar.str()
    );
  }

}
void DataDispenser::loadEvent(int iThread_, const std::vector<BinningLookup>& binnings_){

  // shared
  auto& threadSharedData = threadSharedDataList[iThread_];

  // local
  // Snapshot conditions while the reader still owns this entry's tree buffers.
  std::vector<bool> dialApplyConditionList(_cache_.dialCollectionsRefList.size(), true);
  Event eventIndexingBuffer;
  eventIndexingBuffer.getIndices().dataset = _owner_->getDataSetIndex();

  eventIndexingBuffer.getVariables().setVarNameList(_cache_.varsRequestedForIndexing);

  constexpr int binNotSearched{-2};
  // Cache positions in the full pavings, including bins with no active dial.
  std::vector<int> binPositions(binnings_.size(), binNotSearched);
  auto findBinPosition = [&](BinningId id_){
    auto& position = binPositions[id_];
    if( position == binNotSearched ){
      position = binnings_[id_].findBinIndex(eventIndexingBuffer.getVariables());
    }
    return position;
  };

  std::unordered_map<int, size_t> eventByEventDialBuffer{};
  eventByEventDialBuffer.reserve(_cache_.dialCollectionsRefList.size());

  // Bounded per-worker memoization. Never identify curves by their ROOT address:
  // GetEntry reuses the same object while replacing its points. Keep the exact
  // bytes of at most 64 finite, ordered knots, plus the already stored result.
  struct LastGraphInput{
    std::array<double, 64> x;
    std::array<double, 64> y;
    int size{-1};
    size_t interfaceIndex{size_t(-1)};
  };
  size_t graphInputCacheHits{0};
  std::vector<LastGraphInput> lastGraphInputs(_cache_.dialCollectionsRefList.size());
  auto loadDial = [&](const TObject* object_, size_t collectionSlot_) -> size_t {
    auto& collection = *_cache_.dialCollectionsRefList[collectionSlot_];
    auto& cached = lastGraphInputs[collectionSlot_];
    const auto* graph = object_ != nullptr and object_->IsA() == TGraph::Class()
        ? static_cast<const TGraph*>(object_) : nullptr;
    bool reusable = _parameters_.enableDialInputCache and collection.canReuseGraphInput()
        and graph != nullptr and graph->GetN() >= 0 and graph->GetN() <= int(cached.x.size());
    if( reusable ){
      for( int i = 0; i < graph->GetN(); ++i ){
        if( not std::isfinite(graph->GetX()[i]) or not std::isfinite(graph->GetY()[i])
            or (i != 0 and not (graph->GetX()[i] > graph->GetX()[i-1])) ){
          reusable = false;
          break;
        }
      }
    }
    if( reusable and cached.size == graph->GetN() ){
      const auto bytes = size_t(cached.size) * sizeof(double);
      if( bytes == 0 or (std::memcmp(cached.x.data(), graph->GetX(), bytes) == 0
                        and std::memcmp(cached.y.data(), graph->GetY(), bytes) == 0) ){
        ++graphInputCacheHits;
        return cached.interfaceIndex;
      }
    }
    auto dial = collection.makeDial(object_);
    size_t index{size_t(-1)};
    if( dial != nullptr ){
      // The collection validates the actual factory result through its typed
      // signature. Norm and Shift have no spline payload to inspect here.
      bool hasFiniteSignature{false};
      index = collection.storeEventDial(std::move(dial), reusable ? &hasFiniteSignature : nullptr);
      reusable = reusable and hasFiniteSignature;
    }
    if( reusable ){
      cached.size = graph->GetN();
      cached.interfaceIndex = index; // Also remember an identity response omitted by the factory.
      if( cached.size != 0 ){
        std::copy_n(graph->GetX(), cached.size, cached.x.begin());
        std::copy_n(graph->GetY(), cached.size, cached.y.begin());
      }
    }
    return index;
  };

  // Reuse one selection buffer per worker. Copying the selected range into
  // each cache entry avoids retaining capacity for every possible collection.
  std::vector<EventDialCache::DialIndexCacheEntry> selectedDialIndices;
  selectedDialIndices.reserve(_cache_.dialCollectionsRefList.size());

  if(iThread_ == 0){

    LogInfo << "Feeding event variables with:" << std::endl;
    GenericToolbox::TablePrinter table;

    table << "Variable" ;
    table << GenericToolbox::TablePrinter::NextColumn << "Expression";
    table << GenericToolbox::TablePrinter::NextLine;

    struct VarDisplay{
      std::string varName{};

      std::string leafName{};
      std::string leafTypeName{};

      std::string lineColor{};

      int priorityIndex{-1};
    };
    std::vector<VarDisplay> varDisplayList{};

    bool hasEventDials{false};

    varDisplayList.reserve( _cache_.varsRequestedForIndexing.size() );
    for( size_t iVar = 0 ; iVar < _cache_.varsRequestedForIndexing.size() ; iVar++ ){
      if( isGeneratedTreeExpressionAlias(_cache_, _cache_.varsRequestedForIndexing[iVar]) ){ continue; }
      varDisplayList.emplace_back();

      varDisplayList.back().varName = _cache_.varsRequestedForIndexing[iVar];

      if( threadSharedData.buffer.varIndexingList[iVar] != nullptr ){
        varDisplayList.back().leafName = threadSharedData.buffer.varIndexingList[iVar]->getExpression();
        varDisplayList.back().leafTypeName = GenericToolbox::findOriginalVariableType(threadSharedData.buffer.varIndexingList[iVar]->getBuffer());
      }
      else{
        auto* variableDictEntry = getActiveVariableDictEntry(_cache_, _cache_.varsRequestedForIndexing[iVar]);
        varDisplayList.back().leafName = getVariableDisplayExpression(variableDictEntry);
        varDisplayList.back().leafTypeName = "formula";
      }

      varDisplayList.back().priorityIndex = 999;
      if( threadSharedData.buffer.varIndexingList[iVar] != nullptr and varDisplayList.back().leafTypeName != "\xFF" ){
        varDisplayList.back().priorityIndex = int( threadSharedData.buffer.varIndexingList[iVar]->getBuffer().getStoredSize() );
      }

      // line color?
      if( GenericToolbox::doesElementIsInVector(_cache_.varsRequestedForIndexing[iVar], _cache_.propagatorPtr->getSampleSet().getEventVariableNameList())){
        varDisplayList.back().lineColor = GenericToolbox::ColorCodes::blueBackground;
      }
      else if( varDisplayList.back().leafTypeName == "\xFF" ){
        varDisplayList.back().leafTypeName = "p";
        hasEventDials = true;
        varDisplayList.back().lineColor =  GenericToolbox::ColorCodes::magentaBackground;
      }
    }

    // TArray dial branches are read on demand, outside the event variable buffers.
    std::set<std::string> displayedExpressions;
    for( const auto& varDisplay : varDisplayList ){
      displayedExpressions.emplace(varDisplay.leafName);
    }
    for( const auto* dialCollection : _cache_.dialCollectionsRefList ){
      for( const auto& branchName : {dialCollection->getDialParameterValuesBranch(), dialCollection->getDialResponsesBranch()} ){
        if( branchName.empty() or not displayedExpressions.emplace(branchName).second ){ continue; }
        varDisplayList.emplace_back();
        auto& varDisplay = varDisplayList.back();
        varDisplay.varName = branchName;
        varDisplay.leafName = branchName;
        varDisplay.leafTypeName = "p";
        varDisplay.priorityIndex = 999;
        varDisplay.lineColor = GenericToolbox::ColorCodes::magentaBackground;
        hasEventDials = true;
      }
    }

    GenericToolbox::sortVector( varDisplayList, [](const VarDisplay& a_, const VarDisplay& b_){
      if( a_.priorityIndex < b_.priorityIndex ){ return true; }
      if( a_.priorityIndex > b_.priorityIndex ){ return false; }
      if( a_.leafTypeName.size() < b_.leafTypeName.size() ){ return true; }
      if( a_.leafTypeName.size() > b_.leafTypeName.size() ){ return false; }
      if( a_.varName < b_.varName ){ return true; }
      return false;
    } );

    for( auto& varDisplay : varDisplayList ){
      table.setColorBuffer( varDisplay.lineColor );
      table << varDisplay.varName << GenericToolbox::TablePrinter::NextColumn;
      table << varDisplay.leafName << "/" << varDisplay.leafTypeName << GenericToolbox::TablePrinter::NextColumn;
    }

    table.printTable();

    // printing legend
    LogInfoIf(not _cache_.propagatorPtr->getSampleSet().getEventVariableNameList().empty()) << LOGGER_STR_COLOR_BLUE_BG    << "      " << LOGGER_STR_COLOR_RESET << " -> Variables stored in RAM" << std::endl;
    LogInfoIf(hasEventDials) << LOGGER_STR_COLOR_MAGENTA_BG << "      " << LOGGER_STR_COLOR_RESET << " -> Dials stored in RAM" << std::endl;

    if( _owner_->isDevSingleThreadEventLoaderAndIndexer() ){
      LogWarning << "Loading data in single thread (devSingleThreadEventLoaderAndIndexer option set to true)" << std::endl;
    }
  }


  // buffers
  size_t sampleEventIndex{};

  // make sure isEventFillerReady flag is true in this scope
  GenericToolbox::ScopedGuard g{
      [&]{ threadSharedData.isEventFillerReady.setValue( true ); },
      [&]{ threadSharedData.isEventFillerReady.setValue( false ); }
  };

  std::unordered_map<int, const TObject**> dialAddressMap;
  // std::vector<int> sampleIdxList;
  std::vector<int> sampleBinIdxList;
  std::vector<double> sampleWeightList;

  struct ArrayBranchBuffer{
    TBranch* branch{nullptr};
    TClass* arrayClass{nullptr};
  };
  std::unordered_map<std::string, ArrayBranchBuffer> arrayBranchBuffers;
  int arrayBranchTreeNumber{-1};

  // TArray does not inherit from TObject. Validate the ROOT class before casting.
  auto readArray = [&threadSharedData, &arrayBranchBuffers, &arrayBranchTreeNumber](const std::string& branchName_) -> const TArray* {
    // Friend lookup walks all trees. Resolve each branch once per input file,
    // while the reader is waiting for this filler to release the current entry.
    const int treeNumber = threadSharedData.treeChain->GetTreeNumber();
    if( arrayBranchTreeNumber != treeNumber ){
      arrayBranchBuffers.clear();
      arrayBranchTreeNumber = treeNumber;
    }
    auto& buffer = arrayBranchBuffers[branchName_];
    if( buffer.branch == nullptr ){
      buffer.branch = threadSharedData.treeChain->GetBranch(branchName_.c_str());
      LogThrowIf(buffer.branch == nullptr, "Missing dialBranchData branch: " << branchName_);
      EDataType dataType{kOther_t};
      buffer.branch->GetExpectedType(buffer.arrayClass, dataType);
      LogThrowIf(buffer.arrayClass == nullptr or not buffer.arrayClass->InheritsFrom(TArray::Class()),
                 "dialBranchData branch '" << branchName_ << "' must contain a TArray");
    }
    auto* branch = buffer.branch;
    auto* arrayClass = buffer.arrayClass;
    branch->SetStatus(true);
    if( branch->GetAddress() == nullptr ){ branch->SetAddress(nullptr); }
    // Read on demand. ROOT owns the object buffer.
    // The branch's tree provides the local entry, also after a TChain transition.
    LogThrowIf(branch->GetEntry(branch->GetTree()->GetReadEntry(), 1) < 0,
               "Could not read dialBranchData branch: " << branchName_);
    void* object{nullptr};
    if( auto* element = dynamic_cast<TBranchElement*>(branch) ){
      object = element->GetObject();
    }
    else if( auto* leaf = dynamic_cast<TLeafObject*>(branch->GetListOfLeaves()->At(0)) ){
      object = leaf->GetObject();
    }
    LogThrowIf(object == nullptr, "Null TArray in dialBranchData branch: " << branchName_);
    return static_cast<const TArray*>(arrayClass->DynamicCast(TArray::Class(), object));
  };

  while( true ){

    // VERY IMPORTANT
    eventByEventDialBuffer.clear();

    {
      // make sure we request a new entry and wait once we go for another loop
      GenericToolbox::ScopedGuard readerGuard{
        [&]{ threadSharedData.isEntryBufferReady.waitUntilEqual( true ); threadSharedData.isEntryBufferReady.setValue( false ); },
        [&]{
          // Publish failure before waking the reader. Otherwise it can request
          // another entry before the outer ready guard is destroyed, then wait
          // forever for a filler that has already thrown.
          if( std::uncaught_exceptions() > 0 ){
            threadSharedData.isEventFillerReady.setValue( false );
          }
          threadSharedData.requestReadNextEntry.setValue( true );
        }
      };

      // ***** from this point, the TChain reader is waiting *****

      // check if the reader has nothing else to do / end of the loop
      if( threadSharedData.isDoneReading.getValue() ){
        // Publish shutdown before releasing the reader's handshake.
        threadSharedData.isEventFillerReady.setValue(false);
        break;
      }

      // leafFormIndexingList is modified by the TChain reader
      for( size_t iVar = 0 ; iVar < threadSharedData.buffer.varIndexingList.size() ; iVar++ ){
        if( threadSharedData.buffer.varIndexingList[iVar] == nullptr ){ continue; }
        eventIndexingBuffer.getVariables().getVarList()[iVar].set(threadSharedData.buffer.varIndexingList[iVar]->getBuffer());
      }

      evalVariableDict(eventIndexingBuffer, threadSharedData.buffer.variableDictEvalList);

      // Default behavior for empty or omitted weight formulas must be neutral.
      eventIndexingBuffer.getWeights().base = 1;

      // nominalWeightTreeFormula is attached to the TChain
      if( threadSharedData.buffer.nominalWeightFormula.isEnabled() ){
        eventIndexingBuffer.getWeights().base = threadSharedData.buffer.nominalWeightFormula.eval(eventIndexingBuffer);
      }

      // additional weight with an event variable
      if( threadSharedData.buffer.eventVarAsWeightIndex != -1 ){
        eventIndexingBuffer.getWeights().base *= eventIndexingBuffer.getVariables().getVarList()[threadSharedData.buffer.eventVarAsWeightIndex].getVarAsDouble();
      }

      // skip this event if 0
      if( eventIndexingBuffer.getWeights().base == 0 ){ continue; }
      // no negative weights -> error
      if( eventIndexingBuffer.getWeights().base  < 0 ){
        LogError << "Negative nominal weight:" << std::endl;
        LogError << "Event buffer is: " << eventIndexingBuffer.getSummary() << std::endl;
        LogExit("Negative nominal weight");
      }

      // grab data from TChain
      eventIndexingBuffer.getIndices().entry     = threadSharedData.treeChain->GetReadEntry();
      eventIndexingBuffer.getIndices().treeFile      = threadSharedData.treeChain->GetTreeNumber();
      eventIndexingBuffer.getIndices().treeEntry = threadSharedData.treeChain->GetTree()->GetReadEntry();

      // get sample index / all -1 samples have been ruled out by the chain reader
      const auto& sampleIdxList = _cache_.entrySampleIndexList[eventIndexingBuffer.getIndices().entry];
      std::fill(binPositions.begin(), binPositions.end(), binNotSearched);
      sampleBinIdxList.clear(); sampleBinIdxList.reserve(sampleIdxList.size());
      sampleWeightList.clear(); sampleWeightList.reserve(sampleIdxList.size());


      bool hasSampleToFill{false};
      for( auto& sampleIdx : sampleIdxList ) {
        Sample& eventSample{*_cache_.samplesToFillList[sampleIdx]};
        // look for the bin index
        const int position = findBinPosition(eventSample.getHistogram().getBinningId());
        eventIndexingBuffer.getIndices().bin = position == -1 ? -1
            : eventSample.getHistogram().getBinContextList()[position].getBin().getIndex();
        sampleBinIdxList.emplace_back(eventIndexingBuffer.getIndices().bin);

        // No bin found -> warning
        if( sampleBinIdxList.back() == -1 and not (eventSample.isUseDynamicBinning() or eventSample.getHistogram().isBinningResponseEnabled()) ){
          const int unbinnedEventThrottle = 5;
          if( this->_unbinnedEvents_++ < unbinnedEventThrottle ){

            // grab relevant variables
            auto varNames = LoaderUtils::getRelevantVarNames(eventSample.getHistogram().getBinContextList());

            LogWarning <<  "Selected event not in a likelihood histogram bin: " << std::endl;
            LogScopeIndent;
            LogWarning << eventIndexingBuffer.getSummary(false) << std::endl;
            LogWarning << "Variables used in binning{ ";
            for( auto& varName : varNames ) {
              LogWarning << varName << ": " << eventIndexingBuffer.getVariables().fetchVariable(varName).getVarAsDouble() << ", ";
            }
            LogWarning << "}" << std::endl;


            if ( this->_unbinnedEvents_.getValue() == unbinnedEventThrottle ) {
              LogWarning <<  "Further unbinned event warnings will be skipped."
                       << std::endl;
            }
          }
        }

        sampleWeightList.emplace_back(1);
        if( threadSharedData.buffer.sampleWeightFormulaList[sampleIdx].isEnabled() ){
          double sampleWeight = threadSharedData.buffer.sampleWeightFormulaList[sampleIdx].eval(eventIndexingBuffer);
          if( sampleWeight < 0 ) {
            LogError << "Negative sampleWeight:" << sampleWeight << std::endl;
            LogError << "sampleWeight buffer is: " << eventIndexingBuffer.getSummary() << std::endl;
            LogExit("Negative sampleWeight");
          }
          sampleWeightList.back() *= sampleWeight;
        }

        hasSampleToFill = hasSampleToFill or (
            (sampleBinIdxList.back() != -1 or eventSample.isUseDynamicBinning() or eventSample.getHistogram().isBinningResponseEnabled())
            and sampleWeightList.back() != 0 );
      }

      if( not hasSampleToFill ){ continue; }

      // now we are sure the entry should be read till the end

      // dialIndexTreeFormula is modified by the TChain reader
      int dialCloneArrayIndex{0};
      if( threadSharedData.buffer.dialIndexFormula.isEnabled() ){
        dialCloneArrayIndex = static_cast<int>(threadSharedData.buffer.dialIndexFormula.eval(eventIndexingBuffer));
      }

      for( size_t iCollection = 0 ; iCollection < dialApplyConditionList.size() ; ++iCollection ){
        auto& condition = threadSharedData.buffer.dialApplyConditionFormulaList[iCollection];
        dialApplyConditionList[iCollection] = not condition.isEnabled() or condition.eval(eventIndexingBuffer) != 0;
      }

      // only load event-by-event dials, binned dials etc. will be processed later
      for( size_t iDialCollection = 0 ; iDialCollection < _cache_.dialCollectionsRefList.size() ; iDialCollection++ ){
        auto *dialCollectionRef = _cache_.dialCollectionsRefList[iDialCollection];

        // if not event-by-event dial -> leave
        if( not dialCollectionRef->hasDialBranchData() ){ continue; }

        if( not dialApplyConditionList[iDialCollection] ){ continue; }

        if( not dialCollectionRef->getDialParameterValuesBranch().empty() ){
          const auto* parameterValues = readArray(dialCollectionRef->getDialParameterValuesBranch());
          const auto* responses = readArray(dialCollectionRef->getDialResponsesBranch());
          LogThrowIf(parameterValues->GetSize() != responses->GetSize(),
                     "dialBranchData array size mismatch for " << dialCollectionRef->getTitle()
                     << ": " << parameterValues->GetSize() << " parameter values, "
                     << responses->GetSize() << " responses");
          TGraph graph(parameterValues->GetSize());
          for( int iPoint = 0; iPoint < parameterValues->GetSize(); ++iPoint ){
            graph.SetPoint(iPoint, parameterValues->GetAt(iPoint), responses->GetAt(iPoint));
          }
          const auto index = loadDial(&graph, iDialCollection);
          if( index != size_t(-1) ){ eventByEventDialBuffer[dialCollectionRef->getIndex()] = index; }
          continue;
        }

        // grab as a general TObject, then let the factory figure out what to do with it
        if( dialAddressMap.find(dialCollectionRef->getIndex()) == dialAddressMap.end() ){
          auto* dialExpression = threadSharedData.treeBuffer.getExpressionBuffer( dialCollectionRef->getDialLeafName() );
          LogThrowIf( dialExpression == nullptr );
          dialAddressMap[dialCollectionRef->getIndex()] = (const TObject**) dialExpression->getBuffer().getPlaceHolderPtr()->getVariableAddress();
        }

        const TObject* dialObjectPtr = *dialAddressMap[dialCollectionRef->getIndex()];

        // Extra-step for selecting the right dial with TClonesArray
        if( not strcmp(dialObjectPtr->ClassName(), "TClonesArray")){
          dialObjectPtr = ((const TClonesArray *) dialObjectPtr)->At(dialCloneArrayIndex);
        }

        const auto index = loadDial(dialObjectPtr, iDialCollection);
        if( index != size_t(-1) ){ eventByEventDialBuffer[dialCollectionRef->getIndex()] = index; }
      }

    }

    // ***** from this point, the TChain reader is released *****

    const auto& sampleIdxList = _cache_.entrySampleIndexList[eventIndexingBuffer.getIndices().entry];
    for( int iSample = 0 ; iSample < int(sampleIdxList.size()) ; iSample++ ){
      if( sampleWeightList[iSample] == 0. ){ continue; }
      if( sampleBinIdxList[iSample] == -1
          and not (_cache_.samplesToFillList[sampleIdxList[iSample]]->isUseDynamicBinning()
                  or _cache_.samplesToFillList[sampleIdxList[iSample]]->getHistogram().isBinningResponseEnabled()) ){ continue; }

      // update for this specific sample
      eventIndexingBuffer.getIndices().sample = _cache_.samplesToFillList[sampleIdxList[iSample]]->getIndex();
      eventIndexingBuffer.getIndices().bin = sampleBinIdxList[iSample];
      eventIndexingBuffer.getIndices().additiveResponseBin =
          _cache_.propagatorPtr->getAdditiveResponse().findResponseBin(eventIndexingBuffer);
      eventIndexingBuffer.getWeights().base *= sampleWeightList[iSample];

      // Let's claim an index. Indices are shared among threads
      EventDialCache::IndexedCacheEntry *eventDialCacheEntry{nullptr};
      {
        std::unique_lock<std::mutex> lock(_mutex_);
        eventDialCacheEntry = _cache_.propagatorPtr->getEventDialCache().fetchNextCacheEntry();
        sampleEventIndex = _cache_.sampleIndexOffsetList[sampleIdxList[iSample]]++;
      }

      // Get the next free event in our buffer
      Event *eventPtr = &(*_cache_.sampleEventListPtrToFill[sampleIdxList[iSample]])[sampleEventIndex];

      // copy from the event indexing buffer
      LoaderUtils::copyData(eventIndexingBuffer, *eventPtr);

      // Now the event is ready. Let's index the dials:
      // there should always be a cache entry even if no dials are applied.
      // This cache is actually used to write MC events with dials in output tree
      eventDialCacheEntry->event.sampleIndex = std::size_t(eventIndexingBuffer.getIndices().sample);
      eventDialCacheEntry->event.eventIndex = sampleEventIndex;

      selectedDialIndices.clear();
      for( size_t iDialCollection = 0 ; iDialCollection < _cache_.dialCollectionsRefList.size() ; iDialCollection++ ){
        auto *dialCollectionRef = _cache_.dialCollectionsRefList[iDialCollection];

        // leave if event-by-event -> already loaded
        if( dialCollectionRef->hasDialBranchData() ){

          const auto dial = eventByEventDialBuffer.find(dialCollectionRef->getIndex());
          if( dial != eventByEventDialBuffer.end() ){
            selectedDialIndices.push_back({std::size_t(dialCollectionRef->getIndex()), std::size_t(dial->second)});
          }

          continue; // skip the rest
        }

        if( not dialApplyConditionList[iDialCollection] ){ continue; }

        int iCollection = dialCollectionRef->getIndex();

        if( dialCollectionRef->getDialType() == DialCollection::DialType::Tabulated
            or dialCollectionRef->getDialType() == DialCollection::DialType::Kriged
            or (dialCollectionRef->getDialType() == DialCollection::DialType::ExternalWeight
                and dialCollectionRef->isEventByEvent()) ) {
          // Event-by-event dial with a factory.

          std::unique_ptr<DialBase> dialBase(
              dialCollectionRef->getCollectionData<DialFactoryBase>(0)
                  ->makeDial(eventIndexingBuffer));

          // dialBase is valid -> store it
          if( dialBase != nullptr ){
            size_t freeSlotDial = dialCollectionRef->getNextDialFreeSlot();
            dialCollectionRef->getDialInterfaceList()[freeSlotDial].getDial().dialPtr =
              std::unique_ptr<DialBase>(dialBase.release());

            selectedDialIndices.push_back({std::size_t(iCollection), std::size_t(freeSlotDial)});
          }
        }
        else{

          if( dialCollectionRef->getDialInterfaceList().empty() ){ continue; }

          if( dialCollectionRef->getDialInterfaceList().size() == 1
              and dialCollectionRef->getBinning().empty()){
            // There isn't any binning, and there is only one dial.
            // In this case we don't need to check if the dial is in
            // a bin.
            selectedDialIndices.push_back({std::size_t(iCollection), std::size_t(0)});
          }
          else{
            // There are multiple dials, or there is a list of bins
            // to apply the dial to.  Check if the event falls into
            // a bin, and apply the correct binning.  Some events
            // may not be in any bin.
            const int position = findBinPosition(dialCollectionRef->getBinningId());
            const int dialBinIdx = dialCollectionRef->getDialIndexForBin(position);
            if( dialBinIdx != -1 ){
              selectedDialIndices.push_back({std::size_t(iCollection), std::size_t(dialBinIdx)});
            }
          }
        }

      } // dial collection loop

      eventDialCacheEntry->dials.assign(selectedDialIndices.begin(), selectedDialIndices.end());

    }

    if( _parameters_.debugNbMaxEventsToLoad != 0 ){
      // check if the limit has been reached
      std::unique_lock<std::mutex> lock(_mutex_);
      if( _cache_.propagatorPtr->getEventDialCache().getFillIndex() >= _parameters_.debugNbMaxEventsToLoad ){
        LogWarningIf(iThread_ == 0) << std::endl << std::endl; // flush pBar
        LogWarningIf(iThread_ == 0) << "debugNbMaxEventsToLoad: Event number cap reached (";
        LogWarningIf(iThread_ == 0) << _parameters_.debugNbMaxEventsToLoad << ")" << std::endl;
        threadSharedData.isDoneReading.setValue( true );
        // Drain the reader's next entry through the normal handshake. Returning
        // here can leave it waiting forever on isEntryBufferReady.
      }
    }

  } // while ok

  LogInfo << "Graph input cache hits for worker #" << iThread_ << ": " << graphInputCacheHits << std::endl;

}

//  A Lesser GNU Public License

//  Copyright (C) 2023 GUNDAM DEVELOPERS

//  This library is free software; you can redistribute it and/or
//  modify it under the terms of the GNU Lesser General Public
//  License as published by the Free Software Foundation; either
//  version 2.1 of the License, or (at your option) any later version.

//  This library is distributed in the hope that it will be useful,
//  but WITHOUT ANY WARRANTY; without even the implied warranty of
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
//  Lesser General Public License for more details.

//  You should have received a copy of the GNU Lesser General Public
//  License along with this library; if not, write to the
//
//  Free Software Foundation, Inc.
//  51 Franklin Street, Fifth Floor,
//  Boston, MA  02110-1301  USA

// Local Variables:
// mode:c++
// c-basic-offset:2
// End:
