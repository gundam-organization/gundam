
#include "GundamGlobals.h"
#include "GundamApp.h"
#include "GundamUtils.h"
#include "RootUtils.h"
#include "FitterEngine.h"
#include "ConfigUtils.h"
#include "CliConfigOverride.h"
#ifdef GUNDAM_USING_BACKENDS
#include "BackendFactory.h"
#endif

#include "Logger.h"
#include "CmdLineParser.h"
#include "GenericToolbox.Root.h"
#include "GenericToolbox.String.h"
#include "GenericToolbox.Utils.h"

#include <TFile.h>
#include "TH1D.h"
#include "TH2D.h"

#include <string>
#include <vector>
#include <map>
#include <utility>


int main(int argc, char** argv){

  GundamApp app{"cross-section calculator tool"};

  // --------------------------
  // Read Command Line Args:
  // --------------------------
  CmdLineParser clParser;

  clParser.addDummyOption("Main options:");
  clParser.addOption("configFile", {"-c", "--config-file"}, "Specify path to the fitter config file");
  clParser.addOption("overrideFiles", {"-of", "--override-files"}, "Provide config files that will override keys", -1);
  clParser.addOption("fitterFile", {"-f"}, "Specify the fitter output file");
  clParser.addOption("outputFile", {"-o", "--out-file"}, "Specify the CalcXsec output file");
  clParser.addOption("nbThreads", {"-t", "--nb-threads"}, "Specify nb of parallel threads");
#ifdef GUNDAM_USING_BACKENDS
  const auto backendChoices = GenericToolbox::joinVectorString(Backends::getCompiledBackendNames(), "/");
  clParser.addOption("backend", {"--backend"}, "Enable and select the computation backend (" + backendChoices + ")");
#endif
  clParser.addOption("nToys", {"-n"}, "Specify number of toys");
  clParser.addOption("randomSeed", {"-s", "--seed"}, "Set random seed");

  clParser.addDummyOption("Trigger options:");
  clParser.addTriggerOption("dryRun", {"-d", "--dry-run"}, "Only overrides fitter config and print it.");
  clParser.addTriggerOption("useBfAsXsec", {"--use-bf-as-xsec"}, "Use best-fit as x-sec value instead of mean of toys.");
  clParser.addTriggerOption("usePreFit", {"--use-prefit"}, "Use prefit covariance matrices for the toy throws.");
  clParser.addTriggerOption("debugVerbose", {"--debug"}, "Add debug verbose.");

  LogInfo << "Usage: " << std::endl;
  LogInfo << clParser.getConfigSummary() << std::endl << std::endl;

  clParser.parseCmdLine(argc, argv);

  LogThrowIf(clParser.isNoOptionTriggered(), "No option was provided.");

  LogInfo << "Provided arguments: " << std::endl;
  LogInfo << clParser.getValueSummary() << std::endl << std::endl;


  GundamGlobals::setIsDebug(clParser.isOptionTriggered("debugVerbose"));

  // Sanity checks
  LogThrowIf(not clParser.isOptionTriggered("configFile"), "Xsec calculator config file not provided.");
  LogThrowIf(not clParser.isOptionTriggered("fitterFile"), "Did not provide the output fitter file.");
  LogThrowIf(not clParser.isOptionTriggered("nToys"), "Did not provide number of toys.");
  LogThrowIf(clParser.getOptionVal<int>("nToys") <= 0, "Number of toys must be positive.");


  // Global parameters
  gRandom = new TRandom3(0);     // Initialize with a UUID
  if( clParser.isOptionTriggered("randomSeed") ){
    LogWarning << "Using user-specified random seed: " << clParser.getOptionVal<ULong_t>("randomSeed") << std::endl;
    gRandom->SetSeed(clParser.getOptionVal<ULong_t>("randomSeed"));
  }
  else{
    ULong_t seed = time(nullptr);
    LogInfo << "Using \"time(nullptr)\" random seed: " << seed << std::endl;
    gRandom->SetSeed(seed);
  }

  GundamGlobals::setNumberOfThreads( clParser.getOptionVal("nbThreads", 1) );
  LogInfo << "Running the fitter with " << GundamGlobals::getNbCpuThreads() << " parallel threads." << std::endl;

  // Reading fitter file
  std::string fitterFile{clParser.getOptionVal<std::string>("fitterFile")};
  std::unique_ptr<TFile> fitterRootFile{nullptr};
  ConfigReader fitterConfig; // will be used to load the propagator

  if( GenericToolbox::hasExtension(fitterFile, "root") ){
    LogNotice << "Opening fitter output file: " << fitterFile << std::endl;
    fitterRootFile = std::unique_ptr<TFile>( TFile::Open( fitterFile.c_str() ) );
    LogThrowIf( fitterRootFile == nullptr or fitterRootFile->IsZombie(), "Could not open fitter output file." );

    RootUtils::ObjectReader::throwIfNotFound = true;

    RootUtils::ObjectReader::readObject<TNamed>(
        fitterRootFile.get(),
        {{"gundam/config/unfoldedJson_TNamed"},
         {"gundam/config_TNamed"},
         {"gundamFitter/unfoldedConfig_TNamed"}},
        [&](TNamed* config_){
      fitterConfig = ConfigReader(GenericToolbox::Json::readConfigJsonStr( config_->GetTitle() ));
    });
  }
  else{
    LogNotice << "Reading fitter config file: " << fitterFile << std::endl;
    fitterConfig = ConfigReader(GenericToolbox::Json::readConfigFile( fitterFile ));

    clParser.getOptionPtr("usePreFit")->setIsTriggered( true );
  }

  LogWarningIf(clParser.isOptionTriggered("usePreFit")) << "Pre-fit mode enabled: will throw toys according to the prior covariance matrices..." << std::endl;

  ConfigReader xsecConfig(ConfigUtils::readConfigFile( clParser.getOptionVal<std::string>("configFile") ));
  ConfigUtils::ConfigBuilder xcBuilder{xsecConfig.getConfig()};

  // add overrides
  if( clParser.isOptionTriggered("overrideFiles") ) {
    LogInfo << "Applying overrides..." << std::endl;
    xcBuilder.override( clParser.getOptionValList<std::string>("overrideFiles") );
  }

  xsecConfig.setConfig(xcBuilder.getConfig());
  xsecConfig.defineFields({
    {"outputFolder"},
    {"useBestFitAsCentralValue"},
    {"xsecCalcConfig"},
  });

  ConfigReader engineConfig;
  {
    ConfigUtils::ConfigBuilder cHandler{ fitterConfig.getConfig() };

    // Disabling defined fit samples:
    LogInfo << "Removing defined samples..." << std::endl;
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/likelihoodInterfaceConfig/propagatorConfig/sampleSetConfig/sampleList" );
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/likelihoodInterfaceConfig/dataSetManagerConfig/propagatorConfig/sampleSetConfig/sampleList" );
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/likelihoodInterfaceConfig/dataSetManagerConfig/propagatorConfig/fitSampleSetConfig/fitSampleList" );
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/propagatorConfig/fitSampleSetConfig/fitSampleList" );

    // Disabling defined plots:
    LogInfo << "Removing defined plots..." << std::endl;
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/likelihoodInterfaceConfig/propagatorConfig/plotGeneratorConfig" );
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/likelihoodInterfaceConfig/dataSetManagerConfig/propagatorConfig/plotGeneratorConfig" );
    GenericToolbox::Json::clearEntry( cHandler.getConfig(), "fitterEngineConfig/propagatorConfig/plotGeneratorConfig" );

    // Defining signal samples
    cHandler.override( xsecConfig.getConfig() );

    CliConfigOverride::applyConfigOverride(clParser, cHandler.getConfig());
    engineConfig.setConfig(cHandler.getConfig());
  }

  engineConfig.defineFields({
    {"fitterEngineConfig"},
  });


  LogInfo << "Override done." << std::endl;


  LogInfo << "Fetching propagator config into fitter config..." << std::endl;

  // it will handle all the deprecated config options and names properly
  FitterEngine fitter{nullptr};
  fitter.configure( engineConfig.fetchValue<ConfigReader>( "fitterEngineConfig" ) );

  // We are only interested in our MC. Data has already been used to get the post-fit error/values
  fitter.getLikelihoodInterface().setForceAsimovData( true );

  // Disabling eigen decomposed parameters
  fitter.getLikelihoodInterface().getModelPropagator().setEnableEigenToOrigInPropagate( false );

  // Sample binning using parameterSetName
  for( auto& sample : fitter.getLikelihoodInterface().getModelPropagator().getSampleSet().getSampleList() ){

    if( clParser.isOptionTriggered("usePreFit") ){
      sample.setName( sample.getName() + " (pre-fit)" );
    }

    // binning already set?
    if( not sample.getBinningFilePath().empty() ){ continue; }

    LogScopeIndent;
    LogInfo << sample.getName() << ": binning not set, looking for parSetBinning..." << std::endl;
    auto associatedParSet = sample.getConfig().fetchValue("parSetBinning", std::string());

    LogThrowIf(associatedParSet.empty(), "Could not find parSetBinning.");

    // Looking for parSet
    auto foundDialCollection = std::find_if(
        fitter.getLikelihoodInterface().getModelPropagator().getDialCollectionList().begin(),
        fitter.getLikelihoodInterface().getModelPropagator().getDialCollectionList().end(),
        [&](const DialCollection& dialCollection_){
          auto* parSetPtr{dialCollection_.getSupervisedParameterSet()};
          if( parSetPtr == nullptr ){ return false; }
          return ( parSetPtr->getName() == associatedParSet );
        });
    LogThrowIf(
        foundDialCollection == fitter.getLikelihoodInterface().getModelPropagator().getDialCollectionList().end(),
        "Could not find " << associatedParSet << " among fit dial collections: "
                          << GenericToolbox::toString(fitter.getLikelihoodInterface().getModelPropagator().getDialCollectionList(),
                                                      [](const DialCollection& dialCollection_){
                                                        return dialCollection_.getTitle();
                                                      }
                          ));

    LogThrowIf(foundDialCollection->getBinning().empty(), "Could not find binning");
    auto sampleConfig = sample.getConfig().getConfig();
    sampleConfig["binning"] = foundDialCollection->getDialBinningConfig().getConfig();
    auto sampleName = sample.getName();
    sample.configure(ConfigReader(sampleConfig));
    sample.setName(sampleName);

  }

  // Data has no point to be loaded there
  fitter.getLikelihoodInterface().setForceAsimovData( true );
  fitter.getLikelihoodInterface().setDataType( LikelihoodInterface::DataType::Asimov );

  // Load everything
  fitter.getLikelihoodInterface().initialize();

  Propagator& propagator{fitter.getLikelihoodInterface().getModelPropagator()};
  Propagator& dataPropagator{fitter.getLikelihoodInterface().getDataPropagator()};


  if( clParser.isOptionTriggered("dryRun") ){
    std::cout << engineConfig.toString() << std::endl;

    LogWarning << "Exiting as dry-run is set." << std::endl;
    return EXIT_SUCCESS;
  }


  if( not clParser.isOptionTriggered("usePreFit") and fitterRootFile != nullptr ){

    // Load post-fit parameters as "prior" so we can reset the weight to this point when throwing toys
    LogNotice << std::endl << GenericToolbox::addUpDownBars("Injecting post-fit parameters...") << std::endl;
    RootUtils::ObjectReader::readObject<TNamed>( fitterRootFile.get(), "FitterEngine/postFit/parState_TNamed", [&](TNamed* parState_){
      propagator.getParametersManager().injectParameterValues( GenericToolbox::Json::readConfigJsonStr( parState_->GetTitle() ) );
      for( auto& parSet : propagator.getParametersManager().getParameterSetsList() ){
        if( not parSet.isEnabled() ){ continue; }
        for( auto& par : parSet.getParameterList() ){
          if( not par.isEnabled() ){ continue; }
          par.setPriorValue( par.getParameterValue() );
        }
        if( parSet.isEnableEigenDecomp() ) {
          for( auto& eig : parSet.getEigenParameterList() ){
            eig.setPriorValue( eig.getParameterValue() );
          }
        }
      }
    });

    // Load the post-fit covariance matrix
    LogNotice << std::endl << GenericToolbox::addUpDownBars("Injecting post-fit covariance matrix...") << std::endl;
    RootUtils::ObjectReader::readObject<TH2D>(
        fitterRootFile.get(), "FitterEngine/postFit/Hesse/hessian/postfitCovarianceOriginal_TH2D",
        [&](TH2D* hCovPostFit_){
          const int nBins = hCovPostFit_->GetNbinsX();
          LogThrowIf( nBins != hCovPostFit_->GetNbinsY(), "Post-fit covariance histogram must be square." );

          auto& parametersManager = propagator.getParametersManager();
          std::map<std::string, Parameter*> parametersByTitle;
          for( auto& parSet : parametersManager.getParameterSetsList() ){
            for( auto& par : parSet.getParameterList() ){
              const auto title = par.getFullTitle();
              const auto inserted = parametersByTitle.emplace(title, &par).second;
              LogThrowIf( not inserted, "Ambiguous post-fit covariance parameter title: " << title );
            }
          }

          std::map<std::string, int> columnsByTitle;
          for( int column = 1; column <= nBins; ++column ){
            const std::string title = hCovPostFit_->GetYaxis()->GetBinLabel(column);
            LogThrowIf( title.empty(), "Missing post-fit covariance label on Y axis bin " << column );
            const auto inserted = columnsByTitle.emplace(title, column).second;
            LogThrowIf( not inserted, "Duplicate post-fit covariance label on Y axis: " << title );
          }

          std::vector<Parameter*> throwParameters;
          std::vector<int> rowBins;
          std::vector<int> columnBins;
          std::vector<bool> matchedColumns(nBins + 1, false);
          // Use the labels in the original parameter basis. The exporter omits zero-variance parameters.
          for( int row = 1; row <= nBins; ++row ){
            const std::string title = hCovPostFit_->GetXaxis()->GetBinLabel(row);
            LogThrowIf( title.empty(), "Missing post-fit covariance label on X axis bin " << row );
            const auto column = columnsByTitle.find(title);
            LogThrowIf( column == columnsByTitle.end(), "Missing post-fit covariance column for " << title );
            LogThrowIf( matchedColumns[column->second], "Duplicate post-fit covariance label on X axis: " << title );
            matchedColumns[column->second] = true;
            const auto found = parametersByTitle.find(title);
            LogThrowIf( found == parametersByTitle.end(), "Unknown post-fit covariance parameter: " << title );
            auto* par = found->second;
            if( not par->getOwner()->isEnabled() or not par->isEnabled() or par->isFixed() or par->isPenaltyDisabled() ){ continue; }
            if( hCovPostFit_->GetBinContent(row, column->second) == 0 ){ continue; }
            throwParameters.emplace_back(par);
            rowBins.emplace_back(row);
            columnBins.emplace_back(column->second);
          }

          const int nThrow = int(throwParameters.size());
          LogInfo << "Matched " << nThrow << " parameters for post-fit toys." << std::endl;
          auto covariance = std::make_shared<TMatrixD>(nThrow, nThrow);
          for( int iPar = 0; iPar < nThrow; ++iPar ){
            for( int jPar = 0; jPar < nThrow; ++jPar ){
              (*covariance)[iPar][jPar] = hCovPostFit_->GetBinContent(rowBins[iPar], columnBins[jPar]);
            }
          }
          parametersManager.setGlobalCovarianceMatrix(std::move(covariance), std::move(throwParameters));
        }
    );
  }



#ifdef GUNDAM_USING_BACKENDS
  auto& backendsManager = fitter.getBackendsManager();
  if( clParser.isOptionTriggered("backend") ){
    backendsManager.setLikelihoodInterfacePtr(&fitter.getLikelihoodInterface());
    backendsManager.setMaterializeOutputList({Backends::OutputRequest::EventState});
    backendsManager.initialize();
  }
#endif

  const auto propagateParameters = [&]{
#ifdef GUNDAM_USING_BACKENDS
    if( backendsManager.hasBackend() ){
      auto propagation = backendsManager.propagate();
      LogThrowIf(not propagation.valid() or not propagation.get().isValid,
                 "The selected backend could not propagate the cross-section parameters.");
      backendsManager.materialize(Backends::OutputRequest::EventWeights);
      backendsManager.materialize(Backends::OutputRequest::Histograms);
      return;
    }
#endif
    propagator.propagateParameters();
  };

  // Creating output file
  std::string outFilePath{};
  if( clParser.isOptionTriggered("outputFile") ){ outFilePath = clParser.getOptionVal<std::string>("outputFile"); }
  else{
    // appendixDict["optionName"] = "Appendix"
    // this list insure all appendices will appear in the same order
    std::vector<GundamUtils::AppendixEntry> appendixDict{
        {"configFile", ""},
        {"overrideFiles", "With"},
        {"fitterFile", "Fit"},
        {"nToys", "nToys"},
        {"randomSeed", "Seed"},
        {"usePreFit", "PreFit"},
    };

    outFilePath = "gundamCalcXsec_" + GundamUtils::generateFileName(clParser, appendixDict) + ".root";

    auto outFolder(xsecConfig.fetchValue<std::string>("outputFolder", "./"));
    outFilePath = GenericToolbox::joinPath(outFolder, outFilePath);
  }

  app.setCmdLinePtr( &clParser );
  app.setConfigString( xsecConfig.toString() );
  app.openOutputFile( outFilePath );
  app.writeAppInfo();

  auto* calcXsecDir{ GenericToolbox::mkdirTFile(app.getOutfilePtr(), "calcXsec") };
  bool useBestFitAsCentralValue{
    clParser.isOptionTriggered("useBfAsXsec")
    or xsecConfig.fetchValue<bool>("useBestFitAsCentralValue", false)
  };

  LogInfo << "Creating throws tree" << std::endl;
  auto* xsecThrowTree = new TTree("xsecThrow", "xsecThrow");
  xsecThrowTree->SetDirectory( GenericToolbox::mkdirTFile(calcXsecDir, "throws") ); // temp saves will be done here

  auto* xsecAtBestFitTree = new TTree("xsecAtBestFitTree", "xsecAtBestFitTree");
  xsecAtBestFitTree->SetDirectory( GenericToolbox::mkdirTFile(calcXsecDir, "throws") ); // temp saves will be done here

  LogInfo << "Creating normalizer objects..." << std::endl;
  // flux renorm with toys
  struct ParSetNormaliser{
    void configure(ConfigReader& config_){
      LogScopeIndent;
      config_.defineFields({
        {"name"},
        {"filePath"},
        {"histogramPath"},
        {"axisVariable"},
        {"parSelections"},

      });
      config_.checkConfiguration();

      name = config_.fetchValue<std::string>("name");
      LogInfo << "ParSetNormaliser config \"" << name << "\": " << std::endl;

      // mandatory
      filePath = config_.fetchValue<std::string>("filePath");
      histogramPath = config_.fetchValue<std::string>("histogramPath");
      axisVariable = config_.fetchValue<std::string>("axisVariable");

      // optionals
      for( auto& parSelConfig : config_.loop("parSelections") ){
        parSelectionList.emplace_back();
        parSelConfig.defineFields({{"name"}, {"value"}});
        parSelConfig.fillValue(parSelectionList.back().name, "name");
        parSelConfig.fillValue(parSelectionList.back().value, "value");
      }

      // init
      LogScopeIndent;
      LogInfo << GET_VAR_NAME_VALUE(filePath) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(histogramPath) << std::endl;
      LogInfo << GET_VAR_NAME_VALUE(axisVariable) << std::endl;

      if( not parSelectionList.empty() ){
        LogInfo << "parSelections:" << std::endl;
        for( auto& parSelection : parSelectionList ){
          LogScopeIndent;
          LogInfo << parSelection.name << " -> " << parSelection.value << std::endl;
        }
      }

    }
    void initialize(){
      LogThrowIf(dialCollectionPtr == nullptr, "Associated dial collection not provided.");
      LogThrowIf(dialCollectionPtr->isEventByEvent(), "Dial collection is event by event.");
      LogThrowIf(dialCollectionPtr->getSupervisedParameter() != nullptr, "Need a dial collection that handle a whole parSet.");

      file = std::make_shared<TFile>( filePath.c_str() );
      LogThrowIf(file == nullptr or file->IsZombie(), "Could not open normalization file");

      histogram = file->Get<TH1D>( histogramPath.c_str() );
      LogThrowIf(histogram == nullptr, "Could not find histogram.");
    }
    [[nodiscard]] double getNormFactor() const {
      double out{0};

      for( int iBin = 0 ; iBin < histogram->GetNbinsX() ; iBin++ ){
        double binValue{histogram->GetBinContent(1+iBin)};


        // do we skip this bin? if not, apply coefficient
        bool skipBin{true};
        for( size_t iParBin = 0 ; iParBin < dialCollectionPtr->getBinning().size() ; iParBin++ ){
          const int dialIndex = dialCollectionPtr->getDialIndexForBin(iParBin);
          if( dialIndex < 0 ){ continue; }
          const Bin& parBin = dialCollectionPtr->getBinning()[iParBin];

          bool isParBinValid{true};

          // first check the conditions
          for( auto& selection : parSelectionList ){
            if( parBin.isVariableSet(selection.name) and not parBin.isBetweenEdges(selection.name, selection.value) ){
              isParBinValid = false;
              break;
            }
          }

          // checking if the hist bin correspond to this
          if( parBin.isVariableSet(axisVariable) and not parBin.isBetweenEdges(axisVariable, histogram->GetBinCenter(1+iBin)) ){
            isParBinValid = false;
          }

          if( isParBinValid ){
            // ok, then apply the weight
            binValue *= dialCollectionPtr->getSupervisedParameterSet()->getParameterList()[dialIndex].getParameterValue();

            skipBin = false;
            break;
          }
        }
        if( skipBin ){ continue; }

        // ok, add the fluctuated value
        out += binValue;
      }

      return out;
    }

    // config
    std::string name{};
    std::string filePath{};
    std::string histogramPath{};
    std::string axisVariable{};

    struct ParSelection{
      std::string name{};
      double value{};
    };
    std::vector<ParSelection> parSelectionList{};

    // internals
    std::shared_ptr<TFile> file{nullptr};
    TH1D* histogram{nullptr};
    const DialCollection* dialCollectionPtr{nullptr}; // where the binning is defined
  };
  std::vector<ParSetNormaliser> parSetNormList;
  for( auto& parSet : propagator.getParametersManager().getParameterSetsList() ){
    for( auto& parSetNormConfig : parSet.getConfig().loop("normalisations") ){
      parSetNormList.emplace_back();
      parSetNormList.back().configure( parSetNormConfig );

      for( auto& dialCollection : propagator.getDialCollectionList() ){
        if( dialCollection.getSupervisedParameterSet() == &parSet ){
          parSetNormList.back().dialCollectionPtr = &dialCollection;
          break;
        }
      }

      parSetNormList.back().initialize();
    }
  }



  // to be filled up
  struct BinNormaliser{
    void configure(ConfigReader& config_){
      LogScopeIndent;
      config_.defineFields({
        {FieldFlag::MANDATORY, "name"},
        {"isEnabled"},
        {"meanValue"},
        {"stdDev"},
        {"disabledBinDim"},
        {"parSetNormName"},
      });
      config_.checkConfiguration();

      name = config_.fetchValue<std::string>("name");

      if( not config_.fetchValue("isEnabled", bool(true)) ){
        LogNotice << "Skipping disabled re-normalization config \"" << name << "\"" << std::endl;
        return;
      }

      LogInfo << "Re-normalization config \"" << name << "\": ";

      if     ( config_.hasField( "meanValue" ) ){
        normParameter.min  = config_.fetchValue<double>("meanValue");
        normParameter.max = config_.fetchValue("stdDev", double(0.));
        LogThrowIf(not std::isfinite(normParameter.min) or normParameter.min <= 0, "Normalizer mean must be positive and finite.");
        LogThrowIf(not std::isfinite(normParameter.max) or normParameter.max < 0, "Normalizer stdDev must be non-negative and finite.");
        LogInfo << "mean ± sigma = " << normParameter.min << " ± " << normParameter.max;
      }
      else if( config_.hasField("disabledBinDim" ) ){
        disabledBinDim = config_.fetchValue<std::string>("disabledBinDim");
        LogInfo << "disabledBinDim = " << disabledBinDim;
      }
      else if( config_.hasField("parSetNormName" ) ){
        parSetNormaliserName = config_.fetchValue<std::string>("parSetNormName");
        LogInfo << "parSetNormName = " << parSetNormaliserName;
      }
      else{
        LogInfo << std::endl;
        LogThrow("Unrecognized config.");
      }

      LogInfo << std::endl;
    }

    std::string name{};
    GenericToolbox::Range normParameter{};
    std::string disabledBinDim{};
    std::string parSetNormaliserName{};

  };

  struct CrossSectionData{
    Sample* samplePtr{nullptr};
    Sample* sampleDataPtr{nullptr};
    ConfigReader config{};
    GenericToolbox::RawDataArray branchBinsData{};

    TH1D histogram{};
    std::vector<BinNormaliser> normList{};
    std::vector<double> bestFitEventWeights{};
    std::vector<double> summedEventWeights{};
  };
  std::vector<CrossSectionData> crossSectionDataList{};

  LogInfo << "Initializing xsec samples..." << std::endl;
  size_t nBinsSamples{0};
  size_t nParsThrown{0};
  crossSectionDataList.reserve(propagator.getSampleSet().getSampleList().size() );
  for( auto& sample : propagator.getSampleSet().getSampleList() ){
    crossSectionDataList.emplace_back();
    auto& xsecEntry = crossSectionDataList.back();

    LogScopeIndent;
    LogInfo << "Defining xsec entry: " << sample.getName() << std::endl;
    xsecEntry.samplePtr = &sample;
    xsecEntry.bestFitEventWeights.resize(sample.getEventList().size(), 0.);
    xsecEntry.summedEventWeights.resize(sample.getEventList().size(), 0.);

    for( auto& dataSample : dataPropagator.getSampleSet().getSampleList()) {
      if( sample.getIndex() == dataSample.getIndex() ) { xsecEntry.sampleDataPtr = &dataSample; break; }
    }

    xsecEntry.config = sample.getConfig();
    xsecEntry.branchBinsData.resetCursor();
    std::vector<std::string> leafNameList{};
    leafNameList.reserve( sample.getHistogram().getNbBins() );
    for( int iBin = 0 ; iBin < sample.getHistogram().getNbBins(); iBin++ ){
      leafNameList.emplace_back(Form("bin_%i/D", iBin));
      xsecEntry.branchBinsData.writeRawData( double(0) );
    }
    xsecEntry.branchBinsData.lock();

    LogDebugIf(GundamGlobals::isDebug()) << "Adding sample branch: " << GenericToolbox::generateCleanBranchName( sample.getName() ) << "/" << GenericToolbox::joinVectorString(leafNameList, ":") << std::endl;
    nBinsSamples += leafNameList.size();
    xsecThrowTree->Branch(
        GenericToolbox::generateCleanBranchName( sample.getName() ).c_str(),
        xsecEntry.branchBinsData.getRawDataArray().data(),
        GenericToolbox::joinVectorString(leafNameList, ":").c_str()
    );
    xsecAtBestFitTree->Branch(
        GenericToolbox::generateCleanBranchName( sample.getName() ).c_str(),
        xsecEntry.branchBinsData.getRawDataArray().data(),
        GenericToolbox::joinVectorString(leafNameList, ":").c_str()
    );

    auto normConfigList = xsecEntry.config.loop("normaliseParameterList");
    xsecEntry.normList.reserve( normConfigList.size() );
    for( auto& normConfig : normConfigList ){
      xsecEntry.normList.emplace_back();
      xsecEntry.normList.back().configure( normConfig );
    }

    xsecEntry.histogram = TH1D(
        sample.getName().c_str(),
        sample.getName().c_str(),
        sample.getHistogram().getNbBins(),
        0,
        sample.getHistogram().getNbBins()
    );
  }

  std::unordered_map<const ParameterSet*, GenericToolbox::RawDataArray> parDataList;

  for( auto& parset : propagator.getParametersManager().getParameterSetsList() ){
    if( not parset.isEnabled() ){ continue; }

    parDataList[&parset] = GenericToolbox::RawDataArray();
    std::vector<std::string> leafNameList{};

    for( auto& par : parset.getParameterList() ) {
      if( not par.isEnabled() ){ continue; }
      leafNameList.emplace_back(Form("%s/D", GenericToolbox::generateCleanBranchName(par.getFullTitle()).c_str()));
      parDataList[&parset].writeRawData( par.getParameterValue() );
    }

    LogDebugIf(GundamGlobals::isDebug()) << "Adding par branch: " << GenericToolbox::generateCleanBranchName( parset.getName() ) << "/" << GenericToolbox::joinVectorString(leafNameList, ":") << std::endl;
    nParsThrown += leafNameList.size();
    xsecThrowTree->Branch(
        GenericToolbox::generateCleanBranchName( parset.getName() ).c_str(),
        parDataList[&parset].getRawDataArray().data(),
        GenericToolbox::joinVectorString(leafNameList, ":").c_str()
    );
    xsecAtBestFitTree->Branch(
        GenericToolbox::generateCleanBranchName( parset.getName() ).c_str(),
        parDataList[&parset].getRawDataArray().data(),
        GenericToolbox::joinVectorString(leafNameList, ":").c_str()
    );
  }

  int nToys{ clParser.getOptionVal<int>("nToys") };

  bool enableEventMcThrow{true};
  bool enableStatThrowInToys{true};
  auto xsecCalcConfig   = xsecConfig.fetchValue( "xsecCalcConfig", ConfigReader() );

  xsecCalcConfig.defineFields({
    {"enableStatThrowInToys"},
    {"enableEventMcThrow"}
  });

  enableStatThrowInToys = xsecCalcConfig.fetchValue("enableStatThrowInToys", enableStatThrowInToys);
  enableEventMcThrow    = xsecCalcConfig.fetchValue("enableEventMcThrow", enableEventMcThrow);

  auto getBinVolume = [](const CrossSectionData& xsec_, int iBin_){
    double volume{1};
    const auto& bin = xsec_.samplePtr->getHistogram().getBinContextList()[iBin_].getBin();
    for( const auto& edges : bin.getEdgesList() ){
      if( edges.isConditionVar ){ continue; }
      if( GenericToolbox::doesElementIsInVector(edges.varName, xsec_.normList,
          [](const BinNormaliser& norm_){ return norm_.disabledBinDim; }) ){ continue; }
      volume *= edges.max - edges.min;
    }
    return volume;
  };

  auto writeBinDataFct = [&](bool throwNormPar_) {
    // one throw per normaliser per toy, shared by all bins
    std::map<std::string, double> normThrowList{};

    for( auto& xsec : crossSectionDataList ){

      xsec.branchBinsData.resetCursor();
      std::vector<double> binNormalizations(xsec.samplePtr->getHistogram().getNbBins(), 1.);
      for( int iBin = 0 ; iBin < xsec.samplePtr->getHistogram().getNbBins() ; iBin++ ){
        double binData{ xsec.samplePtr->getHistogram().getBinContentList()[iBin].sumWeights };

        // special re-norm
        for( auto& normData : xsec.normList ){
          if( not std::isnan( normData.normParameter.min ) ){
            double norm{normData.normParameter.min};
            if( normData.normParameter.max != 0 && throwNormPar_){
              auto normThrow = normThrowList.find(normData.name);
              if( normThrow == normThrowList.end() ){ normThrow = normThrowList.emplace(normData.name, gRandom->Gaus()).first; }
              norm += normData.normParameter.max * normThrow->second;
            }
            LogThrowIf(not std::isfinite(norm) or norm <= 0, "Invalid normalization throw for " << normData.name);
            binData /= norm;
            binNormalizations[iBin] /= norm;
          }
          else if( not normData.parSetNormaliserName.empty() ){
            ParSetNormaliser* parSetNormPtr{nullptr};
            for( auto& parSetNorm : parSetNormList ){
              if( parSetNorm.name == normData.parSetNormaliserName ){
                parSetNormPtr = &parSetNorm;
                break;
              }
            }
            LogThrowIf(parSetNormPtr == nullptr, "Could not find parSetNorm obj with name: " << normData.parSetNormaliserName);

            double norm = parSetNormPtr->getNormFactor();
            LogThrowIf(not std::isfinite(norm) or norm <= 0, "Invalid flux normalization for " << normData.name);
            binData /= norm;
            binNormalizations[iBin] /= norm;
          }
        }

        double binVolume = getBinVolume(xsec, iBin);
        binData /= binVolume;
        xsec.branchBinsData.writeRawData( binData );
      }

      // Preserve each event's contribution, including reaction-dependent dials
      // and statistical throws. A bin total redistributed uniformly would
      // destroy weighted breakdowns and distributions of other observables.
      const auto& events = xsec.samplePtr->getEventList();
      for( size_t iEvent = 0 ; iEvent < events.size() ; ++iEvent ){
        int iBin = events[iEvent].getIndices().bin;
        double weight = iBin < 0 ? 0. : events[iEvent].getEventWeight() * binNormalizations[iBin];
        if( throwNormPar_ ){ xsec.summedEventWeights[iEvent] += weight; }
        else{ xsec.bestFitEventWeights[iEvent] = weight; }
      }
    }
  };

  {
    LogNotice << "Calculating weight at best-fit" << std::endl;
    for( auto& parSet : propagator.getParametersManager().getParameterSetsList() ){ parSet.moveParametersToPrior(); }
    propagateParameters();
    writeBinDataFct(false);
    xsecAtBestFitTree->Fill();
    GenericToolbox::writeInTFileWithObjTypeExt( GenericToolbox::mkdirTFile(calcXsecDir, "throws"), xsecAtBestFitTree );
  }


  //////////////////////////////////////
  // THROWS LOOP
  /////////////////////////////////////
  LogNotice << std::endl << GenericToolbox::addUpDownBars( "Generating toys..." ) << std::endl;
  propagator.getParametersManager().initializeStrippedGlobalCov();

  // stats printing
  GenericToolbox::Time::AveragedTimer<1> totalTimer{};
  GenericToolbox::Time::AveragedTimer<1> throwTimer{};
  GenericToolbox::Time::AveragedTimer<1> propagateTimer{};
  GenericToolbox::Time::AveragedTimer<1> otherTimer{};
  GenericToolbox::Time::AveragedTimer<1> writeTimer{};
  GenericToolbox::TablePrinter t{};
  std::stringstream progressSs;
  std::stringstream ss; ss << LogNotice.getPrefixString() << "Generating " << nToys << " toys...";
  for( int iToy = 0 ; iToy < nToys ; iToy++ ){

    t.reset();
    t << "Total time" << GenericToolbox::TablePrinter::NextColumn;
    t << "Throw toys" << GenericToolbox::TablePrinter::NextColumn;
    t << "Propagate pars" << GenericToolbox::TablePrinter::NextColumn;
    t << "Re-normalize" << GenericToolbox::TablePrinter::NextColumn;
    t << "Write throws" << GenericToolbox::TablePrinter::NextLine;

    t << totalTimer << GenericToolbox::TablePrinter::NextColumn;
    t << throwTimer << GenericToolbox::TablePrinter::NextColumn;
    t << propagateTimer << GenericToolbox::TablePrinter::NextColumn;
    t << otherTimer << GenericToolbox::TablePrinter::NextColumn;
    t << writeTimer << GenericToolbox::TablePrinter::NextLine;

    totalTimer.stop();
    totalTimer.start();

    // loading...
    progressSs.str("");
    progressSs << t.generateTableString() << std::endl;
    progressSs << ss.str();
    GenericToolbox::displayProgressBar( iToy+1, nToys, progressSs.str() );

    // Do the throwing:
    throwTimer.start();
    propagator.getParametersManager().throwParametersFromGlobalCovariance( not GundamGlobals::isDebug() );
    throwTimer.stop();

    propagateTimer.start();
    propagateParameters();

    if( enableStatThrowInToys ){
      for( auto& xsec : crossSectionDataList ){
        if( enableEventMcThrow and not xsec.samplePtr->isEventMcThrowDisabled() ){
          // Take into account the finite amount of event in MC
          xsec.samplePtr->getHistogram().throwEventMcError();
        }
        // Asimov bin content -> toy data
        xsec.samplePtr->getHistogram().throwStatError();
      }
    }
    propagateTimer.stop();

    otherTimer.start();
    // TODO: parallelize this
    writeBinDataFct(true);
    otherTimer.stop();

    // Write the branches
    writeTimer.start();
    for( auto& parset : propagator.getParametersManager().getParameterSetsList() ) {
      if( not parset.isEnabled() ){ continue; }
      parDataList[&parset].resetCursor();
      for( auto& par : parset.getParameterList() ) {
        if( not par.isEnabled() ){ continue; }
        parDataList[&parset].writeRawData( par.getParameterValue() );
      }
    }
    xsecThrowTree->Fill();
    writeTimer.stop();
  }


  LogInfo << "Writing throws..." << std::endl;
  GenericToolbox::writeInTFileWithObjTypeExt( GenericToolbox::mkdirTFile(calcXsecDir, "throws"), xsecThrowTree );

  LogInfo << "Calculating mean & covariance matrix..." << std::endl;
  auto* meanValuesVector = GenericToolbox::generateMeanVectorOfTree(
      useBestFitAsCentralValue ? xsecAtBestFitTree : xsecThrowTree
  );
  auto* globalCovMatrix = GenericToolbox::generateCovarianceMatrixOfTree( xsecThrowTree );

  LogInfo << "Throw covariance matrix is " << globalCovMatrix->GetNrows() << " x " << globalCovMatrix->GetNcols() << std::endl;

  auto* globalCovMatrixHist = GenericToolbox::convertTMatrixDtoTH2D(globalCovMatrix);
  auto* globalCorMatrixHist = GenericToolbox::convertTMatrixDtoTH2D(GenericToolbox::convertToCorrelationMatrix(globalCovMatrix));

  std::vector<TH1D> binValues{};
  binValues.reserve(propagator.getSampleSet().getSampleList().size() );
  int iBinSampleGlobal{-1};

  for( auto& xsec : crossSectionDataList ){

    for( int iBin = 0 ; iBin < xsec.samplePtr->getHistogram().getNbBins() ; iBin++ ){
      iBinSampleGlobal++;

      std::string binTitle = xsec.samplePtr->getHistogram().getBinContextList()[iBin].getBin().getSummary();
      double binVolume = xsec.samplePtr->getHistogram().getBinContextList()[iBin].getBin().getVolume();

      xsec.histogram.SetBinContent( 1+iBin, (*meanValuesVector)[iBinSampleGlobal] );
      xsec.histogram.SetBinError( 1+iBin, std::sqrt( (*globalCovMatrix)[iBinSampleGlobal][iBinSampleGlobal] ) );
      xsec.histogram.GetXaxis()->SetBinLabel( 1+iBin, binTitle.c_str() );

      globalCovMatrixHist->GetXaxis()->SetBinLabel(1+iBinSampleGlobal, GenericToolbox::joinPath(xsec.samplePtr->getName(), binTitle).c_str());
      globalCorMatrixHist->GetXaxis()->SetBinLabel(1+iBinSampleGlobal, GenericToolbox::joinPath(xsec.samplePtr->getName(), binTitle).c_str());
      globalCovMatrixHist->GetYaxis()->SetBinLabel(1+iBinSampleGlobal, GenericToolbox::joinPath(xsec.samplePtr->getName(), binTitle).c_str());
      globalCorMatrixHist->GetYaxis()->SetBinLabel(1+iBinSampleGlobal, GenericToolbox::joinPath(xsec.samplePtr->getName(), binTitle).c_str());
    }

    xsec.histogram.SetMarkerStyle(kFullDotLarge);
    xsec.histogram.SetMarkerColor(kGreen-3);
    xsec.histogram.SetMarkerSize(0.5);
    xsec.histogram.SetLineWidth(2);
    xsec.histogram.SetLineColor(kGreen-3);
    xsec.histogram.SetDrawOption("E1");
    xsec.histogram.GetXaxis()->LabelsOption("v");
    xsec.histogram.GetXaxis()->SetLabelSize(0.02);
    xsec.histogram.GetYaxis()->SetTitle( xsec.samplePtr->getConfig().fetchValue("yAxis", std::string("#delta#sigma")).c_str() );

    GenericToolbox::writeInTFileWithObjTypeExt(
        GenericToolbox::mkdirTFile(calcXsecDir, "histograms"),
        &xsec.histogram, GenericToolbox::generateCleanBranchName( xsec.samplePtr->getName() )
    );

  }

  int iBinParGlobal{-1};
  for( auto& parset : propagator.getParametersManager().getParameterSetsList() ) {
    if(not parset.isEnabled()){ continue; }
    for( auto& par : parset.getParameterList() ) {
      if(not par.isEnabled()){continue;}
      iBinParGlobal++;
      std::string binTitle{par.getFullTitle()};
      globalCovMatrixHist->GetXaxis()->SetBinLabel(1+nBinsSamples+iBinParGlobal, binTitle.c_str());
      globalCorMatrixHist->GetXaxis()->SetBinLabel(1+nBinsSamples+iBinParGlobal, binTitle.c_str());
      globalCovMatrixHist->GetYaxis()->SetBinLabel(1+nBinsSamples+iBinParGlobal, binTitle.c_str());
      globalCorMatrixHist->GetYaxis()->SetBinLabel(1+nBinsSamples+iBinParGlobal, binTitle.c_str());
    }
  }

  globalCovMatrixHist->GetXaxis()->SetLabelSize(0.02);
  globalCovMatrixHist->GetYaxis()->SetLabelSize(0.02);
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), globalCovMatrixHist, "covarianceMatrix");
  auto chopped = GenericToolbox::chopTH2D(globalCovMatrixHist, int(nBinsSamples));
  LogExitIf(chopped.empty(), "Invalid chopp?? " << globalCovMatrixHist->GetNbinsX() << ", nBinsSamples="<<nBinsSamples << ", nParsThrown=" << nParsThrown);
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), chopped[0], "binsCovarianceMatrix");
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), chopped[1], "parsCovarianceMatrix");

  globalCorMatrixHist->GetXaxis()->SetLabelSize(0.02);
  globalCorMatrixHist->GetYaxis()->SetLabelSize(0.02);
  globalCorMatrixHist->GetZaxis()->SetRangeUser(-1, 1);
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), globalCorMatrixHist, "correlationMatrix");
  chopped = GenericToolbox::chopTH2D(globalCorMatrixHist, int(nBinsSamples));
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), chopped[0], "binsCorrelationMatrix");
  GenericToolbox::writeInTFileWithObjTypeExt(GenericToolbox::mkdirTFile(calcXsecDir, "matrices"), chopped[1], "parsCorrelationMatrix");

  // Propagation overwrites event weights on every toy. Restore the separately
  // accumulated contributions, without flattening their reaction breakdown.
  LogInfo << "Re-normalizing the samples for the plot generator..." << std::endl;
  for( auto& xsec : crossSectionDataList ){
    for( auto* sample : {xsec.samplePtr, xsec.sampleDataPtr} ){
      auto& events = sample->getEventList();
      // Forced Asimov data is an ordered copy of the model event list.
      LogThrowIf(events.size() != xsec.summedEventWeights.size(), "Mismatching Asimov event lists.");
      for( size_t iEvent = 0 ; iEvent < events.size() ; ++iEvent ){
        events[iEvent].getWeights().current = useBestFitAsCentralValue ?
            xsec.bestFitEventWeights[iEvent] : xsec.summedEventWeights[iEvent] / nToys;
      }
    }
  }

  LogInfo << "Generating xsec sample plots..." << std::endl;
  fitter.getLikelihoodInterface().getPlotGenerator().generateSampleHistograms(nullptr);

  // manual trigger to tweak the error bars
  for( auto& histHolder : fitter.getLikelihoodInterface().getPlotGenerator().getHistHolderList(0) ){
    if( not histHolder.isData ){
      GenericToolbox::writeInTFileWithObjTypeExt(
          GenericToolbox::mkdirTFile(calcXsecDir, "plots/histograms/" + histHolder.folderPath),
          histHolder.histPtr.get(), histHolder.histName, false);
      continue;
    } // only data will print errors

    const CrossSectionData* xsecDataPtr{nullptr};
    for( auto& xsecData : crossSectionDataList ){
      if( (xsecData.samplePtr)->getName()  == (histHolder.samplePtr)->getName()){
        xsecDataPtr = &xsecData;
        break;
      }      
    }
    LogThrowIf(xsecDataPtr==nullptr, "corresponding data not found");

    // alright, now rescale error bars
    for( int iBin = 0 ; iBin < histHolder.histPtr->GetNbinsX() ; iBin++ ){
      histHolder.histPtr->SetBinError(
          1+iBin,
          xsecDataPtr->histogram.GetBinContent(1+iBin) == 0 ? 0. :
          histHolder.histPtr->GetBinContent(1+iBin)
          * xsecDataPtr->histogram.GetBinError(1+iBin)
          / xsecDataPtr->histogram.GetBinContent(1+iBin)
      );
    }
    GenericToolbox::writeInTFileWithObjTypeExt(
        GenericToolbox::mkdirTFile(calcXsecDir, "plots/histograms/" + histHolder.folderPath),
        histHolder.histPtr.get(), histHolder.histName, false);
  }

  fitter.getLikelihoodInterface().getPlotGenerator().generateCanvas(
      fitter.getLikelihoodInterface().getPlotGenerator().getHistHolderList(0),
      GenericToolbox::mkdirTFile(calcXsecDir, "plots/canvas")
  );


  LogInfo << "Writing event samples in TTrees..." << std::endl;
  fitter.getLikelihoodInterface().writeEvents({calcXsecDir, "events"});

}
