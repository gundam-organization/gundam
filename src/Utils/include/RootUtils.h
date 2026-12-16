//
// Created by Nadrino on 27/09/2024.
//

#ifndef GUNDAM_ROOTUTILS_H
#define GUNDAM_ROOTUTILS_H

#include "Bin.h"
#include "TDirectory.h"

#include "GenericToolbox.String.h"
#include "Logger.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

class TCanvas;
class TLeaf;
class TTree;

namespace RootUtils{

  // Use the destination file name as the saved canvas window title.
  void writeCanvas(TDirectory* dir_, TCanvas* canvas_, const std::string& saveName_ = "", bool forceWriteFile_ = false);

  struct BinnedDialsPath {
    std::string filePath;
    std::string treePath;
    std::string branch;
  };

  BinnedDialsPath parseBinnedDialsPath(const ConfigUtils::ConfigReader& config_);

  class TreeBinning {
  public:
    using Bounds = std::vector<std::pair<double, double>>;

    void configure(TTree& tree_, ConfigUtils::ConfigReader definition_);
    void loadEntry(Long64_t entry_) const;
    void readBounds(Long64_t entry_, Bounds& bounds_) const;
    [[nodiscard]] Bin makeBin(int index_, const Bounds& bounds_) const;
    [[nodiscard]] bool empty() const{ return _dimensions_.empty(); }

  private:
    struct Dimension {
      std::string name;
      TLeaf* minLeaf;
      TLeaf* maxLeaf;
    };
    std::vector<Dimension> _dimensions_;
  };

  class ObjectReader{

  public:
    template<typename T> static bool readObject(TDirectory* f_, const std::vector<std::string>& objPathList_, const std::function<void(T*)>& action_ = [](T*){} );
    template<typename T> static bool readObject(TDirectory* f_, const std::string& objPath_, const std::function<void(T*)>& action_ = [](T*){});
    static bool readObject( TDirectory* f_, const std::string& objPath_);

    static bool quiet;
    static bool throwIfNotFound;

  };

  // template impl
  template<typename T> bool ObjectReader::readObject( TDirectory* f_, const std::vector<std::string>& objPathList_, const std::function<void(T*)>& action_ ){
    using namespace GenericToolbox::ColorCodes;
    T* obj{nullptr};
    for( auto& objPath : objPathList_ ){
      obj = f_->Get<T>(objPath.c_str());
      if( obj != nullptr ){ break; }
    }
    if( obj == nullptr ){
      LogErrorIf(not ObjectReader::quiet) << redLightText << "Could not find object among names: " << resetColor << GenericToolbox::toString(objPathList_) << std::endl;
      LogThrowIf(ObjectReader::throwIfNotFound, "Object not found.");
      return false;
    }
    action_(obj);
    return true;
  }
  template<typename T> bool ObjectReader::readObject(TDirectory* f_, const std::string& objPath_, const std::function<void(T*)>& action_){
    // auto-forwarding to the general case
    return ObjectReader::readObject(f_, std::vector<std::string>{objPath_}, action_);
  }

}

#endif //GUNDAM_ROOTUTILS_H
