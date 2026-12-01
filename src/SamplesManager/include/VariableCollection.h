//
// Created by Nadrino on 27/09/2024.
//

#ifndef GUNDAM_VARIABLE_COLLECTION_H
#define GUNDAM_VARIABLE_COLLECTION_H

#include "VariableHolder.h"
#include "Bin.h"

#include "GenericToolbox.Utils.h" // Any objects

#include <memory>
#include <vector>
#include <string>


class VariableCollection{
  /*
   * This class aims at keeping together a list of variables and their associated name.
   * Although on paper this could be trivially achieved by keeping together a variable with
   * its associated name, we don't want to keep duplicates of name lists which
   * takes a lot of space in RAM.
   *
   * */

public:
  class Columns;
  VariableCollection() = default;
  VariableCollection(const VariableCollection& source_);
  VariableCollection& operator=(const VariableCollection& source_);
  VariableCollection(VariableCollection&&) noexcept = default;
  VariableCollection& operator=(VariableCollection&&) noexcept = default;

  // setters
  void setVarNameList(const std::vector<std::string>& nameListPtr_);

  // const-getters
  [[nodiscard]] auto getNameListPtr() const{ return _nameListPtr_; }
  // Reference-based access materializes the row. Propagation and output use
  // indexed access to keep the columns resident.
  [[nodiscard]] const std::vector<VariableHolder>& getVarList() const;

  // mutable-getters
  std::vector<VariableHolder>& getVarList();

  [[nodiscard]] std::shared_ptr<Columns> allocateColumns(size_t rows_) const;
  void bindColumns(const std::vector<std::string>& names_, std::shared_ptr<Columns> columns_, size_t row_);
  [[nodiscard]] double getDouble(size_t index_) const;
  [[nodiscard]] GenericToolbox::AnyType getValue(size_t index_) const;
  void setDouble(size_t index_, double value_);
  void setValue(size_t index_, const GenericToolbox::AnyType& value_);
  void writeValue(size_t index_, GenericToolbox::RawDataArray& destination_) const;
  [[nodiscard]] size_t getStorageSize() const;

  // fetch
  [[nodiscard]] int findVarIndex( const std::string& leafName_, bool throwIfNotFound_ = true) const;
  [[nodiscard]] const VariableHolder& fetchVariable( const std::string& name_) const;
  VariableHolder& fetchVariable( const std::string& name_);

  // bin tools
  [[nodiscard]] bool isInBin(const Bin& bin_) const;
  [[nodiscard]] int findBinIndex(const std::vector<Bin>& binList_) const;

  // printouts
  [[nodiscard]] bool empty() const { return _columns_ == nullptr and _varList_.empty(); }
  [[nodiscard]] std::string getSummary() const;
  friend std::ostream& operator <<( std::ostream& o, const VariableCollection& this_ ){ o << this_.getSummary(); return o; }

private:
  void materialize() const;
  mutable std::vector<VariableHolder> _varList_{};
  mutable std::shared_ptr<Columns> _columns_{};
  size_t _row_{0};
  // Variable names are shared with the owning SampleSet.
  const std::vector<std::string>* _nameListPtr_{nullptr};

};


#endif //GUNDAM_VARIABLE_COLLECTION_H
