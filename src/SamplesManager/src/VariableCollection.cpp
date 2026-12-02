//
// Created by Nadrino on 27/09/2024.
//

#include "VariableCollection.h"

#include "Logger.h"

#include <variant>

class VariableCollection::Columns {
public:
  using Column = std::variant<std::monostate,
      std::unique_ptr<bool[]>, std::unique_ptr<char[]>,
      std::unique_ptr<signed char[]>, std::unique_ptr<unsigned char[]>,
      std::unique_ptr<short[]>, std::unique_ptr<unsigned short[]>,
      std::unique_ptr<int[]>, std::unique_ptr<unsigned int[]>,
      std::unique_ptr<long[]>, std::unique_ptr<unsigned long[]>,
      std::unique_ptr<long long[]>, std::unique_ptr<unsigned long long[]>,
      std::unique_ptr<float[]>, std::unique_ptr<double[]>>;

  template<size_t i = 1>
  static Column allocate(const GenericToolbox::AnyType& value_, size_t rows_){
    if constexpr( i == std::variant_size_v<Column> ){ return {}; }
    else {
      using Scalar = typename std::variant_alternative_t<i, Column>::element_type;
      if( value_.getType() == typeid(Scalar) ){ return std::make_unique<Scalar[]>(rows_); }
      return allocate<i + 1>(value_, rows_);
    }
  }

  template<class Function> decltype(auto) visit(size_t index_, size_t row_, Function&& function_) const{
    using Result = decltype(function_(std::declval<double&>()));
    return std::visit([&](const auto& column_) -> Result {
      if constexpr( std::is_same_v<std::decay_t<decltype(column_)>, std::monostate> ){
        throw std::logic_error("Uninitialized event variable column");
      }
      else { return function_(column_[row_]); }
    }, columns.at(index_));
  }

  std::vector<Column> columns;
};

VariableCollection::VariableCollection(const VariableCollection& source_)
    : _nameListPtr_(source_._nameListPtr_){
  if( source_._columns_ == nullptr ){ _varList_ = source_._varList_; }
  else {
    _varList_.resize(source_._columns_->columns.size());
    for( size_t i = 0; i < _varList_.size(); ++i ){ _varList_[i].set(source_.getValue(i)); }
  }
}

VariableCollection& VariableCollection::operator=(const VariableCollection& source_){
  if( this != &source_ ){ *this = VariableCollection(source_); }
  return *this;
}

std::shared_ptr<VariableCollection::Columns> VariableCollection::allocateColumns(size_t rows_) const{
  if( _varList_.empty() or rows_ == 0 ){ return {}; }
  auto out = std::make_shared<Columns>();
  out->columns.reserve(_varList_.size());
  for( const auto& variable : _varList_ ){
    auto column = Columns::allocate(variable.get(), rows_);
    if( std::holds_alternative<std::monostate>(column) ){ return {}; }
    out->columns.emplace_back(std::move(column));
  }
  return out;
}

void VariableCollection::bindColumns(const std::vector<std::string>& names_,
                                     std::shared_ptr<Columns> columns_, size_t row_){
  _varList_.clear();
  _nameListPtr_ = &names_;
  _columns_ = std::move(columns_);
  _row_ = row_;
}

void VariableCollection::materialize() const{
  if( _columns_ == nullptr ){ return; }
  std::vector<VariableHolder> values(_columns_->columns.size());
  for( size_t i = 0; i < values.size(); ++i ){ values[i].set(getValue(i)); }
  _varList_ = std::move(values);
  _columns_.reset();
}

const std::vector<VariableHolder>& VariableCollection::getVarList() const{
  materialize();
  return _varList_;
}
std::vector<VariableHolder>& VariableCollection::getVarList(){
  materialize();
  return _varList_;
}

double VariableCollection::getDouble(size_t index_) const{
  if( _columns_ == nullptr ){ return _varList_[index_].getVarAsDouble(); }
  return _columns_->visit(index_, _row_, [](const auto& value_){ return double(value_); });
}
GenericToolbox::AnyType VariableCollection::getValue(size_t index_) const{
  if( _columns_ == nullptr ){ return _varList_[index_].get(); }
  return _columns_->visit(index_, _row_, [](const auto& value_){ return GenericToolbox::AnyType(value_); });
}
void VariableCollection::setDouble(size_t index_, double value_){
  if( _columns_ != nullptr ){
    if( auto* column = std::get_if<std::unique_ptr<double[]>>(&_columns_->columns[index_]) ){
      (*column)[_row_] = value_;
      return;
    }
    materialize();
  }
  _varList_[index_].set(value_);
}
void VariableCollection::setValue(size_t index_, const GenericToolbox::AnyType& value_){
  if( _columns_ != nullptr ){
    const bool stored = _columns_->visit(index_, _row_, [&](auto& target_){
      using Scalar = std::decay_t<decltype(target_)>;
      if( value_.getType() != typeid(Scalar) ){ return false; }
      target_ = value_.getValue<Scalar>();
      return true;
    });
    if( stored ){ return; }
    // A transform can change the ROOT type for a particular input row.
    materialize();
  }
  _varList_[index_].set(value_);
}
void VariableCollection::writeValue(size_t index_, GenericToolbox::RawDataArray& destination_) const{
  if( _columns_ != nullptr ){
    _columns_->visit(index_, _row_, [&](const auto& value_){ destination_.writeRawData(value_); });
    return;
  }
  const auto* value = _varList_[index_].get().getPlaceHolderPtr();
  destination_.writeMemoryContent(value->getVariableAddress(), value->getVariableSize());
}
size_t VariableCollection::getStorageSize() const{
  size_t bytes = _varList_.capacity() * sizeof(VariableHolder);
  for( const auto& variable : _varList_ ){
    if( variable.get().getPlaceHolderPtr() != nullptr ){ bytes += variable.get().getStoredSize(); }
  }
  if( _columns_ != nullptr ){
    for( size_t i = 0; i < _columns_->columns.size(); ++i ){
      bytes += _columns_->visit(i, _row_, [](const auto& value_){ return sizeof(value_); });
    }
  }
  return bytes;
}

void VariableCollection::setVarNameList( const std::vector<std::string> &nameListPtr_ ){
  _columns_.reset();
  _nameListPtr_ = &nameListPtr_;
  _varList_.clear();
  _varList_.resize(_nameListPtr_->size());
}

int VariableCollection::findVarIndex( const std::string& leafName_, bool throwIfNotFound_) const{
  LogThrowIf(_nameListPtr_ == nullptr, "Can't " << __METHOD_NAME__ << " while _commonLeafNameListPtr_ is empty.");
  int out{GenericToolbox::findElementIndex(leafName_, *_nameListPtr_)};
  LogThrowIf(throwIfNotFound_ and out == -1, leafName_ << " not found in: " << GenericToolbox::toString(*_nameListPtr_));
  return out;
}
const VariableHolder& VariableCollection::fetchVariable( const std::string& name_) const{
  LogThrowIf(name_.empty(), "Can't fetch variable with empty name.");
  int index = this->findVarIndex(name_, true);
  return getVarList()[index];
}
VariableHolder& VariableCollection::fetchVariable( const std::string& name_){
  int index = this->findVarIndex(name_, true);
  return getVarList()[index];
}

// bin tools
bool VariableCollection::isInBin(const Bin& bin_) const{
  return std::all_of(
      bin_.getEdgesList().begin(), bin_.getEdgesList().end(),
      [&](const Bin::Edges& edges_){
        return bin_.isBetweenEdges(
            edges_,
            ( edges_.varIndexCache != -1 ?
              getDouble(edges_.varIndexCache):    // use directly the index if available
              getDouble(findVarIndex(edges_.varName)) // look for the name otherwise
            )
        );
      }
  );
}
int VariableCollection::findBinIndex( const std::vector<Bin>& binList_) const{
  if( binList_.empty() ){ return -1; }

  auto dialItr = std::find_if(
      binList_.begin(), binList_.end(),
      [&](const Bin& bin_){ return this->isInBin(bin_); }
  );

  if ( dialItr == binList_.end() ){ return -1; }
  return int( std::distance( binList_.begin(), dialItr ) );
}

// printout
std::string VariableCollection::getSummary() const{
  std::stringstream ss;
  const auto size = _columns_ != nullptr ? _columns_->columns.size() : _varList_.size();
  for( size_t iVar = 0; iVar < size; ++iVar ){
    if( not ss.str().empty() ){ ss << std::endl; }
    ss << "  { name: " << _nameListPtr_->at(iVar);
    ss << ", value: " << getValue(iVar);
    ss << " }";
  }
  return ss.str();
}
