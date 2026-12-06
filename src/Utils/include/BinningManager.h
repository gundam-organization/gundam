#ifndef GUNDAM_BINNING_MANAGER_H
#define GUNDAM_BINNING_MANAGER_H

#include "Bin.h"

#include <memory>
#include <unordered_map>
#include <vector>

using Binning = std::vector<Bin>;
using BinningId = std::size_t;
inline constexpr BinningId invalidBinningId = static_cast<BinningId>(-1);

[[nodiscard]] Binning bindBinningVariables(const Binning& bins_, const std::vector<std::string>& variableNames_);

struct BinningReference{
  BinningId id{invalidBinningId};
  std::shared_ptr<const Binning> bins;
};

class BinningManager{
public:
  [[nodiscard]] BinningReference registerBinning(std::shared_ptr<const Binning> bins_);
  [[nodiscard]] const Binning& getBinning(BinningId id_) const{ return *_binnings_.at(id_); }
  [[nodiscard]] std::size_t size() const{ return _binnings_.size(); }

private:
  std::vector<std::shared_ptr<const Binning>> _binnings_;
  std::unordered_multimap<std::size_t, BinningId> _idsByHash_;
};

#endif
