#ifndef GUNDAM_BACKEND_ENGINE_LAYOUT_H
#define GUNDAM_BACKEND_ENGINE_LAYOUT_H

#include "EngineBindings.h"
#include "EngineView.h"

class LikelihoodInterface;

namespace Backends {
  struct NativeDialProgramModel;

  struct EngineLayout {
    EngineView view{};
    EngineBindings bindings{};

    void clear();
    void build(LikelihoodInterface& likelihoodInterface_, NativeDialProgramModel* nativePrograms_ = nullptr,
               bool allowCompositeOutputs_ = false);
    [[nodiscard]] bool empty() const { return view.empty() and bindings.empty(); }
  };

}

#endif // GUNDAM_BACKEND_ENGINE_LAYOUT_H
