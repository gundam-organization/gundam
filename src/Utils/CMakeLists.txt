set(SRCFILES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/GundamGlobals.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/BinSet.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/Bin.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/BinningManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/GundamGreetings.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/ConfigUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/FormulaUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/FormulaEvaluator.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/GundamUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/RootUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/GundamApp.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/GundamOutputManager.cpp
    )

set(HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/WorkerBuffer.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DeviceMath/SharedSurface.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DeviceMath/SharedSplineCommon.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DeviceMath/SharedSplineCompact.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DeviceMath/SharedSplineUniform.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DeviceMath/SharedSplineMonotonic.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/CalculateGeneralSpline.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/CalculateMonotonicSpline.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/CalculateUniformSpline.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/Bin.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/BinningManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/BinSet.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamGlobals.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamGreetings.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/VariableDictionary.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/ConfigUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/PoissonDeviance.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/FormulaUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/FormulaEvaluator.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamApp.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamOutputManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/GundamBacktrace.h
    )


set( UTILS_HEADERS ${HEADERS} )

#ROOT_GENERATE_DICTIONARY(
#        GundamUtilsDict
#        ${HEADERS}
#        LINKDEF
#        ${CMAKE_CURRENT_SOURCE_DIR}/UtilsLinkDef.h
#)

# TODO: dont do that -> shared lib only
#list(APPEND SRCFILES GundamUtilsDict.cxx)

if( USE_STATIC_LINKS )
  add_library( GundamUtils STATIC ${SRCFILES})
else()
  add_library( GundamUtils SHARED ${SRCFILES})
endif()

add_dependencies( GundamUtils preBuildVersionCheck )
include_directories( ${CMAKE_BINARY_DIR}/generated/ ) # version header

set(showLogsMacro "${CMAKE_CURRENT_SOURCE_DIR}/macros/showLogs.C")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${showLogsMacro}")
file(READ "${showLogsMacro}" SHOW_LOGS_SOURCE)
configure_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/macros/ShowLogsSource.h.in"
  "${CMAKE_CURRENT_BINARY_DIR}/ShowLogsSource.h"
  @ONLY
)
target_include_directories(GundamUtils PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")

# Make sure the current directories are available for the later
# compilation.
target_include_directories( GundamUtils BEFORE PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_BINARY_DIR}/generated
)

# Installed JSON packages expose system includes through their imported target.
# ROOT also bundles nlohmann/json.hpp: explicitly order the selected JSON first
# even when both dependencies use system includes. Propagate this order to all
# GUNDAM consumers, including installations using the root-config fallback.
target_include_directories( GundamUtils SYSTEM BEFORE PUBLIC
  "$<TARGET_PROPERTY:nlohmann_json::nlohmann_json,INTERFACE_INCLUDE_DIRECTORIES>"
)
target_include_directories( GundamUtils SYSTEM PUBLIC ${ROOT_INCLUDE_DIRS} )

target_link_libraries( GundamUtils PUBLIC nlohmann_json::nlohmann_json GenericToolbox::GenericToolbox SimpleCppLogger ${ROOT_LIBRARIES} yaml-cpp::yaml-cpp GundamCmdLineParser)
install( TARGETS GundamUtils DESTINATION lib )

#Can uncomment this to install the headers... but is it really neccessary?
#install(FILES ${HEADERS} DESTINATION include)


#install(
#        FILES
#        ${CMAKE_CURRENT_BINARY_DIR}/libGundamUtilsDict_rdict.pcm
#        ${CMAKE_CURRENT_BINARY_DIR}/libGundamUtilsDict.rootmap
#        DESTINATION
#        ${CMAKE_INSTALL_PREFIX}/lib
#        COMPONENT
#        libraries
#)
