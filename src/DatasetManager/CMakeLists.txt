#
# Define the data set manager lib
# This lib handles how data is loaded from the input root files to the samples and parameters
#
set( LIB_NAME GundamDatasetManager )

set( SRCFILES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DatasetDefinitionTemplate.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DatasetManager.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/LoaderUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DatasetDefinition.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DataDispenser.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DatasetTreeChain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/DataDispenserUtils.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/EventVarTransform.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/src/EventVarTransformLib.cpp
    )

set(HEADERS
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DatasetDefinitionTemplates.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DatasetManager.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/LoaderUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DatasetDefinition.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DataDispenser.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DatasetTreeChain.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/DataDispenserUtils.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/EventVarTransform.h
    ${CMAKE_CURRENT_SOURCE_DIR}/include/EventVarTransformLib.h
)

if( USE_STATIC_LINKS )
  add_library( ${LIB_NAME} STATIC ${SRCFILES} )
else()
  add_library( ${LIB_NAME} SHARED ${SRCFILES} )
endif()

target_include_directories(${LIB_NAME} BEFORE PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries( ${LIB_NAME}
    PUBLIC
    GundamPropagator
)

#set_target_properties(${LIB_NAME} PROPERTIES VERSION "${GUNDAM_VERSION_STRING}")

install( TARGETS ${LIB_NAME} DESTINATION lib )
#Can uncomment this to install the headers... but is it really neccessary?
# install(FILES ${HEADERS} DESTINATION include)

if(TARGET ROOT::ROOTNTuple AND ROOT_VERSION VERSION_GREATER_EQUAL 6.36)
  target_compile_definitions(${LIB_NAME} PRIVATE GUNDAM_HAS_RNTUPLE)
  target_link_libraries(${LIB_NAME} PRIVATE ROOT::ROOTNTuple)
endif()
