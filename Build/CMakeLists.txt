cmake_minimum_required(VERSION 3.20)
project(SandbrainHooks LANGUAGES CXX)
find_package(Git REQUIRED)
find_path(PCRE_HEADERS pcre2.h REQUIRED)
find_library(PCRE_LIBRARY pcre2-8 REQUIRED)
find_path(JSON_HEADERS json-c/json.h REQUIRED)
find_library(JSON_LIBRARY json-c REQUIRED)
add_executable(pre-commit duplicates.cpp)
target_compile_features(pre-commit PRIVATE cxx_std_20)
target_include_directories(pre-commit PRIVATE "${PCRE_HEADERS}" "${JSON_HEADERS}")
target_link_libraries(pre-commit PRIVATE "${PCRE_LIBRARY}" "${JSON_LIBRARY}")

# All linked worktrees share one private install. Running a stock build has no
# effect on Git. Only the explicit install-hook target changes repository config.
add_custom_target(install-hook
  COMMAND "${CMAKE_COMMAND}" "-DGIT=${GIT_EXECUTABLE}"
          "-DCHECKER=$<TARGET_FILE:pre-commit>" -P "${CMAKE_CURRENT_SOURCE_DIR}/InstallHook.cmake"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/.."
  DEPENDS pre-commit
  VERBATIM)

include(CTest)
if(BUILD_TESTING)
  add_test(NAME staged-index COMMAND "${CMAKE_COMMAND}" "-DGIT=${GIT_EXECUTABLE}"
    "-DCHECKER=$<TARGET_FILE:pre-commit>" -P "${CMAKE_CURRENT_SOURCE_DIR}/CheckStaging.cmake")
endif()
