cmake_minimum_required(VERSION 3.16)
project(NoiseLab4 LANGUAGES CXX)

add_library(WorldPitch STATIC
    third_party/world/common.cpp
    third_party/world/dio.cpp
    third_party/world/fft.cpp
    third_party/world/matlabfunctions.cpp
    third_party/world/stonemask.cpp
)
target_include_directories(WorldPitch PUBLIC third_party/world)

add_executable(NoiseLab WIN32 Identifier.cpp)
set_target_properties(NoiseLab PROPERTIES
    OUTPUT_NAME "NoiseLab4"
    CXX_STANDARD 17
    CXX_STANDARD_REQUIRED YES
    CXX_EXTENSIONS NO
)
target_compile_definitions(NoiseLab PRIVATE UNICODE _UNICODE)
target_link_libraries(NoiseLab PRIVATE WorldPitch ole32 uuid comctl32 shell32)

if(MSVC)
    target_compile_options(NoiseLab PRIVATE /W4 /utf-8)
elseif(MINGW)
    target_compile_options(NoiseLab PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(NoiseLab PRIVATE -municode -static)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(NoiseLabSignalTests SignalTests.cpp)
    target_compile_features(NoiseLabSignalTests PRIVATE cxx_std_17)
    target_link_libraries(NoiseLabSignalTests PRIVATE WorldPitch)
    if(MSVC)
        target_compile_options(NoiseLabSignalTests PRIVATE /W4 /utf-8)
    elseif(MINGW)
        target_compile_options(NoiseLabSignalTests PRIVATE -Wall -Wextra -Wpedantic)
        target_link_options(NoiseLabSignalTests PRIVATE -static)
    endif()
    add_test(NAME signal-math COMMAND NoiseLabSignalTests)
endif()
