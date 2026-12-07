# Build parallelism limits for ~16 GiB hosts.
# One nvcc/ptxas translation unit routinely peaks at 2–4+ GiB; unbounded -j OOMs the machine.
set(BATTERY_SIM_COMPILE_JOBS "2" CACHE STRING "Max concurrent host C++ compiles")
set(BATTERY_SIM_CUDA_COMPILE_JOBS "1" CACHE STRING "Max concurrent CUDA compiles (ptxas-heavy)")

if(CMAKE_GENERATOR MATCHES "Ninja")
    set_property(GLOBAL PROPERTY JOB_POOLS
        battery_cpp_compile=${BATTERY_SIM_COMPILE_JOBS}
        battery_cuda_compile=${BATTERY_SIM_CUDA_COMPILE_JOBS})
    # Default every compile into the small C++ pool unless a source opts into CUDA.
    set(CMAKE_JOB_POOL_COMPILE battery_cpp_compile)
    set(CMAKE_JOB_POOL_LINK battery_cpp_compile)
endif()

# Helper used by targets that compile .cu files.
macro(battery_sim_limit_cuda_sources target)
    if(CMAKE_GENERATOR MATCHES "Ninja")
        get_target_property(_battery_sources ${target} SOURCES)
        if(_battery_sources)
            foreach(_battery_src IN LISTS _battery_sources)
                if(_battery_src MATCHES "\\.cu$")
                    set_source_files_properties("${_battery_src}" PROPERTIES
                        JOB_POOL_COMPILE battery_cuda_compile)
                endif()
            endforeach()
        endif()
    endif()
endmacro()
