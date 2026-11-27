cmake_minimum_required(VERSION 3.25)

execute_process(COMMAND "${arcmesh}" bench --suite gpu_kernels --json
    RESULT_VARIABLE result OUTPUT_VARIABLE report ERROR_VARIABLE stderr)
if(NOT result STREQUAL "0")
    message(FATAL_ERROR "GPU benchmarks failed (exit ${result}):\n${report}\n${stderr}")
endif()

string(JSON status GET "${report}" status)
string(JSON backend GET "${report}" device backend)
string(JSON owned GET "${report}" memory owned_bytes)
string(JSON case_count LENGTH "${report}" cases)
string(JSON sample_count GET "${report}" samples_per_case)
if(NOT status STREQUAL "ok" OR NOT backend STREQUAL "level_zero" OR NOT owned EQUAL 0 OR
   NOT case_count EQUAL 9 OR sample_count LESS 1)
    message(FATAL_ERROR "Invalid Level Zero benchmark report:\n${report}")
endif()

set(expected
    copy_h2d/sycl_usm copy_d2h/sycl_usm copy_d2d/sycl_usm
    reduce_sum/sycl_reduction inclusive_scan/sycl_group_scan
    block_transform/sycl_scalar block_transform/esimd_block32
    gemm/sycl_fp32 gemm/joint_matrix_fp16_fp32)
foreach(index RANGE 0 8)
    string(JSON name GET "${report}" cases ${index} name)
    string(JSON implementation GET "${report}" cases ${index} implementation)
    string(JSON passed GET "${report}" cases ${index} passed)
    string(JSON checked GET "${report}" cases ${index} checked_values)
    string(JSON samples LENGTH "${report}" cases ${index} samples)
    string(JSON device_ns GET "${report}" cases ${index} device_p50_ns)
    string(JSON wall_ns GET "${report}" cases ${index} wall_p50_ns)
    set(key "${name}/${implementation}")
    if(NOT passed OR checked LESS 1 OR NOT samples EQUAL sample_count OR
       device_ns LESS 1 OR wall_ns LESS 1 OR NOT key IN_LIST expected)
        message(FATAL_ERROR "Missing CPU parity or profiling for ${key}.")
    endif()
    list(REMOVE_ITEM expected "${key}")
endforeach()
