execute_process(
    COMMAND "${arcmesh}" doctor --json
    RESULT_VARIABLE result
    OUTPUT_VARIABLE report
    ERROR_VARIABLE stderr
)
message(STATUS "${report}")
if(stderr)
    message(STATUS "${stderr}")
endif()

string(JSON schema GET "${report}" schema_version)
string(JSON status GET "${report}" status)
if(NOT schema EQUAL 1)
    message(FATAL_ERROR "Unexpected doctor report schema: ${schema}")
endif()

if(mode STREQUAL "opencl_only")
    string(JSON selected_type TYPE "${report}" selected_device)
    string(JSON probe_type TYPE "${report}" probe)
    if(NOT result STREQUAL "1" OR NOT status STREQUAL "no_target_device" OR
       NOT selected_type STREQUAL "NULL" OR NOT probe_type STREQUAL "NULL")
        message(FATAL_ERROR "Doctor should fail without selecting an OpenCL device.")
    endif()
    return()
endif()

if(NOT result STREQUAL "0" OR NOT status STREQUAL "ok")
    message(FATAL_ERROR "Level Zero doctor failed (exit ${result}).")
endif()
string(JSON selected GET "${report}" selected_device)
string(JSON backend GET "${report}" devices ${selected} backend)
string(JSON vendor GET "${report}" devices ${selected} vendor_id)
string(JSON device GET "${report}" devices ${selected} device_id)
string(JSON address GET "${report}" devices ${selected} pci_address)
string(JSON memory GET "${report}" devices ${selected} global_memory_bytes)
string(JSON expected GET "${report}" probe expected_value)
string(JSON actual GET "${report}" probe actual_value)
string(JSON duration GET "${report}" probe kernel_ns)
if(NOT backend STREQUAL "level_zero" OR NOT vendor EQUAL 0x8086 OR
   NOT device EQUAL 0x56a0 OR address STREQUAL "" OR memory LESS 16106127360 OR
   NOT expected EQUAL 12345 OR NOT actual EQUAL expected OR duration LESS_EQUAL 0)
    message(FATAL_ERROR "Expected an A770 on Level Zero and a profiled device-to-host result.")
endif()
