if(NOT DEFINED arcmesh OR NOT DEFINED image)
    message(FATAL_ERROR "arcmesh and image paths are required")
endif()

execute_process(
    COMMAND "${arcmesh}" image --input "${image}" --json
    RESULT_VARIABLE result
    OUTPUT_VARIABLE output
    ERROR_VARIABLE error)

if(NOT result EQUAL 0)
    message(FATAL_ERROR "arcmesh image failed (${result}): ${error}")
endif()

foreach(pattern "\"schema_version\":1" "\"orientation\":6" "\"stored_width\":4"
                "\"stored_height\":3" "\"width\":3" "\"height\":4" "\"levels\":")
    if(NOT output MATCHES "${pattern}")
        message(FATAL_ERROR "Missing ${pattern} in: ${output}")
    endif()
endforeach()
