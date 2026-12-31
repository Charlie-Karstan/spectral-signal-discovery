set(work "${CMAKE_CURRENT_BINARY_DIR}/analyze-test")
file(REMOVE_RECURSE "${work}")
file(MAKE_DIRECTORY "${work}")

set(x "${work}/X.csv")
set(y "${work}/Y.csv")
file(WRITE "${x}" "a,b\n1,1\n1,1\n1,-1\n1,-1\n-1,1\n-1,1\n-1,-1\n-1,-1\n")
file(WRITE "${y}" "c,d\r\n1,1\r\n1,-1\r\n1,1\r\n1,-1\r\n-1,1\r\n-1,-1\r\n-1,1\r\n-1,-1\r\n")

execute_process(COMMAND "${ANALYZE}" "${x}" "${y}" --header --output "${work}/silent"
    RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT result EQUAL 0 OR NOT out STREQUAL "" OR NOT err STREQUAL "" OR EXISTS "${work}/silent")
    message(FATAL_ERROR "Analysis should be silent by default: ${out}${err}")
endif()

execute_process(COMMAND "${ANALYZE}" "${x}" "${y}" --header --method monte-carlo
    --report summary,spectrum --output "${work}/report" --terminal
    RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if(NOT result EQUAL 0 OR NOT out MATCHES "Retained components: *1 / 2")
    message(FATAL_ERROR "Monte Carlo analysis did not select the known direction: ${out}${err}")
endif()
file(GLOB reports RELATIVE "${work}/report" "${work}/report/*")
if(NOT reports STREQUAL "spectrum.csv;summary.csv")
    message(FATAL_ERROR "Unexpected reports: ${reports}")
endif()
file(READ "${work}/report/summary.csv" summary)
if(NOT summary MATCHES "\n8,2,2,monte-carlo,2,[^,]+,1,[^,]+,0\\.0025[^,]*,[0-9]")
    message(FATAL_ERROR "Unexpected summary: ${summary}")
endif()

file(WRITE "${work}/valid.csv" "1\n2\n3\n4\n")
foreach(bad IN ITEMS "1,2\n3,\n" "1,2\nnan,6\n" "1,2\n3,4\n5,6\n")
    file(WRITE "${work}/bad.csv" "${bad}")
    execute_process(COMMAND "${ANALYZE}" "${work}/bad.csv" "${work}/valid.csv"
        --report summary --output "${work}/invalid"
        RESULT_VARIABLE result OUTPUT_QUIET ERROR_VARIABLE err)
    if(result EQUAL 0 OR NOT err MATCHES "Analysis failed" OR EXISTS "${work}/invalid")
        message(FATAL_ERROR "Invalid inputs must fail before writing reports")
    endif()
endforeach()
