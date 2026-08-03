# Build only the operator tests requested through -DTEST_NAMES=op1;op2.
if(NOT TEST_NAMES)
    message(STATUS "No TEST_NAMES supplied; no operator tests will be built")
    return()
endif()

foreach(test_name IN LISTS TEST_NAMES)
    if(EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${test_name}/CMakeLists.txt)
        add_subdirectory(${test_name})
    else()
        message(WARNING "Requested test '${test_name}' does not exist")
    endif()
endforeach()
