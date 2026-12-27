execute_process(COMMAND "${GIT}" rev-parse --path-format=absolute --git-common-dir
    OUTPUT_VARIABLE common OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
set(directory "${common}/sandbrain-hooks")
file(MAKE_DIRECTORY "${directory}")
file(INSTALL "${CHECKER}" DESTINATION "${directory}" TYPE PROGRAM RENAME pre-commit.next)
file(RENAME "${directory}/pre-commit.next" "${directory}/pre-commit")
execute_process(COMMAND "${GIT}" config --local core.hooksPath "${directory}"
    COMMAND_ERROR_IS_FATAL ANY)
message(STATUS "Enabled native duplicate checks in ${directory}")
