cmake_minimum_required(VERSION 3.24)
include("${CMAKE_CURRENT_LIST_DIR}/Platform.cmake")
if(NOT IS_ABSOLUTE "${RUNTIME_DIR}" OR NOT IS_ABSOLUTE "${WORK_DIR}")
  message(FATAL_ERROR "Set RUNTIME_DIR and WORK_DIR to absolute paths")
endif()
if(EXISTS "${RUNTIME_DIR}")
  message(FATAL_ERROR "RUNTIME_DIR must be a new directory: ${RUNTIME_DIR}")
endif()
file(MAKE_DIRECTORY "${WORK_DIR}")
set(archive "cpython-${python_version}+${python_release}-${python_triple}-install_only_stripped.tar.gz")
set(download "${WORK_DIR}/${archive}")
if(NOT EXISTS "${download}")
  string(REPLACE "+" "%2B" url_name "${archive}")
  find_program(CURL_EXECUTABLE NAMES curl REQUIRED)
  execute_process(COMMAND "${CURL_EXECUTABLE}" --fail --silent --show-error
    --location --proto "=https" --proto-redir "=https" --retry 3 --max-time 240
    --output "${download}.part"
    "https://github.com/astral-sh/python-build-standalone/releases/download/${python_release}/${url_name}"
    COMMAND_ERROR_IS_FATAL ANY)
  file(SHA256 "${download}.part" actual)
  if(NOT actual STREQUAL python_sha)
    message(FATAL_ERROR "Embedded Python archive SHA-256 mismatch")
  endif()
  file(RENAME "${download}.part" "${download}")
endif()
file(SHA256 "${download}" actual)
if(NOT actual STREQUAL python_sha)
  message(FATAL_ERROR "Cached Python archive SHA-256 mismatch: ${download}")
endif()

set(extract "${RUNTIME_DIR}.staging")
if(EXISTS "${extract}")
  message(FATAL_ERROR "Runtime staging directory already exists: ${extract}")
endif()
file(ARCHIVE_EXTRACT INPUT "${download}" DESTINATION "${extract}")
set(python "${extract}/python/${python_path}")
execute_process(COMMAND "${python}" -I -B -m pip --isolated install
  --index-url https://pypi.org/simple --no-cache-dir --disable-pip-version-check
  --no-compile --only-binary=:all: --require-hashes -r "${project_root}/requirements-release.txt"
  COMMAND_ERROR_IS_FATAL ANY)
execute_process(COMMAND "${python}" -I -B -m pip --isolated check COMMAND_ERROR_IS_FATAL ANY)
file(RENAME "${extract}/python" "${RUNTIME_DIR}")
file(REMOVE_RECURSE "${extract}")
