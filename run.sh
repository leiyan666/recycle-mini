#!/bin/sh
set -eu
cd "$(dirname "$0")"
PYTHON=${RECYCLE_PYTHON:-.venv/bin/python}
if [ "$(uname)" = Darwin ]; then
    sdk_libs=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/gstreamer_libs/lib")')
    if [ -f "$sdk_libs/libglib-2.0.0.dylib" ]; then
        python_lib=$("$PYTHON" -c 'import pathlib, sysconfig; directory = pathlib.Path(sysconfig.get_config_var("LIBDIR") or "/nonexistent"); library = sysconfig.get_config_var("LDLIBRARY") or ""; print(directory if library.endswith(".dylib") and (directory / library).is_file() else "")')
        export DYLD_LIBRARY_PATH="$sdk_libs${python_lib:+:$python_lib}${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
    fi
fi
exec "$PYTHON" "$@"
