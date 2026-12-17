#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
debug=.build/freefall/app/.build/debug
if [ ! -d "$debug/FreefallClient.build" ]; then
    echo "Run make client first to build the native event poster." >&2
    exit 1
fi
grep -E '/Freefall(Client|Core)\.build/' "$debug/freefall-client.product/Objects.LinkFileList" > .build/focus-objects
swiftc -module-cache-path .build/ModuleCache -I "$debug/Modules" tests/focus/*.swift \
    -Xlinker -filelist -Xlinker .build/focus-objects -o .build/focus-probe
