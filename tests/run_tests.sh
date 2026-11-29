#!/bin/sh
# PC tests: protocol reassembly, split equivalence, and agreement with Python.
#   tests/run_tests.sh stories260K tok512.bin [steps]
set -e
cd "$(dirname "$0")/.."
name=$1
python3 -I python/export.py "$name" "$2" ${3:-}
FLAGS="-O2 -Wall -Wextra -fsanitize=address,undefined"
g++ $FLAGS -Ifirmware/split/lib/link tests/protocol_test.cpp -o build/protocol_test
build/protocol_test
g++ $FLAGS -Ifirmware/engine/lib/tinylm -I"build/$name" tests/host_main.cpp \
    firmware/engine/lib/tinylm/tinylm.cpp -o "build/host_test_$name"
ASAN_OPTIONS=detect_leaks=0 "build/host_test_$name" "build/$name.tlm" > "build/host_$name.log"
python3 -I python/compare.py "build/$name.ref.json" "build/host_$name.log"
