#!/usr/bin/env bash
# Run from the repository root on Jetson with the parity environment active.
set -eu -o pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash $0 SANITIZED_MODULE HARDENED_MODULE NEW_EVIDENCE_DIRECTORY" >&2
    exit 2
fi
umask 077
unset LD_PRELOAD ASAN_OPTIONS LSAN_OPTIONS UBSAN_OPTIONS
san=$(realpath -e "$1")
normal=$(realpath -e "$2")
out=$(realpath -m "$3")
mkdir -m 700 "$out"
py=$(command -v "${PYTHON:-python}")
cc=${CC:-gcc}
asan=$(realpath -e "$("$cc" -print-file-name=libasan.so)")
cpp=$(realpath -e "$("$cc" -print-file-name=libstdc++.so)")
vendor=/usr/lib/aarch64-linux-gnu/nvidia/libnvfnet.so
export IMX_TENSORRT_INTEGRATION=1
: "${IMX_CAMERA_SENSOR:?Set IMX_CAMERA_SENSOR to the connected sensor model}"
export IMX_CAMERA_SENSOR_ID=${IMX_CAMERA_SENSOR_ID:-0}

{
    git rev-parse HEAD
    tr -d '\0' < /proc/device-tree/model
    echo
    cat /etc/nv_tegra_release
    "$cc" --version
    /usr/local/cuda/bin/nvcc --version
    cmake --version
    "$cc" -dumpmachine
    "$py" -VV
    "$py" -c 'import sys; print(sys.executable)'
    "$py" -c 'from importlib.metadata import version; print("onnxruntime", version("onnxruntime"))'
    dpkg-query -W libc6 'libasan*' libstdc++6
    dpkg-query -W 'nvidia-l4t-*' 'libnvinfer*'
    printf 'sensor=%s sensor_id=%s preload=%s:%s\n' "$IMX_CAMERA_SENSOR" "$IMX_CAMERA_SENSOR_ID" "$asan" "$cpp"
    sha256sum "$py" "$san" "$normal" "$asan" "$cpp" "$vendor"
} > "$out/environment.txt"
sha256sum "$san" "$normal" > "$out/modules.sha256"
if [[ $(cut -d ' ' -f1 "$out/modules.sha256" | sort -u | wc -l) != 2 ]]; then
    echo "Expected distinct extension binaries" >&2
    exit 2
fi
for mode in san normal; do
    binary=${!mode}
    readelf -ldW "$binary" > "$out/$mode.elf"
    ldd "$binary" > "$out/$mode.ldd"
    if grep -F 'not found' "$out/$mode.ldd"; then exit 2; fi
    grep -Eq 'GNU_STACK[[:space:]].*[[:space:]]RW[[:space:]]' "$out/$mode.elf"
done
grep -F GNU_RELRO "$out/normal.elf" >/dev/null
grep -Eq 'BIND_NOW|FLAGS_1.*NOW' "$out/normal.elf"
for runtime in libasan libubsan; do
    grep -F "Shared library: [$runtime." "$out/san.elf" >/dev/null
    if grep -F "Shared library: [$runtime." "$out/normal.elf" >/dev/null; then
        echo "Hardened control unexpectedly links $runtime" >&2
        exit 2
    fi
done

failed=0
probe() {
    local name=$1 status=0
    shift
    local -a settings=("LD_DEBUG=libs,files" "LD_DEBUG_OUTPUT=$out/$name.loader")
    if [[ $name != hardened-parity ]]; then
        settings+=("LD_PRELOAD=$asan:$cpp" "ASAN_OPTIONS=detect_leaks=1:symbolize=1:halt_on_error=1:alloc_dealloc_mismatch=1"
                   "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
    fi
    # Record the Python PID before exec so plugin scanners cannot supply its trace.
    timeout -k 10s 180s bash -c 'echo "$$" > "$1"; shift; exec env "$@"' \
        probe "$out/$name.pid" "${settings[@]}" "$py" -u "$@" \
        > "$out/$name.log" 2>&1 || status=$?
    printf '%s\t%s\n' "$name" "$status" | tee -a "$out/status.tsv"
    if [[ $status != 0 ]]; then failed=1; fi
}

# Preload the exact extension under its production import name for this process.
load_module='
import importlib.util, pathlib, sys
name = "imx_camera_toolkit._internal.inference._cuda_interop"
path = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location(name, path)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
if pathlib.Path(module.__file__).resolve() != path:
    raise RuntimeError("unexpected extension path")
print(module.__file__, flush=True)
'
# A skipped pytest item may return zero. Require a completed passing item as well.
run_test='
import pytest, sys
from xml.etree import ElementTree
report, node = sys.argv[-2:]
status = pytest.main(["-v", "-s", "--no-cov", "--junitxml=" + report, node])
if status:
    sys.exit(status)
cases = ElementTree.parse(report).findall(".//testcase")
sys.exit(0 if len(cases) == 1 and all(cases[0].find(tag) is None for tag in ("skipped", "failure", "error")) else 1)
'
parity=tests/integration/test_tensorrt_onnx_parity.py::test_tensorrt_and_onnx_runtime_boxes_match_for_one_nvmm_frame
probe interpreter -c 'pass'
probe onnx-import -c 'import onnxruntime; print(onnxruntime.__version__)'
probe bridge-import -c "$load_module" "$san"
probe vendor-only -c 'import ctypes, sys; lib = ctypes.CDLL(sys.argv[1])' "$vendor"
probe capture-close -c "$run_test" "$out/capture.xml" \
    'tests/hardware/test_gpu_capture.py::test_physical_sensor_delivers_nvmm_at_30_fps[1280-720]'
probe instrumented-parity -c "$load_module$run_test" "$san" "$out/instrumented.xml" "$parity"
probe hardened-parity -c "$load_module$run_test" "$normal" "$out/hardened.xml" "$parity"
sha256sum -c "$out/modules.sha256" || failed=1
"$py" tests/hardware/native_teardown.py "$out" "$asan" "$cpp" || failed=1
exit "$failed"
