#!/usr/bin/env bash
# Run from the repository root on Jetson with the parity environment active.
set -eu -o pipefail
if [[ $# != 3 ]]; then
    echo "Usage: bash $0 SANITIZED_MODULE HARDENED_MODULE NEW_EVIDENCE_DIRECTORY" >&2
    exit 2
fi
san=$(realpath -e "$1")
normal=$(realpath -e "$2")
out=$(realpath -m "$3")
mkdir -m 700 "$out"
py=${PYTHON:-python}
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
    dpkg-query -W 'nvidia-l4t-*' 'libnvinfer*'
    printf 'sensor=%s sensor_id=%s preload=%s:%s\n' "$IMX_CAMERA_SENSOR" "$IMX_CAMERA_SENSOR_ID" "$asan" "$cpp"
    sha256sum "$san" "$normal" "$asan" "$cpp" "$vendor"
} > "$out/environment.txt"
for mode in san normal; do
    binary=${!mode}
    readelf -ldW "$binary" > "$out/$mode.elf"
    ldd "$binary" > "$out/$mode.ldd"
done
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
    local -a settings=("LD_DEBUG=libs" "LD_DEBUG_OUTPUT=$out/$name.loader")
    if [[ $name != hardened-parity ]]; then
        settings+=("LD_PRELOAD=$asan:$cpp" "ASAN_OPTIONS=symbolize=1:halt_on_error=1:alloc_dealloc_mismatch=1"
                   "UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1")
    fi
    timeout -k 10s 180s env -u LD_PRELOAD -u ASAN_OPTIONS -u UBSAN_OPTIONS \
        "${settings[@]}" "$py" -u "$@" > "$out/$name.log" 2>&1 || status=$?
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
assert pathlib.Path(module.__file__).resolve() == path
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
exit "$failed"
