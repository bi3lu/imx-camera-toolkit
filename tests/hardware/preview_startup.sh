#!/usr/bin/env bash
# Run from the repository root with a local geckodriver and the Jetson test venv.
set -euo pipefail
umask 077
[[ ${IMX_MCP_INFERENCE_HARDWARE:-} == 1 ]]
[[ ${IMX_MCP_DISPLAY_KIND:-} == desktop || ${IMX_MCP_DISPLAY_KIND:-} == xvfb ]]
root=$(mktemp -d "${IMX_MCP_EVIDENCE_DIR:?}/startup.XXXXXX")
echo "$root"
failed=0
for mode in hls interactive headless; do
  mkdir "$root/$mode"
  test=test_shared_demo_browser_playback
  if [[ $mode == hls ]]; then
    test=test_shared_demo_with_active_hls
  fi
  export IMX_MCP_BROWSER_MODE="$mode"
  for attempt in cold warm; do
    export IMX_MCP_STARTUP_ATTEMPT="$attempt"
    export IMX_MCP_EVIDENCE_DIR="$root/$mode/$attempt"
    dir=$IMX_MCP_EVIDENCE_DIR
    mkdir "$dir"
    cmd=(python -m pytest -v -s -ra --no-cov --junitxml="$dir/test.xml"
      "tests/hardware/test_mcp_inference_jetson.py::$test")
    printf '%q ' "${cmd[@]}" > "$dir/command.txt"
    status=0
    "${cmd[@]}" > "$dir/test.log" 2>&1 || status=$?
    echo "$status" > "$dir/test.exit"
    echo "$mode $attempt pytest exit $status"
    if (( status != 0 )) || [[ ! -f $dir/reopened ]]; then
      failed=1
    fi
  done
done
exit "$failed"
