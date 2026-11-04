#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 PREPARED_INPUT_DIR OUTPUT_DIR POLICY_PATH" >&2
  exit 2
fi
if ! command -v openshell >/dev/null 2>&1; then
  echo "openshell CLI is required" >&2
  exit 127
fi
if ! command -v rsync >/dev/null 2>&1; then
  echo "rsync is required for incremental OpenShell output synchronization" >&2
  exit 127
fi
if ! command -v ssh >/dev/null 2>&1; then
  echo "ssh is required for incremental OpenShell output synchronization" >&2
  exit 127
fi

input_dir="$(cd "$1" && pwd)"
remote_input="/workspace/experimenter/input/$(basename "$input_dir")"
output_dir="$2"
policy_path="$3"
image="${EXPERIMENTER_IMAGE:-local/experimenter:local}"
sandbox_name="${EXPERIMENTER_SANDBOX_NAME:-exp-$$}"
bridge_url="${EXPERIMENTER_HARBOR_BRIDGE_URL:?Harbor bridge URL is required}"
bridge_provider="${EXPERIMENTER_HARBOR_BRIDGE_PROVIDER:-experimenter-harbor-bridge}"
coding_provider="${EXPERIMENTER_CODING_AGENT_PROVIDER:-}"
policy_mode="${EXPERIMENTER_POLICY_MODE:-strict}"
output_sync_interval="${EXPERIMENTER_OUTPUT_SYNC_INTERVAL:-1800}"
live_output_dir="$output_dir/openshell-live"
optimizer_status_path="/workspace/experimenter/run/.optimizer-status"
optimizer_log_path="/workspace/experimenter/run/optimizer.log"
exec_stream_pid=""
sync_pid=""
sync_worker_child_pid=""
optimizer_completion_confirmed=0
optimizer_started=0
sandbox_created=0
exec_stream_lost=0
final_output_synced=0
final_sync_failed=0
ssh_config_path=""
ssh_host=""

if (( ${#sandbox_name} > 19 )); then
  echo "OpenShell sandbox names are limited to 19 characters: $sandbox_name" >&2
  exit 2
fi
if [[ ! "$sandbox_name" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo "OpenShell sandbox names may contain only letters, digits, underscores, and hyphens: $sandbox_name" >&2
  exit 2
fi
case "$policy_mode" in
  strict)
    ;;
  docker-desktop)
    echo "WARNING: Docker Desktop mode continues without required Landlock enforcement." >&2
    ;;
  *)
    echo "EXPERIMENTER_POLICY_MODE must be strict or docker-desktop" >&2
    exit 2
    ;;
esac
if [[ ! -f "$policy_path" ]]; then
  echo "Run-specific OpenShell policy does not exist: $policy_path" >&2
  exit 2
fi
if [[ ! "$output_sync_interval" =~ ^[1-9][0-9]*$ ]]; then
  echo "EXPERIMENTER_OUTPUT_SYNC_INTERVAL must be a positive number of seconds" >&2
  exit 2
fi

cleanup() {
  local optimizer_state
  if [[ -n "$sync_pid" ]] && kill -0 "$sync_pid" >/dev/null 2>&1; then
    kill "$sync_pid" >/dev/null 2>&1 || true
    wait "$sync_pid" 2>/dev/null || true
  fi
  if [[ -d "$output_dir" ]] && [[ "$final_output_synced" != "1" ]] && [[ "$final_sync_failed" != "1" ]]; then
    sync_output || true
  fi
  rm -rf "$output_dir"/.openshell-live.sync.*
  if [[ "$sandbox_created" != "1" ]]; then
    [[ -z "$ssh_config_path" ]] || rm -f "$ssh_config_path"
    return
  fi
  if [[ "$final_sync_failed" == "1" ]] && \
     [[ ! -f "${EXPERIMENTER_REMOVE_SANDBOX_MARKER:-/dev/null}" ]]; then
    [[ -z "$ssh_config_path" ]] || rm -f "$ssh_config_path"
    return
  fi
  if [[ "${EXPERIMENTER_KEEP_SANDBOX:-0}" == "1" ]] && \
     [[ ! -f "${EXPERIMENTER_REMOVE_SANDBOX_MARKER:-/dev/null}" ]]; then
    [[ -z "$ssh_config_path" ]] || rm -f "$ssh_config_path"
    return
  fi
  if [[ ! -f "${EXPERIMENTER_REMOVE_SANDBOX_MARKER:-/dev/null}" ]] && \
     [[ "$optimizer_started" == "1" ]] && [[ "$optimizer_completion_confirmed" != "1" ]]; then
    optimizer_state="$(probe_optimizer_state)"
    case "$optimizer_state" in
      completed:*|gone)
        ;;
      *)
        echo "Refusing to delete OpenShell sandbox $sandbox_name: Experimenter run is $optimizer_state; inspect or recover it manually." >&2
        [[ -z "$ssh_config_path" ]] || rm -f "$ssh_config_path"
        return
        ;;
    esac
  fi
  openshell sandbox delete "$sandbox_name" >/dev/null 2>&1 || true
  [[ -z "$ssh_config_path" ]] || rm -f "$ssh_config_path"
}
trap cleanup EXIT

probe_optimizer_state() {
  local probe_output
  if ! probe_output="$(
    openshell sandbox exec --name "$sandbox_name" -- \
      /bin/bash -c '
        status_path="$1"
        status=""
        [[ -f "$status_path" ]] && read -r status < "$status_path"
        if [[ "$status" =~ ^[0-9]+$ ]]; then
          printf "experimenter-state:completed:%s\\n" "$status"
        elif /app/.venv/bin/python -c "
import pathlib

needles = (
    b\"experimenter.openshell.inner\",
    b\"experimenter.coding_agent.control\",
)
for command_line in pathlib.Path(\"/proc\").glob(\"[0-9]*/cmdline\"):
    try:
        command = command_line.read_bytes()
        if any(needle in command for needle in needles):
            raise SystemExit(0)
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
raise SystemExit(1)
"; then
          printf "experimenter-state:running\\n"
        elif [[ "$status" == "running" ]]; then
          printf "experimenter-state:incomplete\\n"
        else
          printf "experimenter-state:gone\\n"
        fi
      ' bash "$optimizer_status_path" 2>/dev/null
  )"; then
    printf 'unknown\n'
  elif [[ "$probe_output" =~ experimenter-state:completed:([0-9]+) ]]; then
    printf 'completed:%s\n' "${BASH_REMATCH[1]}"
  elif [[ "$probe_output" =~ experimenter-state:(running|incomplete|gone) ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
  else
    printf 'unknown\n'
  fi
}

surface_optimizer_log_tail() {
  echo "OpenShell Experimenter log tail from $sandbox_name ($optimizer_log_path):" >&2
  if ! openshell sandbox exec --name "$sandbox_name" -- \
    /usr/bin/tail -n 100 "$optimizer_log_path" >&2; then
    echo "WARNING: Could not read the Experimenter log tail from sandbox $sandbox_name." >&2
  fi
}

configure_sync_transport() {
  local directive value
  ssh_config_path="$(mktemp "$output_dir/.openshell-ssh-config.XXXXXX")"
  if ! openshell sandbox ssh-config "$sandbox_name" >"$ssh_config_path"; then
    rm -f "$ssh_config_path"
    ssh_config_path=""
    return 1
  fi
  chmod 600 "$ssh_config_path"
  while read -r directive value _; do
    if [[ "$directive" == "Host" ]] && [[ -n "$value" ]]; then
      ssh_host="$value"
      break
    fi
  done <"$ssh_config_path"
  if [[ -z "$ssh_host" ]]; then
    echo "OpenShell produced an invalid SSH configuration for sandbox $sandbox_name" >&2
    rm -f "$ssh_config_path"
    ssh_config_path=""
    return 1
  fi
}

sync_output() {
  local agents_stats run_stats staging_dir previous_dir sync_started sync_duration
  local remote_shell
  local -a common_args
  sync_started="$SECONDS"
  [[ -n "$ssh_config_path" ]] && [[ -n "$ssh_host" ]] || return 1
  remote_shell="ssh -F \"$ssh_config_path\" -o ConnectTimeout=30"
  common_args=(
    --archive
    --no-owner
    --no-group
    --delay-updates
    --partial
    --partial-dir=.rsync-partial
    --human-readable
    --stats
    --timeout=300
    -e "$remote_shell"
  )
  staging_dir="$(mktemp -d "$output_dir/.openshell-live.sync.XXXXXX")"
  if [[ -d "$live_output_dir" ]]; then
    # Hard links make the preceding checkpoint an efficient copy-on-write base:
    # rsync replaces changed files in the private stage and cannot mutate the
    # published snapshot if either half of the transfer fails.
    if ! cp -al "$live_output_dir/." "$staging_dir/"; then
      rm -rf "$staging_dir"
      return 1
    fi
  fi
  mkdir -p "$staging_dir/eval-and-optimize/agents"

  # Keep top-level candidates that the optimizer has already retired, but mirror
  # mutable candidates exactly so deleted or renamed files do not survive a resume.
  # The staged candidate tree is not visible until its matching run metadata also
  # transfers successfully.
  if ! agents_stats="$(
    rsync "${common_args[@]}" \
      --delete-delay \
      --filter='protect /*/' \
      "$ssh_host:/workspace/agents/" \
      "$staging_dir/eval-and-optimize/agents/" 2>&1
  )"; then
    printf '%s\n' "$agents_stats" >&2
    rm -rf "$staging_dir"
    return 1
  fi

  # Run metadata is written atomically by the optimizer. Delay both file updates
  # and deletions inside the private stage. The separately staged candidate tree
  # is excluded from this root transfer.
  if ! run_stats="$(
    rsync "${common_args[@]}" \
      --delete-delay \
      --exclude=/eval-and-optimize/agents/ \
      "$ssh_host:/workspace/experimenter/run/" \
      "$staging_dir/" 2>&1
  )"; then
    printf '%s\n' "$run_stats" >&2
    rm -rf "$staging_dir"
    return 1
  fi

  # Do not allow TERM/INT to strand the checkpoint between the two renames.
  # A failed promotion restores the preceding complete snapshot.
  previous_dir="$(mktemp -d "$output_dir/.openshell-live.previous.XXXXXX")"
  rmdir "$previous_dir"
  trap '' TERM INT
  if [[ -e "$live_output_dir" ]] && ! mv "$live_output_dir" "$previous_dir"; then
    trap - TERM INT
    rm -rf "$staging_dir"
    return 1
  fi
  if ! mv "$staging_dir" "$live_output_dir"; then
    [[ -e "$live_output_dir" ]] || mv "$previous_dir" "$live_output_dir" 2>/dev/null || true
    trap - TERM INT
    rm -rf "$staging_dir"
    return 1
  fi
  trap - TERM INT
  [[ ! -e "$previous_dir" ]] || rm -rf "$previous_dir"

  sync_duration=$((SECONDS - sync_started))
  printf 'OpenShell incremental output sync completed in %ss\n' "$sync_duration"
  printf '%s\n' "$agents_stats" "$run_stats"
}

sync_output_periodically() {
  local delay_status sync_status
  trap stop_periodic_sync TERM INT
  while true; do
    set +e
    set -m
    sleep "$output_sync_interval" &
    sync_worker_child_pid="$!"
    set +m
    wait "$sync_worker_child_pid"
    delay_status="$?"
    sync_worker_child_pid=""
    set -e
    if (( delay_status != 0 )); then
      echo "WARNING: OpenShell live-output sync delay failed; retrying." >&2
      continue
    fi
    # Capture an individual checkpoint failure without making sync_output an
    # if-condition: Bash would otherwise suppress errexit throughout the function.
    set +e
    set -m
    (
      set -e
      sync_output
    ) &
    sync_worker_child_pid="$!"
    set +m
    wait "$sync_worker_child_pid"
    sync_status="$?"
    sync_worker_child_pid=""
    set -e
    if (( sync_status != 0 )); then
      echo "WARNING: OpenShell live-output sync failed; retrying in $output_sync_interval seconds." >&2
    fi
  done
}

stop_periodic_sync() {
  if [[ -n "$sync_worker_child_pid" ]] && kill -0 "$sync_worker_child_pid" >/dev/null 2>&1; then
    kill -- "-$sync_worker_child_pid" >/dev/null 2>&1 || true
    wait "$sync_worker_child_pid" 2>/dev/null || true
  fi
  rm -rf "$output_dir"/.openshell-live.sync.*
  rm -rf "$live_output_dir/.rsync-partial" "$live_output_dir/eval-and-optimize/agents/.rsync-partial"
  exit 0
}

publish_completed_output() {
  local published_dir staging_dir
  published_dir="$output_dir/eval-and-optimize"
  [[ -d "$live_output_dir/eval-and-optimize" ]] || return 0
  staging_dir="$(mktemp -d "$output_dir/.eval-and-optimize.XXXXXX")"
  rmdir "$staging_dir"
  mv "$live_output_dir/eval-and-optimize" "$staging_dir"
  if ! rm -rf "$published_dir"; then
    mv "$staging_dir" "$live_output_dir/eval-and-optimize" 2>/dev/null || true
    return 1
  fi
  if ! mv "$staging_dir" "$published_dir"; then
    mv "$staging_dir" "$live_output_dir/eval-and-optimize" 2>/dev/null || true
    return 1
  fi
}

create_args=(
  sandbox create
  --name "$sandbox_name"
  --from "$image"
  --policy "$policy_path"
  --output json
  --no-auto-providers
  --provider "$bridge_provider"
  --upload "$input_dir:/workspace/experimenter/input"
  --env "EXPERIMENTER_OPEN_SHELL_RUNTIME=1"
  --env "EXPERIMENTER_CLI_FORMAT=${EXPERIMENTER_CLI_FORMAT:-plain}"
  --env "EXPERIMENTER_CLI_QUIET=${EXPERIMENTER_CLI_QUIET:-0}"
  --env "EXPERIMENTER_HARBOR_BRIDGE_URL=$bridge_url"
  --env "EXPERIMENTER_CODING_AGENT_MANIFEST=$remote_input/run.json"
  --env "EXPERIMENTER_CODING_AGENT_OUTPUT=/workspace/experimenter/run"
)
if [[ -n "$coding_provider" ]]; then
  create_args+=(--provider "$coding_provider")
  create_args+=(--env "EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL=${EXPERIMENTER_CODING_AGENT_INFERENCE_BASE_URL:?Coding inference base URL is required}")
fi
# AutoSaddler uses Codex alongside the optimizer model connections.
for role in ${EXPERIMENTER_MODEL_ROLES:-DEFAULT}; do
  setting="EXPERIMENTER_${role}_PROVIDER"
  if [[ -n "${!setting:-}" ]]; then
    create_args+=(--provider "${!setting}")
  fi
done
# A periodic download is a durable checkpoint, not merely a diagnostic. Upload
# it before a retry so the Experimenter can reopen its persisted run and
# candidates instead of repeating completed rounds after an infrastructure cut.
if [[ -d "$live_output_dir" ]]; then
  # OpenShell preserves a directory's basename on upload. Seed the optimizer
  # root, then move the uploaded checkpoint to the canonical run directory.
  create_args+=(--upload "$live_output_dir:/workspace/experimenter")
  if [[ -d "$live_output_dir/eval-and-optimize/agents" ]]; then
    create_args+=(--upload "$live_output_dir/eval-and-optimize/agents:/workspace")
  fi
fi
if [[ -n "${OTLP_ENDPOINT:-}" ]]; then
  create_args+=(--env "OTLP_ENDPOINT=$OTLP_ENDPOINT")
  [[ -n "${NOOA_VIEWER_AUTH_TOKEN:-}" ]] && create_args+=(--env "NOOA_VIEWER_AUTH_TOKEN=$NOOA_VIEWER_AUTH_TOKEN")
fi

# OpenShell rejects --upload together with an initial command. Structured
# output keeps commandless creation non-interactive even when this script has
# a TTY; use `sandbox exec` for initialization after provisioning.
openshell "${create_args[@]}"
sandbox_created=1

# Training task definitions are a first-class, stable optimizer input. Keep the
# validation copy under the private prepared-input tree; it is used only by the
# deterministic evaluator path.
openshell sandbox exec --name "$sandbox_name" -- \
  /bin/bash -c '
    set -euo pipefail
    remote_input="$1"
    mkdir -p /workspace/tasks
    test ! -e /workspace/tasks/train
    mv "$remote_input/datasets/train" /workspace/tasks/train
  ' bash "$remote_input"

if [[ -d "$live_output_dir" ]]; then
  openshell sandbox exec --name "$sandbox_name" -- \
    /bin/bash -c '
      test ! -e /workspace/experimenter/run
      mv /workspace/experimenter/openshell-live /workspace/experimenter/run
      rm -rf /workspace/experimenter/run/eval-and-optimize/agents
    '
fi

openshell sandbox exec --name "$sandbox_name" -- \
  /bin/bash -c '
    set -euo pipefail
    test "$EXPERIMENTER_OPEN_SHELL_RUNTIME" = 1
    if command -v docker >/dev/null 2>&1; then
      echo "Experimenter runtime unexpectedly contains Docker" >&2
      exit 1
    fi
    if [[ -e /var/run/docker.sock || -e /run/docker.sock ]]; then
      echo "Experimenter runtime unexpectedly exposes a Docker socket" >&2
      exit 1
    fi
  '
openshell sandbox exec --name "$sandbox_name" -- /usr/bin/rsync --version >/dev/null
bridge_credential_available=0
for _ in {1..10}; do
  if openshell sandbox exec --name "$sandbox_name" -- \
    /app/.venv/bin/python -c '
import os
raise SystemExit(0 if os.environ.get("EXPERIMENTER_HARBOR_BRIDGE_TOKEN") else 1)
' >/dev/null 2>&1; then
    bridge_credential_available=1
    break
  fi
  sleep 1
done
if [[ "$bridge_credential_available" != "1" ]]; then
  echo "OpenShell did not inject the Harbor bridge credential placeholder" >&2
  exit 1
fi

mkdir -p "$output_dir"
# Ensure the first periodic download produces openshell-live immediately,
# rather than waiting for the optimizer to write its first checkpoint.
openshell sandbox exec --name "$sandbox_name" -- \
  /bin/bash -c '
    set -euo pipefail
    mkdir -p /workspace/experimenter/run /workspace/agents
    printf "running\\n" > "$1"
    : > "$2"
  ' bash "$optimizer_status_path" "$optimizer_log_path"

# OpenShell's non-interactive exec buffers stdin and therefore cannot carry
# rsync's bidirectional remote-shell protocol. Generate its supported SSH
# ProxyCommand configuration and prove checkpoint transport before starting the
# optimizer, so a broken sync path cannot leave expensive work without backups.
configure_sync_transport
sync_output

improver="$(openshell sandbox exec --name "$sandbox_name" --workdir "$remote_input" -- \
  /app/.venv/bin/python -c 'import json; print(json.load(open("run.json")).get("improver", "experimenter"))')"
if [[ "$improver" == "coding-agent" ]]; then
  openshell sandbox exec --name "$sandbox_name" -- \
    /app/.venv/bin/experimenter-coding-agent-control --help >/dev/null
  runner=(/app/.venv/bin/python -m experimenter.coding_agent.control run)
else
  runner=(/app/.venv/bin/python -m experimenter.openshell.inner)
fi

optimizer_started=1
openshell sandbox exec --name "$sandbox_name" --workdir "$remote_input" -- \
  /bin/bash -c '
    set -uo pipefail
    log_path="$1"
    status_path="$2"
    shift 2
    "$@" 2>&1 | /usr/bin/tee --output-error=warn -a "$log_path"
    optimizer_exit_status="${PIPESTATUS[0]}"
    printf "%s\\n" "$optimizer_exit_status" > "$status_path.tmp"
    mv "$status_path.tmp" "$status_path"
    exit "$optimizer_exit_status"
  ' bash "$optimizer_log_path" "$optimizer_status_path" \
    "${runner[@]}" \
      --manifest "$remote_input/run.json" \
      --output /workspace/experimenter/run &
exec_stream_pid="$!"

# Keep snapshotting the public output directory while the optimizer runs. The
# preflight checkpoint above is already durable; later failures preserve it.
sync_output_periodically &
sync_pid="$!"

if wait "$exec_stream_pid"; then
  exec_stream_pid=""
  optimizer_completion_confirmed=1
else
  exec_stream_status="$?"
  exec_stream_pid=""
  optimizer_state="$(probe_optimizer_state)"
  if [[ "$optimizer_state" == completed:* ]]; then
    optimizer_exit_status="${optimizer_state#completed:}"
    optimizer_completion_confirmed=1
  else
    exec_stream_lost=1
    echo "WARNING: OpenShell exec stream exited with status $exec_stream_status; checking the optimizer inside sandbox $sandbox_name." >&2
    surface_optimizer_log_tail
  fi
  while [[ "$optimizer_completion_confirmed" != "1" ]]; do
    case "$optimizer_state" in
      completed:*)
        optimizer_exit_status="${optimizer_state#completed:}"
        optimizer_completion_confirmed=1
        break
        ;;
      running|unknown)
        [[ "$optimizer_state" == "unknown" ]] && \
          echo "WARNING: Could not determine optimizer state in sandbox $sandbox_name; continuing supervision." >&2
        sleep "$output_sync_interval"
        ;;
      incomplete|gone)
        echo "ERROR: Experimenter optimizer is gone in sandbox $sandbox_name without a completed status sentinel." >&2
        surface_optimizer_log_tail
        sync_output || true
        exit "$exec_stream_status"
        ;;
    esac
    optimizer_state="$(probe_optimizer_state)"
  done
  if (( optimizer_exit_status != 0 )); then
    [[ "$exec_stream_lost" == "1" ]] && surface_optimizer_log_tail
    sync_output || true
    exit "$optimizer_exit_status"
  fi
fi

if kill -0 "$sync_pid" >/dev/null 2>&1; then
  kill "$sync_pid" >/dev/null 2>&1 || true
  wait "$sync_pid" 2>/dev/null || true
fi
sync_pid=""

set +e
(
  set -e
  sync_output
)
final_sync_status="$?"
set -e
if (( final_sync_status != 0 )); then
  echo "WARNING: OpenShell final output sync failed; retrying once in the foreground." >&2
  set +e
  (
    set -e
    sync_output
  )
  final_sync_status="$?"
  set -e
fi
if (( final_sync_status != 0 )); then
  echo "ERROR: OpenShell final output sync failed twice; preserving the last live-output checkpoint." >&2
  if [[ ! -f "${EXPERIMENTER_REMOVE_SANDBOX_MARKER:-/dev/null}" ]]; then
    echo "Preserving sandbox $sandbox_name. Recover /workspace/experimenter/run and /workspace/agents before deleting it." >&2
  fi
  final_sync_failed=1
  exit "$final_sync_status"
fi

set +e
(
  set -e
  publish_completed_output
)
final_publish_status="$?"
set -e
if (( final_publish_status != 0 )); then
  echo "ERROR: OpenShell completed-output publication failed; preserving completed live output for recovery." >&2
  final_output_synced=1
  exit "$final_publish_status"
fi
final_output_synced=1
