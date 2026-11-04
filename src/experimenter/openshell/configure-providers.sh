#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if ! command -v openshell >/dev/null 2>&1; then
  echo "openshell CLI is required" >&2
  exit 127
fi
if [[ -z "${EXPERIMENTER_HARBOR_BRIDGE_TOKEN:-}" ]]; then
  echo "EXPERIMENTER_HARBOR_BRIDGE_TOKEN is required on the host" >&2
  exit 2
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
profile_source="${EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_PROFILE:-$script_dir/provider-profiles/experimenter-harbor-bridge.yaml}"
profile_dir="${EXPERIMENTER_PROVIDER_PROFILE_DIR:?provider profile directory is required}"
bridge_provider="${EXPERIMENTER_HARBOR_BRIDGE_PROVIDER:-experimenter-harbor-bridge}"
bridge_provider_type="${EXPERIMENTER_HARBOR_BRIDGE_PROVIDER_TYPE:-experimenter-harbor-bridge}"
coding_provider="${EXPERIMENTER_CODING_AGENT_PROVIDER:-}"
coding_provider_type="${EXPERIMENTER_CODING_AGENT_PROVIDER_TYPE:-experimenter-coding-agent-inference}"
coding_profile_source="${EXPERIMENTER_CODING_AGENT_PROVIDER_PROFILE:-}"

mkdir -p "$profile_dir"
profile_target="$profile_dir/$(basename "$profile_source")"
if [[ "$profile_source" != "$profile_target" ]]; then
  cp "$profile_source" "$profile_target"
fi
if [[ -n "$coding_provider" ]]; then
  if [[ -z "${INFERENCE_API_KEY:-}" || -z "$coding_profile_source" ]]; then
    echo "Coding-agent provider requires INFERENCE_API_KEY and EXPERIMENTER_CODING_AGENT_PROVIDER_PROFILE" >&2
    exit 2
  fi
  coding_profile_target="$profile_dir/$(basename "$coding_profile_source")"
  if [[ "$coding_profile_source" != "$coding_profile_target" ]]; then
    cp "$coding_profile_source" "$coding_profile_target"
  fi
fi

openshell settings set --global --key providers_v2_enabled --value true --yes

bridge_provider_created=0
coding_provider_created=0
model_providers_created=()
cleanup_failed_setup() {
  status=$?
  if [[ "$status" -ne 0 ]]; then
    for provider in "${model_providers_created[@]}"; do
      openshell provider delete "$provider" >/dev/null 2>&1 || \
        echo "WARNING: could not delete partially configured provider $provider" >&2
    done
  fi
  if [[ "$status" -ne 0 && "$bridge_provider_created" == "1" ]]; then
    openshell provider delete "$bridge_provider" >/dev/null 2>&1 || \
      echo "WARNING: could not delete partially configured provider $bridge_provider" >&2
  fi
  if [[ "$status" -ne 0 && "$coding_provider_created" == "1" ]]; then
    openshell provider delete "$coding_provider" >/dev/null 2>&1 || \
      echo "WARNING: could not delete partially configured provider $coding_provider" >&2
  fi
  exit "$status"
}
trap cleanup_failed_setup EXIT

if openshell provider get "$bridge_provider" >/dev/null 2>&1; then
  openshell provider delete "$bridge_provider"
fi
if openshell provider profile export "$bridge_provider_type" -o yaml >/dev/null 2>&1; then
  openshell provider profile delete "$bridge_provider_type"
fi
if [[ -n "$coding_provider" ]] && openshell provider get "$coding_provider" >/dev/null 2>&1; then
  openshell provider delete "$coding_provider"
fi
if [[ -n "$coding_provider" ]] && openshell provider profile export "$coding_provider_type" -o yaml >/dev/null 2>&1; then
  openshell provider profile delete "$coding_provider_type"
fi
openshell provider profile lint --from "$profile_dir"
openshell provider profile import --from "$profile_dir"

bridge_provider_created=1
openshell provider create \
  --name "$bridge_provider" \
  --type "$bridge_provider_type" \
  --credential EXPERIMENTER_HARBOR_BRIDGE_TOKEN

if [[ -n "$coding_provider" ]]; then
  coding_provider_created=1
  openshell provider create \
    --name "$coding_provider" \
    --type "$coding_provider_type" \
    --credential INFERENCE_API_KEY
fi

for role in ${EXPERIMENTER_MODEL_ROLES:-DEFAULT}; do
  provider_setting="EXPERIMENTER_${role}_PROVIDER"
  credential_setting="EXPERIMENTER_${role}_CREDENTIAL_ENV"
  provider="${!provider_setting:-}"
  credential="${!credential_setting:-}"
  if [[ -n "$provider" ]]; then
    if [[ -z "$credential" || -z "${!credential:-}" ]]; then
      echo "Model provider requires the configured credential environment variable" >&2
      exit 2
    fi
    model_providers_created+=("$provider")
    openshell provider create --name "$provider" --type "$provider" --credential "$credential"
  fi
done

trap - EXIT
