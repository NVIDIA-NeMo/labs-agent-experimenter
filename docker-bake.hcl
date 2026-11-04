# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Experimenter control plane. Harbor and Docker remain host-side.
variable "IMAGE_REGISTRY" { default = "local" }
variable "BAKE_TAG" { default = "local" }
variable "BUILD_ARCH" { default = "linux/amd64" }

target "experimenter-docker" {
  target     = "runtime"
  context    = "."
  dockerfile = "Dockerfile"
  tags       = ["${IMAGE_REGISTRY}/experimenter:${BAKE_TAG}"]
  platforms  = [BUILD_ARCH]
}
