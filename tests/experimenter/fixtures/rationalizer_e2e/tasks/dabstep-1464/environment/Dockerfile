# syntax=docker/dockerfile:1.7
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

FROM ghcr.io/astral-sh/uv:0.9.14@sha256:fef8e5fb8809f4b57069e919ffcd1529c92b432a2c8d8ad1768087b0b018d840 AS uv
FROM docker.io/library/ubuntu:24.04@sha256:fe81560990fae86dc4743202b2cb4d3df98d0bcf949173cecef15ce1127ef852

COPY --from=uv /uv /uvx /bin/

WORKDIR /workdir

RUN apt-get update && \
    apt-get install -y --no-install-recommends python3-pip curl ca-certificates tmux asciinema && \
    uv pip install --system --no-cache --break-system-packages --only-binary=:all: \
        numpy==2.4.6 pandas==3.0.3 python-dateutil==2.9.0.post0 six==1.17.0 && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

# Download the immutable Adyen corpus once at build time; verify upstream parity.
# Corpus license: CC-BY-4.0; attribution is included in the NOTICE below.
# https://huggingface.co/datasets/adyen/DABstep/blob/297f1104cae47e36d2c14d5d1ad10dd123a7cc2c/LICENSE
RUN <<'BUILD'
set -eu
mkdir -p /workdir/data
cd /workdir/data
for file in payments.csv fees.json manual.md merchant_data.json \
            merchant_category_codes.csv payments-readme.md acquirer_countries.csv; do
    curl --fail --show-error --silent --location --retry 3 \
        "https://huggingface.co/datasets/adyen/DABstep/resolve/297f1104cae47e36d2c14d5d1ad10dd123a7cc2c/data/context/$file" \
        --output "$file"
done
sha256sum --check <<'SHA256'
6744cf1962e4b5086342821e627f4557c32f06c3c58e8b0ff3b449dcc634f37f  acquirer_countries.csv
9a833666ae9be5a8e756dd1fe076c72e7c502d64161315ffa8fee9e5bf2599dc  fees.json
bb7f4ca6fdc759af1f480702b3a3b12e17e9293b0d38a1dbfbbc8ffc1e572d2c  manual.md
83247d79f5ddcdd180e02f184b644f4912731942a2fc58d91f2a06b911d04b41  merchant_category_codes.csv
f158e834de27ee8407e99d9c32da690357981d2770958fd302a9bb79ced83581  merchant_data.json
8754b92d0b3127856ff72266ea482995d2a1f6a34d0a12732f7c26f527f2c4a5  payments-readme.md
5fbb26210a45427d7a6560cfab3a362a08e4067f27cd03695f211a51c47ffc25  payments.csv
SHA256
BUILD

COPY <<'NOTICE' /usr/share/doc/dabstep/NOTICE
DABstep: Data Agent Benchmark for Multi-step Reasoning
Copyright (c) 2025 by
Alexander David Egg, Martin Iglesias Goyanes, Andreu Mora, Friso H. Kingma,
Thomas Wolf, Leandro Von Werra.
Corpus: https://huggingface.co/datasets/adyen/DABstep
Revision: 297f1104cae47e36d2c14d5d1ad10dd123a7cc2c
Paper: https://arxiv.org/abs/2506.23719
License: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
The seven data/context files are included unchanged under /workdir/data/.
NOTICE

CMD ["/bin/bash"]
