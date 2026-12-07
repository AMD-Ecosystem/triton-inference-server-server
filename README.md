<!--
# Copyright 2018-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above copyright
#    notice, this list of conditions and the following disclaimer in the
#    documentation and/or other materials provided with the distribution.
#  * Neither the name of NVIDIA CORPORATION nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
# EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
# PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
# OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
-->
[![License](https://img.shields.io/badge/License-BSD3-lightgrey.svg)](https://opensource.org/licenses/BSD-3-Clause)


# Triton Inference Server - ROCm Edition

----

## This branch (`release/r26.10.amd0`)

This branch is the AMD-Ecosystem ROCm 10.2 build, targeting Debian 12, with:

- Debian 12 + **ROCm 10.2.0** (ROCm Core SDK) as the default container OS
- MIGraphX **plugin EP output-name remap** as the default ONNX Runtime EP
- **PyTorch** and **TensorFlow** backends enabled for that 10.2 path

```bash
git clone -b release/r26.10.amd0 \
  https://github.com/AMD-Ecosystem/triton-inference-server-server.git
cd triton-inference-server-server
```

ROCm builds on this branch target **Debian 12 only**. `build.py --enable-rocm`
rejects `--linux-distro=ubuntu`. The Ubuntu 24.04 ROCm 7.2.x Dockerfiles and base
scripts (`Dockerfile.ubuntu24.04_rocm7.2*`, `scripts/build_ubuntu24.04_rocm_72*_base.sh`)
are kept in this tree for reference only; `build.py` does not use them on this branch.
The ROCm 7.2.3 release is also on its own branch, `rocm7.2.3_r25.12`.

## ROCm Support

This repository contains ROCm-enabled builds of Triton Inference Server for AMD GPUs. The following backends are available or in development:

- **ONNX Runtime Backend** - Done
- **Python Backend** - Done
- **vLLM Backend** - Not supported in this release (ROCm 10.2 Debian 12 all-in-one build; see the note after the build command). Available on the ROCm 7.2.3 release (`rocm7.2.3_r25.12`)
- **PyTorch Backend**  - Done
- **Tensorflow Backend** - Done

### ROCm 10.2 pins used by this branch

The components below are based on **Triton Inference Server r26.10** (v2.74.0), except the
TensorFlow backend, which is based on r25.07.

> **Note**: These repositories contain ROCm-enabled source code. The remaining repositories
> used to build the Triton Server artifacts, which need no ROCm enablement, are used as-is
> from the Triton Inference Server GitHub organization
> (https://github.com/triton-inference-server).

`build.py --enable-rocm --linux-distro=debian` currently uses:

| Component | Repository | Branch / tag / image |
|-----------|------------|----------------------|
| Server (this repo) | [AMD-Ecosystem/triton-inference-server-server](https://github.com/AMD-Ecosystem/triton-inference-server-server) | `release/r26.10.amd0` |
| Core | [ROCm/triton-inference-server-core](https://github.com/ROCm/triton-inference-server-core) | `rocm10.2_r26.10` |
| Backend | [ROCm/triton-inference-server-backend](https://github.com/ROCm/triton-inference-server-backend) | `rocm10.2_r26.10` |
| Third Party | [ROCm/triton-inference-server-third_party](https://github.com/ROCm/triton-inference-server-third_party) | `rocm10.2_r26.10` |
| ONNX Runtime Backend | [AMD-Ecosystem/triton-inference-server-onnxruntime_backend](https://github.com/AMD-Ecosystem/triton-inference-server-onnxruntime_backend) | `rocm10.2_r26.10` |
| MIGraphX plugin EP | [onnxruntime/onnxruntime-ep-amdgpu](https://github.com/onnxruntime/onnxruntime-ep-amdgpu) | commit `71e1b3d` ("Cleanup pad slice overhead" #148 on main; default in `build.py`, which also accepts a branch or tag) |
| MIGraphX (source) | [ROCm/AMDMIGraphX](https://github.com/ROCm/AMDMIGraphX) | `remove_output_concats2` |
| Python Backend | [ROCm/triton-inference-server-python_backend](https://github.com/ROCm/triton-inference-server-python_backend) | `rocm10.2_r26.10` |
| Pytorch Backend | [ROCm/triton-inference-server-pytorch_backend](https://github.com/ROCm/triton-inference-server-pytorch_backend) | `rocm10.2_r26.10` |
| Tensorflow Backend | [AMD-Ecosystem/triton-inference-server-tensorflow_backend](https://github.com/AMD-Ecosystem/triton-inference-server-tensorflow_backend/tree/rocm10.2_r25.07) | `rocm10.2_r25.07` |
| TensorFlow ROCm image | local Docker image | `localhost/debian12_rocm10.2.0_tensorflow` |

Override the plugin EP with `--migraphx-ep-repo` / `--migraphx-ep-branch`, for example
`--migraphx-ep-branch=main` to follow the branch tip.

## Build Triton Inference Server (ROCm 10.2, Debian 12) — this branch

#### Prerequisites

- Docker installed and running
- AMD GPU with ROCm support (images install **gfx942** and **gfx950** packages: MI300X / MI308X / MI325X / MI300A / MI355X)
- Host ROCm 10.2-compatible driver

ROCm 10.2 uses the **ROCm Core SDK** repo (`stable.repo.amd.com/rocm/core`), not
the legacy ROCm 7.x `repo.amd.com` layout.

### Step 1 — Debian 12 + ROCm 10.2 base image (CPython 3.12)

```bash
bash scripts/build_debian12_rocm_102_py312_base.sh
```

This builds `localhost/debian12_rocm10.2.0` (unless `SKIP_BASE=1`) and then
`localhost/debian12_rocm10.2.0-py312`, which `build.py --linux-distro=debian`
uses as the base. Python 3.12 is needed by the tritonserver wheel.

### Step 2 — TensorFlow ROCm 10.2 image (required for `--backend=tensorflow`)

```bash
./scripts/build_debian12_rocm_102_tensorflow.sh
```

This builds `localhost/debian12_rocm10.2.0_tensorflow`. `build.py` passes that
name to the TensorFlow backend as `TRITON_TENSORFLOW_DOCKER_IMAGE`.

What the image does:

- Clones [ROCm/tensorflow-upstream](https://github.com/ROCm/tensorflow-upstream) @ `develop-upstream`
- Applies `patches/tensorflow_tritonapi_build_develop-upstream_adjusted.patch`
- Builds the `tensorflow_rocm` wheel with Bazel (hermetic Python 3.12) and checks that TF can see a GPU

The patch injects Triton’s TensorFlow C API (`tensorflow_backend_tf`) into that
TF tree. GPU-vs-CPU tensor detection uses TensorFlow’s `GetMemoryType()` API
instead of HIP (`hipPointerGetAttributes`), because HIP headers are not visible
in this hermetic Bazel sandbox.

Skip the long TF compile during `docker build` if you only need the image shell:

```bash
RUN_TF_REPRO_DURING_BUILD=0 ./scripts/build_debian12_rocm_102_tensorflow.sh
```

#### Incremental TensorFlow build with host-persisted state (recommended)

A TensorFlow build inside `docker build` cannot keep its checkout or Bazel cache,
so every retry re-clones and recompiles from scratch. `scripts/run_tf_build_volume.sh`
builds the image without the TF step, then runs the TF build in a container with
these host directories mounted, so retries only redo what changed:

| Host path (override with env var) | Container path | Contents |
| --- | --- | --- |
| `~/tf-workspace` (`TF_HOST_WORKSPACE`) | `/workspace` | `tensorflow-upstream` checkout |
| `~/.cache/bazel-tf` (`TF_HOST_BAZEL_CACHE`) | `/root/.cache/bazel` | Bazel output base and compiled objects |
| `~/.cache/pip-tf` (`TF_HOST_PIP_CACHE`) | `/root/.cache/pip` | pip downloads |

Run it inside `tmux` (the build takes hours) and keep a log:

```bash
tmux new -s tfbuild
./scripts/run_tf_build_volume.sh 2>&1 | tee ~/tf_build.log
# Retries, reusing the existing image:
SKIP_IMAGE_BUILD=1 ./scripts/run_tf_build_volume.sh 2>&1 | tee ~/tf_build.log
```

When the build succeeds, the script calls `scripts/package_tf_wheel_image.sh`, which
unpacks the wheel's `tensorflow/` package into `localhost/debian12_rocm10.2.0_tensorflow`
at the path the Triton TensorFlow backend copies `libtensorflow_cc.so.2` and
`libtensorflow_framework.so.2` from. **Step 3 (`build.py --backend=tensorflow`) needs
this**; without it the backend build fails with `Could not find the file .../tensorflow/libtensorflow_cc.so.2
in container tensorflow_backend_tflib`. The clean build environment is kept as
`localhost/debian12_rocm10.2.0_tensorflow_buildenv`. To repackage after a build without
rerunning it: `./scripts/package_tf_wheel_image.sh`.

The container is named `tf-rocm-build`; follow it with `docker logs -f tf-rocm-build`
and stop it with `Ctrl+C` or `docker stop tf-rocm-build`. The build script and patch
are mounted from this repo, so edits take effect without rebuilding the image.
The run fails (instead of reporting success) if the installed TensorFlow is not a
ROCm build or sees no GPUs.

**ROCm Bazel flags note:** in this TensorFlow tree `--config=rocm` only expands to
`no_tfrt` and silently produces a CPU-only wheel. `repro_tensorflow_rocm_build_test.sh`
passes the `rocm_clang_hermetic` flags explicitly (plus libc++ and a clang warning
override); keep them when changing the build command.

**GPU target note:** the TensorFlow Dockerfile currently sets
`TF_ROCM_AMDGPU_TARGETS=gfx942` for a faster validation build. Restore the full
target list in `Dockerfile.debian12_rocm10.2.0_tensorflow` if you need other
architectures.

### Step 3 — build `tritonserver`

```bash
python3 build.py \
  --no-container-pull \
  --enable-logging \
  --enable-stats \
  --enable-tracing \
  --enable-rocm \
  --enable-metrics \
  --verbose \
  --endpoint=grpc \
  --endpoint=http \
  --backend=onnxruntime \
  --backend=python \
  --backend=pytorch \
  --backend=tensorflow \
  --linux-distro=debian
```

**Build options explained:**
- `--enable-rocm`: Enable ROCm support
- `--linux-distro=debian`: Use `localhost/debian12_rocm10.2.0-py312`
- `--backend=onnxruntime`: ONNX Runtime + MIGraphX plugin EP (commit `71e1b3d` of `onnxruntime-ep-amdgpu` by default)
- `--backend=python`: Python backend
- `--backend=pytorch`: PyTorch backend
- `--backend=tensorflow`: TensorFlow backend (needs Step 2)

`--backend=vllm` is not part of the default ROCm 10.2 build above, and these
instructions do not cover it. `build.py` can install a pinned ROCm vLLM wheel
(`vllm==0.34.0+rocm100`) into the Debian image when `--backend=vllm` is passed, but
that path is not part of the flow documented here. The in-tree vLLM base scripts
(`scripts/build_debian12_rocm_72_vllm_base.sh`) are still ROCm 7.2.

### MI300X-only all-in-one image

The steps above build an image that runs on MI300X (gfx942) and MI355X (gfx950).
To build one image with the ONNX Runtime, Python, PyTorch and TensorFlow backends
for **AMD Instinct gfx942 GPUs only** (MI300X, MI308X, MI325X and MI300A share the
gfx942 code object), build the gfx942-only base and TensorFlow images,
then pass `--mi300x-only` to `build.py`:

```bash
# gfx942-only images: localhost/debian12_rocm10.2.0-py312-gfx942
# and localhost/debian12_rocm10.2.0_tensorflow-gfx942
ROCM_GFX_ARCHS=gfx942 ./scripts/build_debian12_rocm_102_py312_base.sh
ROCM_GFX_ARCHS=gfx942 ./scripts/build_debian12_rocm_102_tensorflow.sh

python3 build.py \
  --no-container-pull \
  --enable-logging --enable-stats --enable-tracing --enable-metrics \
  --enable-rocm --mi300x-only \
  --endpoint=grpc --endpoint=http \
  --backend=onnxruntime --backend=python --backend=pytorch --backend=tensorflow \
  --linux-distro=debian
```

`--mi300x-only` builds for `gfx942` only, uses the `-gfx942` images, labels the image
`com.amd.build.gpu=mi300x`, and sets `TRITON_REQUIRE_MI300X=1` in it. The image
entrypoint (`docker/entrypoint.d/60-mi300x-check.sh`) then refuses to start unless
every visible GPU is a gfx942 part. It identifies GPUs by the `gfx_target_version`
(`90402`) and vendor in `/sys/class/kfd`, not by name, so MI300X, MI308X, MI325X and
MI300A are accepted. MI350X and MI355X (gfx950) and non-AMD devices are rejected. If no
GPU is visible, check that `/dev/kfd` and `/dev/dri` are passed to the container.

| Environment variable | Effect |
|----------------------|--------|
| `TRITON_SKIP_GPU_CHECK=1` | Skip the check, for example for `tritonserver --help`, CI, or hosts without a GPU |
| `TRITON_MI300X_DEVICE_IDS` | Optional. Space-separated PCI device ids a gfx942 GPU must also match, for example `"0x74a1 0x74a9"` to accept only MI300X. Unset by default, which accepts any gfx942 GPU |

The default build, with or without `--backend` for a single backend, is unchanged.
It uses the two-arch images (`gfx942` and `gfx950`) and runs on MI300X, MI308X,
MI325X (gfx942) and MI350X, MI355X (gfx950). The entrypoint check is inactive in those
images because `TRITON_REQUIRE_MI300X` is not set.

`qa/L0_mi300x_entrypoint_check/test.sh` tests the check against fake GPU topologies
and needs no GPU. `qa/L0_mi300x_entrypoint_check/verify_build_variants.sh` dry-runs
`build.py` for each single backend and for `--mi300x-only` and checks the image names,
GPU architectures, and flag validation. It builds no images and overwrites the
git-ignored `./build` directory.

## Run Triton Server

Start the Triton Server container with your model repository. The `ORT_MIGRAPHX_*`
and `MIGRAPHX_*` environment variables apply to **ONNX Runtime + MIGraphX**
models only (not PyTorch or TensorFlow).

```bash
docker run \
  --name tritonserver_container \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --net=host \
  -it \
  -e ROCR_VISIBLE_DEVICES=0 \
  -e MIGRAPHX_MLIR_USE_SPECIFIC_OPS="attention,convolution,dot,fused" \
  -e ORT_MIGRAPHX_MODEL_CACHE_PATH=/models/cache/ \
  -e ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1 \
  -e ORT_MIGRAPHX_COALESCE_IO=1 \
  -e ORT_MIGRAPHX_COMPILE_BATCHES="1,2,4,8,16,32,64,128" \
  -v /path/to/your/model_repository/on/host:/models \
  -v /path/to/your/migraphx_cache_save_dir/on/host:/models/cache \
  tritonserver \
  tritonserver --model-repository=/models --exit-on-error=false
```

**Important parameters:**
- `--device=/dev/kfd --device=/dev/dri`: Grant access to AMD GPU devices
- `--group-add video --ipc=host --net=host`: GPU device group, shared memory, and host networking
- `-v /path/to/your/model_repository/on/host:/models`: Mount your model repository. **Please make sure you only have model checkpoints and model config file under that host path.**
- `-v /path/to/your/migraphx_cache_save_dir/on/host:/models/cache`: Mount the compiled-model (`.mxr`) cache. Keep this directory **outside** the model repository tree if you use `--model-control-mode=explicit`, so Triton does not treat the cache as a model.

`ORT_MIGRAPHX_COALESCE_IO=1` requires `ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1`; otherwise
it is ignored. If you change `MIGRAPHX_MLIR_USE_SPECIFIC_OPS`, delete the `*.mxr`
files in the cache directory or the old compiled graphs are reused.

### Environment variable references

The last four `ORT_MIGRAPHX_*` names are defined by the **MIGraphX plugin EP**
(`onnxruntime-ep-amdgpu`), which this branch builds by default. The public
[onnxruntime.ai MIGraphX page](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html)
documents `ORT_MIGRAPHX_MODEL_CACHE_PATH` but not `HIP_GRAPH_ENABLE`,
`COALESCE_IO`, or `COMPILE_BATCHES`.

| Variable | What it does | Reference |
|----------|--------------|-----------|
| `ROCR_VISIBLE_DEVICES` | ROCm runtime GPU isolation: only the listed GPU index/UUID is visible. On Linux this is preferred over `HIP_VISIBLE_DEVICES`. | [ROCm environment variables](https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html), [GPU isolation techniques](https://rocm.docs.amd.com/en/latest/reference/system-optimization/gpu-isolation.html), [ROCR-Runtime env vars](https://rocm.docs.amd.com/projects/ROCR-Runtime/en/develop/api-reference/environment_variables.html) |
| `MIGRAPHX_MLIR_USE_SPECIFIC_OPS` | Forces listed ops through rocMLIR (`attention,convolution,dot,fused`). No spaces in the list. Prefix with `~` to disable an op. | [MIGraphX environment variables](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/reference/MIGraphX-dev-env-vars.html), [Tune model performance](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/how-to/model-performance-tuning.html) |
| `ORT_MIGRAPHX_MODEL_CACHE_PATH` | Directory for compiled MIGraphX `.mxr` files so later starts skip recompilation. | [Plugin EP env-var table](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables), [onnxruntime.ai MIGraphX EP](https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html), [AMD blog — Triton + ONNX](https://rocm.blogs.amd.com/software-tools-optimization/triton-server-onnx/README.html) |
| `ORT_MIGRAPHX_HIP_GRAPH_ENABLE` | Enable HIP graph capture/replay for the compiled MIGraphX model (`1`/`0`). Plugin EP, added in ROCm 7.2. | [Plugin EP env-var table](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables), [source: `mgx_ep.h`](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/src/migraphx/mgx_ep.h) |
| `ORT_MIGRAPHX_COALESCE_IO` | Pack all host inputs into one H2D copy on the pinned path. Requires `ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1`. Plugin EP, added in ROCm 7.14. | [Plugin EP env-var table](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables), [source: `mgx_ep.h`](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/src/migraphx/mgx_ep.h) |
| `ORT_MIGRAPHX_COMPILE_BATCHES` | Comma-separated batch sizes to pre-compile (e.g. `"1,2,4,8,16,32,64,128"`). Fewer sizes means a faster first compile. Plugin EP, added in ROCm 7.2. | [Plugin EP env-var table](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables), [source: `mgx_ep.h`](https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/src/migraphx/mgx_ep.h), [AMD blog `docker run` example](https://rocm.blogs.amd.com/software-tools-optimization/triton-server-onnx/README.html) |

#### Testing with Performance Analyzer

Use the Triton SDK container to run performance tests. By default, test requests are sent to localhost, so run the test client container on the same machine.

```bash
perf_analyzer -m <model_name>  --input-data=<your input data file>
```

---

## Legacy: Debian 12 with ROCm 7.2.3

These ROCm 7.2.3 scripts are kept in this branch for reference. They are **not**
this branch's default. They build the ROCm 7.2.3 layout (`localhost/debian12_rocm7.2.3`).
For the full ROCm 7.2.3 release, including Ubuntu 24.04 builds that `build.py` supports,
use `rocm7.2.3_r25.12`.

### On Debian 12 (ROCm 7.2.3)

```bash
bash scripts/build_debian12_rocm_723_base.sh
# optional vLLM base:
# bash scripts/build_debian12_rocm_72_vllm_base.sh
python3 build.py \
  --no-container-pull \
  --enable-logging --enable-stats --enable-tracing \
  --enable-rocm --enable-metrics --verbose \
  --endpoint=grpc --endpoint=http \
  --backend=onnxruntime --backend=python \
  --backend=vllm --backend=tensorflow \
  --linux-distro=debian
```
