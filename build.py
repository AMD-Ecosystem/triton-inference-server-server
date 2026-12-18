#!/usr/bin/env python3
# Copyright 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import argparse
import importlib.util
import multiprocessing
import os
import os.path
import pathlib
import platform
import re
import stat
import subprocess
import sys
import time
from inspect import getsourcefile

import distro
import requests

#
# Build Triton Inference Server.
#

# By default build.py builds the Triton Docker image, but can also be
# used to build without Docker.  See docs/build.md and --help for more
# information.
#
# The TRITON_VERSION file indicates the Triton version and
# DEFAULT_TRITON_VERSION_MAP is used to determine the corresponding container
# version and upstream container version (upstream containers are
# dependencies required by Triton). These versions may be overridden.

# Map from Triton version to corresponding container and component versions.
#
#   triton version ->
#     (triton container version,
#      upstream container version,
#      cuda-dl-base version (container train and its CUDA version, which
#        cuda-dl-base publishes as a matched pair and must be bumped together),
#      ORT version,
#      ORT OpenVINO version (use None to disable OpenVINO in ORT),
#      Standalone OpenVINO version,
#      DCGM version
#     )
#
# Currently the OpenVINO versions used in ORT and standalone must
# match because of the way dlopen works with loading the backends. If
# different versions are used then one backend or the other will
# incorrectly load the other version of the openvino libraries.
#

DEFAULT_TRITON_VERSION_MAP = {
    "release_version": "2.74.0",
    "triton_container_version": "26.10",
    "upstream_container_version": "26.10",
    "cuda_dl_base_version": "26.10-cuda13.4",
    "ort_version": "1.30.0",
    "ort_openvino_version": "2026.4.1",
    "standalone_openvino_version": "2026.4.1",
    "dcgm_version": "4.7.1-2",
}

CORE_BACKENDS = ["ensemble"]

FLAGS = None
EXTRA_CORE_CMAKE_FLAGS = {}
OVERRIDE_CORE_CMAKE_FLAGS = {}
EXTRA_BACKEND_CMAKE_FLAGS = {}
OVERRIDE_BACKEND_CMAKE_FLAGS = {}

THIS_SCRIPT_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))

# In-container bind-mount target for a local ONNX Runtime backend source tree
# passed via --onnxruntime-backend-dir. container_build() mounts the host dir
# here and backend_build() copies from it during a container build.
ONNXRUNTIME_BACKEND_CONTAINER_SRC = "/workspace/onnxruntime_backend_src"


def log(msg, force=False):
    if force or not FLAGS.quiet:
        try:
            print(msg, file=sys.stderr)
        except Exception:
            print("<failed to log>", file=sys.stderr)


def log_verbose(msg):
    if FLAGS.verbose:
        log(msg, force=True)


def usable_cpu_count():
    # Honor CPU affinity / cgroup pinning where available (Linux); fall back to
    # the logical core count on platforms without sched_getaffinity.
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return multiprocessing.cpu_count() or 1


def available_memory_gb():
    # Best-effort available RAM in GiB, or None if it cannot be determined.
    # Reads MemAvailable from /proc/meminfo (Linux); returns None elsewhere so
    # callers fall back to a CPU-only parallelism default.
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except (OSError, ValueError, IndexError):
        pass
    return None


def default_build_parallel():
    # Triton is memory-heavy C++/CUDA: template-dense translation units routinely
    # peak at 1-2+ GB RAM per compiler process, so blindly using N (or 2*N) cores
    # can invoke the OOM killer. Cap parallelism so each job has ~2 GB headroom.
    mem_gb_per_job = 2.0
    jobs = usable_cpu_count()

    mem_gb = available_memory_gb()
    if mem_gb is not None:
        mem_cap = max(1, int(mem_gb // mem_gb_per_job))
        if mem_cap < jobs:
            log(
                "Limiting build parallelism to {} (from {} usable cores) so each "
                "compile job has ~{:.0f} GB of RAM; {:.1f} GB available.".format(
                    mem_cap, jobs, mem_gb_per_job, mem_gb
                )
            )
        jobs = min(jobs, mem_cap)

    return max(1, jobs)


def fail(msg):
    fail_if(True, msg)


def fail_if(p, msg):
    if p:
        print("error: {}".format(msg), file=sys.stderr)
        sys.exit(1)


def target_platform():
    # When called by compose.py, FLAGS will be None
    if FLAGS and FLAGS.target_platform is not None:
        if FLAGS.target_platform == "windows":
            fail("Windows is no longer a supported target platform.")
        return FLAGS.target_platform
    platform_string = platform.system().lower()
    if platform_string == "linux":
        # Need to inspect the /etc/os-release file to get
        # the distribution of linux
        id_like_list = distro.like().split()
        if "debian" in id_like_list:
            return "linux"
        else:
            return "rhel"
    elif platform_string == "windows":
        fail("Windows is no longer a supported target platform.")
    else:
        return platform_string


def target_machine():
    # When called by compose.py, FLAGS will be None
    if FLAGS and FLAGS.target_machine is not None:
        return FLAGS.target_machine
    return platform.machine().lower()


def default_build_container_image():
    """Image the compile toolchain runs in.

    Always CUDA-capable: the ONNX Runtime and OpenVINO backends build in this
    container and need the CUDA toolchain even when Triton itself is being
    built CPU-only.
    """
    return "nvcr.io/nvidia/cuda-dl-base:{}-devel-ubuntu24.04".format(
        FLAGS.cuda_dl_base_version
    )


def container_versions(version, container_version, upstream_container_version):
    if container_version is None:
        container_version = FLAGS.triton_container_version
    if upstream_container_version is None:
        upstream_container_version = FLAGS.upstream_container_version
    return container_version, upstream_container_version


class BuildScript:
    """Utility class for writing build scripts"""

    def __init__(self, filepath, desc=None, verbose=False):
        self._filepath = filepath
        self._file = open(self._filepath, "w")
        self._verbose = verbose
        self.header(desc)

    def __enter__(self):
        return self

    def __exit__(self, type, value, traceback):
        self.close()

    def __del__(self):
        self.close()

    def close(self):
        if self._file is not None:
            """Close the file"""
            self._file.close()
            self._file = None
            st = os.stat(self._filepath)
            os.chmod(self._filepath, st.st_mode | stat.S_IEXEC)

    def blankln(self):
        self._file.write("\n")

    def commentln(self, cnt):
        self._file.write("#" * cnt + "\n")

    def comment(self, msg=""):
        if not isinstance(msg, str):
            try:
                for m in msg:
                    self._file.write(f"# {msg}\n")
                return
            except TypeError:
                pass
        self._file.write(f"# {msg}\n")

    def comment_verbose(self, msg=""):
        if self._verbose:
            self.comment(msg)

    def header(self, desc=None):
        self._file.write("#!/usr/bin/env bash\n\n")

        if desc is not None:
            self.comment()
            self.comment(desc)
            self.comment()
            self.blankln()

        self.comment("Exit script immediately if any command fails")
        self._file.write("set -e\n")
        if self._verbose:
            self._file.write("set -x\n")
        self.blankln()

    def envvar_ref(self, v):
        return f"${{{v}}}"

    def cmd(self, clist, check_exitcode=False):
        if isinstance(clist, str):
            self._file.write(f"{clist}\n")
        else:
            for c in clist:
                self._file.write(f"{c} ")
            self.blankln()

    def cwd(self, path):
        self.cmd(f"cd {path}")

    def cp(self, src, dest):
        self.cmd(f"cp {src} {dest}")

    def mkdir(self, path):
        self.cmd(f"mkdir -p {pathlib.Path(path)}")

    def rmdir(self, path):
        self.cmd(f"rm -fr {pathlib.Path(path)}")

    def cpdir(self, src, dest):
        self.cmd(f"cp -r {src} {dest}")

    def tar(self, subdir, tar_filename):
        self.cmd(f"tar zcf {tar_filename} {subdir}")

    def cmake(self, args):
        # Pass some additional envvars into cmake...
        env_args = []
        for k in ("TRT_VERSION", "CMAKE_TOOLCHAIN_FILE", "VCPKG_TARGET_TRIPLET"):
            env_args += [f'"-D{k}={self.envvar_ref(k)}"']
        self.cmd(f'cmake {" ".join(env_args)} {" ".join(args)}', check_exitcode=True)

    def makeinstall(self, target="install"):
        verbose_flag = "-v" if self._verbose else ""
        self.cmd(
            f"cmake --build . --config {FLAGS.build_type} -j{FLAGS.build_parallel} {verbose_flag} -t {target}"
        )

    def gitclone(self, repo, tag, subdir, org):
        clone_dir = subdir
        if not FLAGS.no_force_clone:
            self.rmdir(clone_dir)

        self.cmd(f"if [[ ! -e {clone_dir} ]]; then")

        # FIXME [DLIS-4045 - Currently the tag starting with "pull/" is not
        # working with "--repo-tag" as the option is not forwarded to the
        # individual repo build correctly.]
        # If 'tag' starts with "pull/" then it must be of form
        # "pull/<pr>/head". We just clone at "main" and then fetch the
        # reference onto a new branch we name "tritonbuildref".
        if tag.startswith("pull/"):
            self.cmd(
                f"  git clone --recursive --depth=1 {org}/{repo}.git {subdir}; git --no-pager --git-dir {subdir}/.git log --oneline -1",
                check_exitcode=True,
            )
            self.cmd("fi")
            self.cwd(subdir)
            self.cmd(f"git fetch origin {tag}:tritonbuildref", check_exitcode=True)
            self.cmd("git checkout tritonbuildref", check_exitcode=True)
        else:
            self.cmd(
                f"  git clone --recursive --single-branch --depth=1 -b {tag} {org}/{repo}.git {subdir}; git --no-pager --git-dir {subdir}/.git log --oneline -1",
                check_exitcode=True,
            )
            self.cmd("fi")


def patch_ort_git_clone_b_to_fetch(cmake_script, dest, repo_arg, ref_arg):
    """Replace `git clone -b` in gen_ort_dockerfile.py so REF can be a branch, tag, or commit."""
    gen = "onnxruntime/tools/gen_ort_dockerfile.py"
    old = (
        "git clone ${{"
        + repo_arg
        + "}} --recursive -b ${{"
        + ref_arg
        + "}} "
        + dest
    )
    new = (
        "git init "
        + dest
        + " \\&\\& git -C "
        + dest
        + " remote add origin ${{"
        + repo_arg
        + "}} \\&\\& git -C "
        + dest
        + " fetch --depth 1 origin ${{"
        + ref_arg
        + "}} \\&\\& git -C "
        + dest
        + " checkout --detach FETCH_HEAD \\&\\& git -C "
        + dest
        + " submodule update --init --recursive"
    )
    cmake_script.cmd(
        f"if grep -q '{old}' {gen}; then sed -i 's#{old}#{new}#' {gen}; fi"
    )


def cmake_core_arg(name, type, value):
    # Return cmake -D setting to set name=value for core build. Use
    # command-line specified value if one is given.
    if name in OVERRIDE_CORE_CMAKE_FLAGS:
        value = OVERRIDE_CORE_CMAKE_FLAGS[name]
    if type is None:
        type = ""
    else:
        type = ":{}".format(type)
    return '"-D{}{}={}"'.format(name, type, value)


def cmake_core_enable(name, flag):
    # Return cmake -D setting to set name=flag?ON:OFF for core
    # build. Use command-line specified value for 'flag' if one is
    # given.
    if name in OVERRIDE_CORE_CMAKE_FLAGS:
        value = OVERRIDE_CORE_CMAKE_FLAGS[name]
    else:
        value = "ON" if flag else "OFF"
    return '"-D{}:BOOL={}"'.format(name, value)


def cmake_core_extra_args():
    args = []
    for k, v in EXTRA_CORE_CMAKE_FLAGS.items():
        args.append('"-D{}={}"'.format(k, v))
    return args


def cmake_backend_arg(backend, name, type, value):
    # Return cmake -D setting to set name=value for backend build. Use
    # command-line specified value if one is given.
    if backend in OVERRIDE_BACKEND_CMAKE_FLAGS:
        if name in OVERRIDE_BACKEND_CMAKE_FLAGS[backend]:
            value = OVERRIDE_BACKEND_CMAKE_FLAGS[backend][name]
    if type is None:
        type = ""
    else:
        type = ":{}".format(type)
    return '"-D{}{}={}"'.format(name, type, value)


def cmake_backend_enable(backend, name, flag):
    # Return cmake -D setting to set name=flag?ON:OFF for backend
    # build. Use command-line specified value for 'flag' if one is
    # given.
    value = None
    if backend in OVERRIDE_BACKEND_CMAKE_FLAGS:
        if name in OVERRIDE_BACKEND_CMAKE_FLAGS[backend]:
            value = OVERRIDE_BACKEND_CMAKE_FLAGS[backend][name]
    if value is None:
        value = "ON" if flag else "OFF"
    return '"-D{}:BOOL={}"'.format(name, value)


def cmake_backend_extra_args(backend):
    args = []
    if backend in EXTRA_BACKEND_CMAKE_FLAGS:
        for k, v in EXTRA_BACKEND_CMAKE_FLAGS[backend].items():
            args.append('"-D{}={}"'.format(k, v))
    return args


def cmake_repoagent_arg(name, type, value):
    # For now there is no override for repo-agents
    if type is None:
        type = ""
    else:
        type = ":{}".format(type)
    return '"-D{}{}={}"'.format(name, type, value)


def cmake_repoagent_enable(name, flag):
    # For now there is no override for repo-agents
    value = "ON" if flag else "OFF"
    return '"-D{}:BOOL={}"'.format(name, value)


def cmake_repoagent_extra_args():
    # Repo agents fetch repo-core at FLAGS-selected tag. In ROCm builds that
    # tag exists only in the bind-mounted local sources, so pass the same
    # FETCHCONTENT_SOURCE_DIR_* overrides the core and backends use.
    args = []
    for k, v in EXTRA_CORE_CMAKE_FLAGS.items():
        if k.startswith("FETCHCONTENT_SOURCE_DIR_"):
            args.append('"-D{}={}"'.format(k, v))
    return args


def cmake_cache_arg(name, type, value):
    # For now there is no override for caches
    if type is None:
        type = ""
    else:
        type = ":{}".format(type)
    return '"-D{}{}={}"'.format(name, type, value)


def cmake_cache_enable(name, flag):
    # For now there is no override for caches
    value = "ON" if flag else "OFF"
    return '"-D{}:BOOL={}"'.format(name, value)


def cmake_cache_extra_args():
    # For now there is no extra args for caches
    args = []
    return args


def core_cmake_args(components, backends, cmake_dir, install_dir):
    cargs = [
        cmake_core_arg("CMAKE_BUILD_TYPE", None, FLAGS.build_type),
        cmake_core_arg("CMAKE_INSTALL_PREFIX", "PATH", install_dir),
        cmake_core_arg("TRITON_VERSION", "STRING", FLAGS.version),
        cmake_core_arg("TRITON_REPO_ORGANIZATION", "STRING", FLAGS.github_organization),
        cmake_core_arg("TRITON_COMMON_REPO_TAG", "STRING", components["common"]),
        cmake_core_arg("TRITON_CORE_REPO_TAG", "STRING", components["core"]),
        cmake_core_arg("TRITON_BACKEND_REPO_TAG", "STRING", components["backend"]),
        cmake_core_arg(
            "TRITON_THIRD_PARTY_REPO_TAG", "STRING", components["thirdparty"]
        ),
    ]

    cargs.append(cmake_core_enable("TRITON_ENABLE_LOGGING", FLAGS.enable_logging))
    cargs.append(cmake_core_enable("TRITON_ENABLE_STATS", FLAGS.enable_stats))
    cargs.append(cmake_core_enable("TRITON_ENABLE_METRICS", FLAGS.enable_metrics))
    cargs.append(
        cmake_core_enable("TRITON_ENABLE_METRICS_GPU", FLAGS.enable_gpu_metrics)
    )
    cargs.append(
        cmake_core_enable("TRITON_ENABLE_METRICS_CPU", FLAGS.enable_cpu_metrics)
    )
    cargs.append(cmake_core_enable("TRITON_ENABLE_TRACING", FLAGS.enable_tracing))
    cargs.append(cmake_core_enable("TRITON_ENABLE_NVTX", FLAGS.enable_nvtx))

    cargs.append(cmake_core_enable("TRITON_ENABLE_GPU", FLAGS.enable_gpu))
    cargs.append(cmake_core_enable("TRITON_ENABLE_ROCM", FLAGS.enable_rocm))
    cargs.append(
        cmake_core_arg(
            "TRITON_MIN_COMPUTE_CAPABILITY", None, FLAGS.min_compute_capability
        )
    )

    cargs.append(cmake_core_enable("TRITON_ENABLE_MALI_GPU", FLAGS.enable_mali_gpu))
    cargs.append(cmake_core_arg("TRITON_LINUX_DISTRO", "STRING", FLAGS.linux_distro))
    # Debian 12's distro Python is 3.11. These wheels require 3.12, which the
    # py312 base image installs at /usr/local/bin/python3. Pin it so a reused
    # build tree cannot keep compiling the extensions for 3.11.
    if FLAGS.enable_rocm and FLAGS.linux_distro == "debian":
        cargs.append(
            cmake_core_arg(
                "Python3_EXECUTABLE", "FILEPATH", "/usr/local/bin/python3"
            )
        )
        cargs.append(
            cmake_core_arg("Python_EXECUTABLE", "FILEPATH", "/usr/local/bin/python3")
        )

    cargs.append(cmake_core_enable("TRITON_ENABLE_GRPC", "grpc" in FLAGS.endpoint))
    cargs.append(cmake_core_enable("TRITON_ENABLE_HTTP", "http" in FLAGS.endpoint))
    cargs.append(
        cmake_core_enable("TRITON_ENABLE_SAGEMAKER", "sagemaker" in FLAGS.endpoint)
    )
    cargs.append(
        cmake_core_enable("TRITON_ENABLE_VERTEX_AI", "vertex-ai" in FLAGS.endpoint)
    )

    cargs.append(cmake_core_enable("TRITON_ENABLE_GCS", "gcs" in FLAGS.filesystem))
    cargs.append(cmake_core_enable("TRITON_ENABLE_S3", "s3" in FLAGS.filesystem))
    cargs.append(
        cmake_core_enable(
            "TRITON_ENABLE_AZURE_STORAGE", "azure_storage" in FLAGS.filesystem
        )
    )

    cargs.append(cmake_core_enable("TRITON_ENABLE_ENSEMBLE", "ensemble" in backends))
    cargs.append(cmake_core_enable("TRITON_ENABLE_TENSORRT", "tensorrt" in backends))

    cargs += cmake_core_extra_args()
    cargs.append(cmake_dir)
    return cargs


def repoagent_repo(ra):
    return "{}_repository_agent".format(ra)


def repoagent_cmake_args(images, components, ra, install_dir):
    args = []

    # Repo agents fetch core from ${TRITON_REPO_ORGANIZATION}/core.git, which
    # is upstream triton-inference-server/core. The ROCm core tag exists only in
    # the ROCm fork, so use the upstream release tag instead. An agent compiles
    # against core's public headers only, and those are identical in the fork.
    # A local core checkout, when provided, still overrides this through the
    # FETCHCONTENT_SOURCE_DIR_REPO-CORE argument added below.
    core_tag = FLAGS.upstream_core_tag if FLAGS.enable_rocm else components["core"]

    cargs = args + [
        cmake_repoagent_arg("CMAKE_BUILD_TYPE", None, FLAGS.build_type),
        cmake_repoagent_arg("CMAKE_INSTALL_PREFIX", "PATH", install_dir),
        cmake_repoagent_arg(
            "TRITON_REPO_ORGANIZATION", "STRING", FLAGS.github_organization
        ),
        cmake_repoagent_arg("TRITON_COMMON_REPO_TAG", "STRING", components["common"]),
        cmake_repoagent_arg("TRITON_CORE_REPO_TAG", "STRING", core_tag),
    ]

    cargs.append(cmake_repoagent_enable("TRITON_ENABLE_GPU", FLAGS.enable_gpu))
    cargs.append(cmake_repoagent_enable("TRITON_ENABLE_ROCM", FLAGS.enable_rocm))
    cargs.append(cmake_repoagent_arg("TRITON_LINUX_DISTRO", "STRING", FLAGS.linux_distro))
    cargs += cmake_repoagent_extra_args()
    cargs.append("..")
    return cargs


def cache_repo(cache):
    # example: "local", or "redis"
    return "{}_cache".format(cache)


def cache_cmake_args(images, components, cache, install_dir):
    args = []

    cargs = args + [
        cmake_cache_arg("CMAKE_BUILD_TYPE", None, FLAGS.build_type),
        cmake_cache_arg("CMAKE_INSTALL_PREFIX", "PATH", install_dir),
        cmake_cache_arg(
            "TRITON_REPO_ORGANIZATION", "STRING", FLAGS.github_organization
        ),
        cmake_cache_arg("TRITON_COMMON_REPO_TAG", "STRING", components["common"]),
        cmake_cache_arg("TRITON_CORE_REPO_TAG", "STRING", components["core"]),
    ]

    cargs.append(cmake_cache_enable("TRITON_ENABLE_GPU", FLAGS.enable_gpu))
    cargs.append(cmake_cache_enable("TRITON_ENABLE_ROCM", FLAGS.enable_rocm))
    cargs.append(cmake_cache_arg("TRITON_LINUX_DISTRO", "STRING", FLAGS.linux_distro))
    cargs += cmake_cache_extra_args()
    cargs.append("..")
    return cargs


def backend_repo(be):
    return "{}_backend".format(be)


def backend_cmake_args(images, components, be, install_dir, library_paths):
    cmake_build_type = FLAGS.build_type

    if be == "onnxruntime":
        args = onnxruntime_cmake_args(images, library_paths)
    elif be == "openvino":
        args = openvino_cmake_args()
    elif be == "dali":
        args = dali_cmake_args()
    elif be == "pytorch":
        args = pytorch_cmake_args(images)
    elif be == "armnn_tflite":
        args = armnn_tflite_cmake_args()
    elif be == "fil":
        args = fil_cmake_args(images)
        # DLIS-4618: FIL backend fails debug build, so override it for now.
        cmake_build_type = "Release"
    elif be == "fastertransformer":
        args = fastertransformer_cmake_args()
    elif be == "tensorrt":
        args = tensorrt_cmake_args()
    elif be == "tensorrtllm":
        args = tensorrtllm_cmake_args(images)
    elif be == "tensorflow" and FLAGS.enable_rocm:
        args = tensorflow_rocm_cmake_args()
    else:
        args = []

    core_repo_tag = components["core"]
    backend_repo_tag = components["backend"]
    if be == "tensorflow" and FLAGS.enable_rocm:
        core_repo_tag = "rocm10.2_r26.10"
        backend_repo_tag = "rocm10.2_r26.10"

    cargs = args + [
        cmake_backend_arg(be, "CMAKE_BUILD_TYPE", None, cmake_build_type),
        cmake_backend_arg(be, "CMAKE_INSTALL_PREFIX", "PATH", install_dir),
        cmake_backend_arg(
            be, "TRITON_REPO_ORGANIZATION", "STRING", FLAGS.github_organization
        ),
        cmake_backend_arg(be, "TRITON_COMMON_REPO_TAG", "STRING", components["common"]),
        cmake_backend_arg(be, "TRITON_CORE_REPO_TAG", "STRING", core_repo_tag),
        cmake_backend_arg(
            be, "TRITON_BACKEND_REPO_TAG", "STRING", backend_repo_tag
        ),
    ]

    # Build backends against the bind-mounted core and backend checkouts, the
    # same trees the server uses, instead of fetching their repo tags.
    if FLAGS.enable_rocm and FLAGS.linux_distro == "debian" and be != "tensorflow":
        local_dests = {dest for _, dest in rocm_local_src_bind_mounts()}
        for repo, dest in (("REPO-CORE", "/mnt/core"), ("REPO-BACKEND", "/mnt/backend")):
            if dest in local_dests:
                cargs.append(
                    cmake_backend_arg(be, f"FETCHCONTENT_SOURCE_DIR_{repo}", "PATH", dest)
                )

    cargs.append(cmake_backend_enable(be, "TRITON_ENABLE_GPU", FLAGS.enable_gpu))
    cargs.append(cmake_backend_enable(be, "TRITON_ENABLE_ROCM", FLAGS.enable_rocm))
    cargs.append(cmake_backend_arg(be, "TRITON_LINUX_DISTRO", "STRING", FLAGS.linux_distro))
    if FLAGS.enable_rocm and FLAGS.linux_distro == "debian":
        cargs.append(
            cmake_backend_arg(
                be, "Python3_EXECUTABLE", "FILEPATH", "/usr/local/bin/python3"
            )
        )
        cargs.append(
            cmake_backend_arg(
                be, "Python_EXECUTABLE", "FILEPATH", "/usr/local/bin/python3"
            )
        )
    cargs.append(
        cmake_backend_enable(be, "TRITON_ENABLE_MALI_GPU", FLAGS.enable_mali_gpu)
    )
    cargs.append(cmake_backend_enable(be, "TRITON_ENABLE_STATS", FLAGS.enable_stats))
    cargs.append(
        cmake_backend_enable(be, "TRITON_ENABLE_METRICS", FLAGS.enable_metrics)
    )

    if target_platform() == "igpu":
        print(
            "Warning: Detected iGPU build, backend utility 'device memory tracker' will be disabled as iGPU doesn't contain required version of the library."
        )
        cargs.append(cmake_backend_enable(be, "TRITON_ENABLE_MEMORY_TRACKER", False))
    elif FLAGS.enable_gpu:
        cargs.append(cmake_backend_enable(be, "TRITON_ENABLE_MEMORY_TRACKER", True))

    cargs += cmake_backend_extra_args(be)
    if be == "tensorrtllm":
        cargs.append("-S ../triton_backend/inflight_batcher_llm -B .")

    else:
        cargs.append("..")
    return cargs


def pytorch_cmake_args(images):
    if FLAGS.enable_rocm:
        cargs = [
            cmake_backend_arg(
                "pytorch", "CMAKE_PREFIX_PATH", "STRING",
                "`python3 -c 'import torch;print(torch.utils.cmake_prefix_path)'`;/opt/rocm"
            ),
            cmake_backend_arg(
                "pytorch", "TRITON_HIPIFY_PERL", "STRING",
                "/opt/rocm/bin/hipify-perl"
            ),
            cmake_backend_arg(
                "pytorch", "TRITON_ROCM_HOME", "PATH",
                "/opt/rocm"
            ),
            cmake_backend_enable("pytorch", "TRITON_PYTORCH_ENABLE_TORCHVISION", False),
            cmake_backend_enable("pytorch", "TRITON_PYTORCH_NVSHMEM", False),
        ]
        return cargs

    if "pytorch" in images:
        image = images["pytorch"]
    else:
        image = "nvcr.io/nvidia/pytorch:{}-py3".format(FLAGS.upstream_container_version)
    cargs = [
        cmake_backend_arg("pytorch", "TRITON_PYTORCH_DOCKER_IMAGE", None, image),
    ]

    # TODO: TPRD-372 TorchTRT extension is not currently supported by our manylinux build
    # TODO: TPRD-373 NVTX extension is not currently supported by our manylinux build
    if target_platform() != "rhel":
        if FLAGS.enable_gpu:
            cargs.append(
                cmake_backend_enable("pytorch", "TRITON_PYTORCH_ENABLE_TORCHTRT", True)
            )
        cargs.append(
            cmake_backend_enable("pytorch", "TRITON_ENABLE_NVTX", FLAGS.enable_nvtx)
        )
        if target_platform() == "igpu":
            cargs.append(
                cmake_backend_enable("pytorch", "TRITON_PYTORCH_NVSHMEM", False)
            )
    return cargs


def onnxruntime_cmake_args(images, library_paths):
    cargs = [
        cmake_backend_arg(
            "onnxruntime",
            "TRITON_BUILD_ONNXRUNTIME_VERSION",
            None,
            os.getenv("TRITON_BUILD_ONNXRUNTIME_VERSION")
            if os.getenv("TRITON_BUILD_ONNXRUNTIME_VERSION")
            else FLAGS.ort_version,
        )
    ]

    # TRITON_ENABLE_GPU is already set for all backends in backend_cmake_args()
    if FLAGS.enable_gpu:
        # TODO: TPRD-712 TensorRT is not currently supported by our RHEL build for SBSA.
        if target_platform() != "rhel" or (
            target_platform() == "rhel" and target_machine() == "x86_64"
        ):
            cargs.append(
                cmake_backend_enable(
                    "onnxruntime", "TRITON_ENABLE_ONNXRUNTIME_TENSORRT", True
                )
            )

    if FLAGS.enable_rocm:
        # ROCm execution provider is deprecated
        # cargs.append(
        #     cmake_backend_enable(
        #         "onnxruntime", "TRITON_ENABLE_ONNXRUNTIME_ROCM", True
        #     )
        # )
        # MIGraphX support is provided by the out-of-tree plugin EP
        # (onnxruntime-ep-amdgpu -> libmigraphx-ep.so). Enabling this flag builds
        # and stages the plugin and compiles the backend's MIGraphX accelerator
        # handling (which registers/appends the plugin at runtime). The built-in
        # MIGraphX EP is no longer compiled into ONNX Runtime core.
        cargs.append(
            cmake_backend_enable(
                "onnxruntime", "TRITON_ENABLE_ONNXRUNTIME_MIGRAPHX", True
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ROCM_HOME",
                None,
                "/opt/rocm/",
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ONNXRUNTIME_REPO",
                None,
                FLAGS.ort_repo,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ONNXRUNTIME_BRANCH",
                None,
                FLAGS.ort_branch,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_REPO",
                None,
                FLAGS.migraphx_repo,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_BRANCH",
                None,
                FLAGS.migraphx_branch,
            )
        )
        # MIGraphX provisioning mode: 'source' (build --migraphx-branch, reusing
        # a prebuilt rocMLIR) or 'package' (pull prebuilt amdrocm-migraphx debs
        # and skip the MIGraphX/rocMLIR source builds).
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_BUILD_MODE",
                None,
                FLAGS.migraphx_build_mode,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_PACKAGE_URL",
                None,
                FLAGS.migraphx_package_url,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_PACKAGE_VERSION",
                None,
                FLAGS.migraphx_package_version,
            )
        )
        # rocmlirTriton (librockCompiler) source. Prebuilt once into its own
        # cached Docker layer so the expensive LLVM/MLIR compile is decoupled
        # from the MIGraphX/EP source; MIGraphX links the prebuilt rocMLIR
        # package instead of rebuilding it. The commit must be the
        # ROCm/rocmlirTriton ref in MIGraphX's requirements.txt, or a commit
        # on that ref.
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ROCMLIR_REPO",
                None,
                FLAGS.rocmlir_repo,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ROCMLIR_COMMIT",
                None,
                FLAGS.rocmlir_commit,
            )
        )
        # MIGraphX plugin EP (onnxruntime-ep-amdgpu) source for build-from-source.
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_EP_REPO",
                None,
                FLAGS.migraphx_ep_repo,
            )
        )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_EP_BRANCH",
                None,
                FLAGS.migraphx_ep_branch,
            )
        )
        # Cache-bust token for just the MIGraphX plugin EP (onnxruntime-ep-amdgpu)
        # Docker build stage. A fresh value per invocation makes Docker rebuild only
        # the EP (picking up new commits on its branch) while reusing the cached
        # MIGraphX-from-source and prebuilt ONNX Runtime core layers. Pin
        # TRITON_BUILD_MIGRAPHX_EP_CACHE_BUST in the environment to a fixed value to
        # also cache the EP layer across builds.
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_MIGRAPHX_EP_CACHE_BUST",
                None,
                os.getenv(
                    "TRITON_BUILD_MIGRAPHX_EP_CACHE_BUST", str(int(time.time()))
                ),
            )
        )

    # Pass same base image as main container
    effective_base = None
    if "base" in images:
        effective_base = images["base"]
    elif FLAGS.enable_rocm:
        if FLAGS.linux_distro == "debian":
            effective_base = get_base_image_rocm_debian()
        elif FLAGS.linux_distro == "ubuntu":
            effective_base = get_base_image_rocm_ubuntu()

    if target_platform() == "windows":
        if effective_base is not None:
            cargs.append(
                cmake_backend_arg(
                    "onnxruntime", "TRITON_BUILD_CONTAINER", None, effective_base
                )
            )
    else:
        if effective_base is not None:
            cargs.append(
                cmake_backend_arg(
                    "onnxruntime", "TRITON_BUILD_CONTAINER", None, effective_base
                )
            )
        else:
            cargs.append(
                cmake_backend_arg(
                    "onnxruntime",
                    "TRITON_BUILD_CONTAINER_VERSION",
                    None,
                    FLAGS.upstream_container_version,
                )
            )

        # TODO: TPRD-333 OpenVino extension is not currently supported by our manylinux build
        # Skip OpenVINO for ROCm: the ROCm onnxruntime base image does not include OpenVINO libs
        if (
            (target_machine() != "aarch64")
            and (target_platform() != "rhel")
            and (FLAGS.ort_openvino_version is not None)
            and (not FLAGS.enable_rocm)
        ):
            cargs.append(
                cmake_backend_enable(
                    "onnxruntime", "TRITON_ENABLE_ONNXRUNTIME_OPENVINO", True
                )
            )
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_ONNXRUNTIME_OPENVINO_VERSION",
                None,
                FLAGS.ort_openvino_version,
            )
        )

    if (target_platform() == "igpu") or (target_platform() == "rhel"):
        cargs.append(
            cmake_backend_arg(
                "onnxruntime",
                "TRITON_BUILD_TARGET_PLATFORM",
                None,
                target_platform(),
            )
        )

    return cargs


def openvino_cmake_args():
    cargs = [
        cmake_backend_arg(
            "openvino",
            "TRITON_BUILD_OPENVINO_VERSION",
            None,
            FLAGS.standalone_openvino_version,
        )
    ]
    cargs.append(
        cmake_backend_arg(
            "openvino",
            "TRITON_BUILD_CONTAINER",
            None,
            images.get("base", default_build_container_image()),
        )
    )
    return cargs


def tensorrt_cmake_args():
    cargs = [
        cmake_backend_enable("tensorrt", "TRITON_ENABLE_NVTX", FLAGS.enable_nvtx),
    ]

    return cargs


def dali_cmake_args():
    return [
        cmake_backend_enable("dali", "TRITON_DALI_SKIP_DOWNLOAD", False),
    ]


def fil_cmake_args(images):
    cargs = [cmake_backend_enable("fil", "TRITON_FIL_DOCKER_BUILD", True)]
    if "base" in images:
        cargs.append(
            cmake_backend_arg("fil", "TRITON_BUILD_CONTAINER", None, images["base"])
        )
    else:
        cargs.append(
            cmake_backend_arg(
                "fil",
                "TRITON_BUILD_CONTAINER_VERSION",
                None,
                FLAGS.upstream_container_version,
            )
        )

    return cargs


def armnn_tflite_cmake_args():
    return [
        cmake_backend_arg("armnn_tflite", "JOBS", None, multiprocessing.cpu_count()),
    ]


def fastertransformer_cmake_args():
    print("Warning: FasterTransformer backend is not officially supported.")
    cargs = [
        cmake_backend_arg(
            "fastertransformer", "CMAKE_EXPORT_COMPILE_COMMANDS", None, 1
        ),
        cmake_backend_arg("fastertransformer", "ENABLE_FP8", None, "OFF"),
    ]
    return cargs


def tensorrtllm_cmake_args(images):
    cargs = []
    cargs.append(cmake_backend_enable("tensorrtllm", "USE_CXX11_ABI", True))
    return cargs


def tensorflow_rocm_cmake_args():
    """Return ROCm-specific CMake arguments for TensorFlow backend."""
    cargs = []
    cargs.append(
        cmake_backend_arg("tensorflow",
            "TRITON_BUILD_ROCM_HOME",
            None,
            "/opt/rocm/"
        )
    )
    cargs.append(
        cmake_backend_arg("tensorflow",
            "TRITON_CORE_REPO_TAG",
            None,
            "rocm10.2_r26.10"
        )
    )
    cargs.append(
        cmake_backend_arg("tensorflow",
            "TRITON_BACKEND_REPO_TAG",
            None,
            "rocm10.2_r26.10"
        )
    )
    cargs.append(
        cmake_backend_arg("tensorflow",
            "TRITON_TENSORFLOW_DOCKER_IMAGE",
            None,
            "localhost/debian12_rocm10.2.0_tensorflow" + rocm_image_suffix()
        )
    )
    return cargs


def install_dcgm_libraries(dcgm_version, target_machine):
    if dcgm_version == "":
        fail(
            "unable to determine default repo-tag, DCGM version not known for {}".format(
                FLAGS.version
            )
        )
        return ""

    # The -core package pins every sub-package (libdcgm, modules, ...) to its
    # own exact version, so they are discovered from its metadata rather than
    # listed by name, which differs between DCGM releases.
    if target_platform() == "rhel":
        install = r"""
RUN dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/@ARCH@/cuda-rhel8.repo \
    && dnf clean expire-cache \
    && dnf makecache --refresh \
    && V=1:$DCGM_VERSION \
    && DEPS=$(dnf -q repoquery --requires datacenter-gpu-manager-4-core-$V \
              | awk -v v="= $V" 'index($0, v) {print $1"-"$3}') \
    && dnf install --assumeyes \
              datacenter-gpu-manager-4-core-$V \
              datacenter-gpu-manager-4-devel-$V \
              $DEPS
"""
    else:
        install = r"""
RUN curl -o /tmp/cuda-keyring.deb \
          https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/@ARCH@/cuda-keyring_1.1-1_all.deb \
      && apt install /tmp/cuda-keyring.deb \
      && rm /tmp/cuda-keyring.deb \
      && apt update -qq \
      && V=1:$DCGM_VERSION \
      && DEPS=$(apt-cache show datacenter-gpu-manager-4-core=$V \
                | sed -n 's/^Depends: //p' | tr ',' '\n' \
                | awk -v v="(= $V)" -v V="$V" 'index($0, v) {print $1"="V}') \
      && apt install --yes --no-install-recommends \
                datacenter-gpu-manager-4-core=$V \
                datacenter-gpu-manager-4-dev=$V \
                $DEPS
"""
    arch = "sbsa" if target_machine == "aarch64" else "x86_64"
    return (
        "\nENV DCGM_VERSION {}\n".format(dcgm_version)
        + "# Install DCGM. Steps from https://developer.nvidia.com/dcgm#Downloads"
        + install.replace("@ARCH@", arch)
    )


# Keys that 'docker build --secret' accepts. A spec may also carry keys that
# only the Dockerfile side understands ('target', 'required', 'mode', ...);
# passing those to the build command is an error, so they are filtered out.
DOCKER_BUILD_SECRET_KEYS = ("id", "src", "source", "env", "type")

# Id whose secret is mounted over the apt source list, and where it lands when
# the spec does not say.
APT_SOURCES_SECRET_ID = "apt_sources"
APT_SOURCES_DEFAULT_TARGET = "/etc/apt/sources.list.d/nvidia-artifactory-ubuntu.list"

# Variable holding a git config, and where the build container writes it out.
# The container is handed the contents rather than the file because docker
# resolves a bind mount source on the daemon, which need not share a filesystem
# with this script, and silently mounts a directory when it finds nothing there.
GIT_CONFIG_CONTENT_ENV = "TRITON_GITCONFIG"
GIT_CONFIG_CONTAINER_PATH = "/tmp/gitconfig"


def parse_secret_spec(spec):
    """Split a Docker secret spec into ordered (key, value) pairs.

    Docker does not require any particular field order, so callers look up
    keys by name rather than by position.
    """
    fields = []
    for field in spec.split(","):
        key, _, value = field.partition("=")
        key = key.strip()
        if key:
            fields.append((key, value.strip()))
    return fields


def secret_spec_value(spec, name):
    """Return the value of one field of a secret spec, or "" when unset."""
    for key, value in parse_secret_spec(spec):
        if key == name:
            return value
    return ""


def secret_spec_id(spec):
    """Return the 'id' of a Docker secret spec, or "" when it has none."""
    return secret_spec_value(spec, "id")


def declared_secret_specs():
    """Every --docker-build-secret spec, in the order it was given."""
    return [spec for spec in getattr(FLAGS, "docker_build_secret", None) or [] if spec]


def declared_secret_ids():
    """Ids of every secret supplied with --docker-build-secret."""
    return {i for i in (secret_spec_id(s) for s in declared_secret_specs()) if i}


def secret_build_args():
    """Return the '--secret' arguments to forward to 'docker build'.

    Only the keys the build command understands are forwarded. Keys that
    belong to the Dockerfile mount are dropped here and applied where the
    Dockerfile is generated instead.
    """
    args = []
    for spec in declared_secret_specs():
        fields = [
            "{}={}".format(key, value)
            for key, value in parse_secret_spec(spec)
            if key in DOCKER_BUILD_SECRET_KEYS
        ]
        if fields:
            args.append("--secret {}".format(",".join(fields)))
    return args


def apt_sources_secret_mount():
    """Return the RUN mount flag that overlays the apt source list, or an
    empty string when no such secret was requested.

    The mount point comes from the spec's 'target' when it has one, so
    '--docker-build-secret id=apt_sources,src=<path>,target=<path>' controls
    where the list lands. Without a 'target' it defaults to the NVIDIA
    Artifactory source list. When the secret is absent this returns "" and the
    generated Dockerfiles are byte-identical to a build without this feature.
    """
    for spec in declared_secret_specs():
        if secret_spec_id(spec) != APT_SOURCES_SECRET_ID:
            continue
        target = secret_spec_value(spec, "target") or APT_SOURCES_DEFAULT_TARGET
        return "--mount=type=secret,id={},target={},required=false ".format(
            APT_SOURCES_SECRET_ID, target
        )
    return ""


def mount_apt_sources_secret(df):
    """Prefix every 'RUN apt-get update' in df with the apt source list mount.

    A secret mount is scoped to a single RUN instruction, so every apt step
    that should resolve through the mirror needs its own.

    The first step of the build base is included even though it is the step
    that installs ca-certificates. On a base image that already carries them
    the step resolves through the mirror like any other. On one that does not,
    apt reports the failed TLS handshake, still exits 0, and installs from the
    distribution repositories, so the step behaves as it did before the mount
    was added.
    """
    mount = apt_sources_secret_mount()
    if not mount:
        return df

    marker = "RUN apt-get update"
    return df.replace(marker, "RUN " + mount + "apt-get update")


def create_dockerfile_buildbase_rhel(ddir, dockerfile_name, argmap):
    df = """
ARG TRITON_VERSION={}
ARG TRITON_CONTAINER_VERSION={}
ARG BASE_IMAGE={}
""".format(
        argmap["TRITON_VERSION"],
        argmap["TRITON_CONTAINER_VERSION"],
        argmap["BASE_IMAGE"],
    )

    df += """
FROM ${BASE_IMAGE}

ARG TRITON_VERSION
ARG TRITON_CONTAINER_VERSION
ENV PIP_BREAK_SYSTEM_PACKAGES=1 CMAKE_POLICY_VERSION_MINIMUM=3.5
"""
    df += """
# Install docker docker buildx
RUN yum install -y ca-certificates curl gnupg yum-utils \\
      && yum-config-manager --add-repo https://download.docker.com/linux/rhel/docker-ce.repo \\
      && yum install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
#   && yum install -y docker.io docker-buildx-plugin

# libcurl4-openSSL-dev is needed for GCS
# python3-dev is needed by Torchvision
# python3-pip and libarchive-dev is needed by python backend
# libxml2-dev is needed for Azure Storage
# scons is needed for armnn_tflite backend build dep
RUN yum install -y \\
            autoconf \\
            automake \\
            bzip2-devel \\
            ca-certificates \\
            git \\
            gperf \\
            gperftools-devel \\
            libarchive-devel \\
            libb64-devel \\
            libcurl-devel \\
            libtool \\
            libxml2-devel \\
            ncurses-devel \\
            numactl-devel \\
            openssl-devel \\
            pkg-config \\
            rapidjson-devel \\
            re2-devel \\
            readline-devel \\
            unzip \\
            wget \\
            xz-devel \\
            zlib-devel
"""
    if argmap["NVIDIA_BUILD_ID"] is not None:
        df += """
ENV BUILD_NUMBER={}
""".format(
            argmap["NVIDIA_BUILD_ID"]
        )

    if os.getenv("CCACHE_REMOTE_ONLY") and os.getenv("CCACHE_REMOTE_STORAGE"):
        df += """
RUN curl -k -s -L https://github.com/ccache/ccache/archive/refs/tags/v4.10.2.tar.gz -o /tmp/ccache.tar.gz \\
    && tar -xzf /tmp/ccache.tar.gz -C /tmp \\
    && cmake -D CMAKE_BUILD_TYPE=Release -S /tmp/ccache-4.10.2 -B /tmp/build \\
    && cmake --build /tmp/build -j$(nproc) -t install \\
    && rm -rf /tmp/ccache.tar.gz /tmp/ccache-4.10.2 /tmp/build

ENV CCACHE_REMOTE_ONLY="true" \\
    CCACHE_REMOTE_STORAGE="{}" \\
    CMAKE_CXX_COMPILER_LAUNCHER="ccache" \\
    CMAKE_C_COMPILER_LAUNCHER="ccache" \\
    CMAKE_CUDA_COMPILER_LAUNCHER="ccache"

RUN ccache -p
""".format(
            os.getenv("CCACHE_REMOTE_STORAGE")
        )
    df += set_python_location_to_manylinux_for_rhel()
    df += restore_embeddable_python_lib_rhel()
    df += """

RUN pip3 install --upgrade pip \\
      && pip3 install --upgrade \\
          auditwheel \\
          build \\
          cmake==4.0.3 \\
          docker \\
          patchelf==0.17.2 \\
          scons \\
          setuptools \\
          virtualenv \\
          wheel
"""
    df += f"""
# Install boost version >= 1.78 for boost::span
# Current libboost-dev apt packages are < 1.78, so install from tar.gz
# Remove existing /usr/include/boost first so mv replaces it
RUN wget -O /tmp/boost.tar.gz {FLAGS.boost_url} \\
      && sha256sum /tmp/boost.tar.gz | grep {FLAGS.boost_sha256} \\
      && (cd /tmp && tar xzf boost.tar.gz) \\
      && rm -rf /usr/include/boost \\
      && mv /tmp/boost_1_80_0/boost /usr/include/boost
"""

    if FLAGS.enable_gpu:
        df += install_dcgm_libraries(argmap["DCGM_VERSION"], target_machine())
    df += """
ENV TRITON_SERVER_VERSION ${TRITON_VERSION}
ENV NVIDIA_TRITON_SERVER_VERSION ${TRITON_CONTAINER_VERSION}
"""

    df += """
WORKDIR /workspace
RUN rm -fr *
COPY . .
ENTRYPOINT []
"""

    with open(os.path.join(ddir, dockerfile_name), "w") as dfile:
        dfile.write(df)


def create_dockerfile_buildbase(ddir, dockerfile_name, argmap):
    df = """
ARG TRITON_VERSION={}
ARG TRITON_CONTAINER_VERSION={}
ARG BASE_IMAGE={}
""".format(
        argmap["TRITON_VERSION"],
        argmap["TRITON_CONTAINER_VERSION"],
        argmap["BASE_IMAGE"],
    )

    df += """
FROM ${BASE_IMAGE}

ARG TRITON_VERSION
ARG TRITON_CONTAINER_VERSION
ENV PIP_BREAK_SYSTEM_PACKAGES=1 CMAKE_POLICY_VERSION_MINIMUM=3.5
"""
    if argmap["NVIDIA_BUILD_ID"] is not None:
        df += """
ENV BUILD_NUMBER={}
""".format(
            argmap["NVIDIA_BUILD_ID"]
        )

    # Install the windows- or linux-specific buildbase dependencies
    if target_platform() == "windows":
        df += """
RUN python3 -m pip install build

SHELL ["cmd", "/S", "/C"]
"""
    else:
        # Install Docker in buildbase for all Linux (Debian and Ubuntu, including ROCm). Static 25.x (API 1.44+) for daemon compatibility.
        df += """
# Ensure apt-get won't prompt for selecting options
ENV DEBIAN_FRONTEND=noninteractive

# Install Docker client 25.0.x (API 1.44+) for compatibility with daemon minimum API 1.44
ENV DOCKER_VERSION=25.0.5
RUN apt-get update \\
      && apt-get install -y --no-install-recommends ca-certificates wget \\
      && rm -rf /var/lib/apt/lists/* \\
      && set -eux \\
      && wget -q "https://download.docker.com/linux/static/stable/x86_64/docker-${DOCKER_VERSION}.tgz" -O /tmp/docker.tgz \\
      && tar -xzf /tmp/docker.tgz -C /tmp \\
      && mv /tmp/docker/docker /usr/local/bin/docker \\
      && rm -rf /tmp/docker /tmp/docker.tgz \\
      && chmod +x /usr/local/bin/docker \\
      && docker version || true
"""
        df += """
# libcurl4-openSSL-dev is needed for GCS
# python3-dev is needed by Torchvision
# python3-pip and libarchive-dev is needed by python backend
# libxml2-dev is needed for Azure Storage
# scons is needed for armnn_tflite backend build dep
RUN apt-get update \\
      && apt-get install -y --no-install-recommends \\
            ca-certificates \\
            autoconf \\
            automake \\
            build-essential \\
            git \\
            gperf \\
            libre2-dev \\
            libssl-dev \\
            libtool \\
            libcurl4-openssl-dev \\
            libb64-dev \\
            libgoogle-perftools-dev \\
            python3-dev \\
            python3-pip \\
            python3-wheel \\
            python3-setuptools \\
            rapidjson-dev \\
            scons \\
            software-properties-common \\
            pkg-config \\
            unzip \\
            wget \\
            zlib1g-dev \\
            libarchive-dev \\
            libxml2-dev \\
            libnuma-dev \\
            wget \\
      && rm -rf /var/lib/apt/lists/*

RUN pip3 install --upgrade \\
          auditwheel \\
          build \\
          docker \\
          virtualenv \\
          patchelf==0.17.2 \\
          cmake==4.0.3 \\
          pybind11[global]
"""

        # Debian 12: curl's CMake looks for libpsl.h, libssh2.h, and idn2.h.
        # The base has the runtime libraries only, so the third-party curl
        # configure fails without these -dev packages.
        if getattr(FLAGS, "linux_distro", "ubuntu") == "debian":
            df += """
RUN apt-get update && apt-get install -y --no-install-recommends \\
      libpsl-dev \\
      libssh2-1-dev \\
      libidn2-dev \\
    && rm -rf /var/lib/apt/lists/*
# core/python/build_wheel.py imports distutils. Python 3.12 (vLLM card) has
# no stdlib distutils, so keep setuptools (which provides it) in the builder.
RUN python3 -m pip install --no-cache-dir --break-system-packages "setuptools>=70,<81" wheel
"""

        # Debian 12: libboost-dev is 1.74 (< 1.78), so install Boost from tarball.
        # Ubuntu 24.04: libboost-dev is >= 1.78 and provides BoostConfig.cmake; use apt.
        if getattr(FLAGS, "linux_distro", "ubuntu") == "debian":
            df += f"""
# Install boost version >= 1.78 for boost::span (Debian 12 apt has only 1.74)
# Remove existing /usr/include/boost first so mv replaces it (else mv creates boost/boost/)
RUN wget -O /tmp/boost.tar.gz {FLAGS.boost_url} \\
      && sha256sum /tmp/boost.tar.gz | grep {FLAGS.boost_sha256} \\
      && (cd /tmp && tar xzf boost.tar.gz) \\
      && rm -rf /usr/include/boost \\
      && mv /tmp/boost_1_80_0/boost /usr/include/boost
"""
        else:
            df += """
# Install boost (Ubuntu base has >= 1.78; provides BoostConfig.cmake)
RUN apt-get update \\
      && apt-get install -y --no-install-recommends libboost-dev \\
      && rm -rf /var/lib/apt/lists/*
"""

        if FLAGS.enable_gpu:
            df += install_dcgm_libraries(argmap["DCGM_VERSION"], target_machine())

        # Set ROCm environment variables for CMake to find HIP
        # ROCm, MIGraphX, and ONNX Runtime already installed in base image
        if FLAGS.enable_rocm:
            df += """
# ROCm, MIGraphX, and ONNX Runtime already installed in base image
# Add user to video and render groups for GPU access
RUN groupadd -f video && groupadd -f render

# Set ROCm environment variables for CMake to find HIP
ENV ROCM_PATH=/opt/rocm
ENV HIP_PATH=/opt/rocm
ENV CMAKE_PREFIX_PATH=/opt/rocm:/opt/rocm/lib/cmake:${CMAKE_PREFIX_PATH}
"""
            # Install PyTorch ROCm wheel for the pytorch backend build
            pytorch_requested = any(
                b.split(":")[0] == "pytorch" for b in FLAGS.backend
            )
            if pytorch_requested:
                if FLAGS.linux_distro == "debian":
                    # cp312 ROCm 10.2 wheels from whl-next.
                    # device-all downloads every gfx* package and filled the
                    # disk; install only the arches this build targets.
                    torch_archs = [
                        a.strip()
                        for a in (FLAGS.rocm_arch or "gfx942,gfx950").split(",")
                        if a.strip()
                    ]
                    torch_extra = ",".join(f"device-{a}" for a in torch_archs)
                    df += f"""
# Install PyTorch for ROCm (needed by pytorch backend build)
RUN pip3 install --no-cache-dir wheel && \\
    pip3 install --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ \\
      --extra-index-url https://pypi.org/simple \\
      "torch[{torch_extra}]==2.14.0+rocm10.2.0" \\
      "torchvision[{torch_extra}]==0.29.0+rocm10.2.0"
"""
                else:
                    # Ubuntu base image ships ROCm 7.2.x: keep the previous wheels
                    df += """
# Install PyTorch for ROCm (needed by pytorch backend build)
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/rocm7.2
"""
                df += """
# Create missing generated header required by PyTorch ROCm wheel
RUN TORCH_INC=$(python3 -c "import torch; import os; print(os.path.join(os.path.dirname(torch.__file__), 'include'))") && \\
    mkdir -p "${TORCH_INC}/c10/cuda/impl" && \\
    printf '#pragma once\\n#define C10_CUDA_BUILD_SHARED_LIBS\\n' \\
      > "${TORCH_INC}/c10/cuda/impl/cuda_cmake_macros.h"
"""

    df += """
ENV TRITON_SERVER_VERSION ${TRITON_VERSION}
ENV NVIDIA_TRITON_SERVER_VERSION ${TRITON_CONTAINER_VERSION}
"""

    if os.getenv("CCACHE_REMOTE_ONLY") and os.getenv("CCACHE_REMOTE_STORAGE"):
        df += """
ENV CCACHE_REMOTE_ONLY="true" \\
    CCACHE_REMOTE_STORAGE="{}" \\
    CMAKE_CXX_COMPILER_LAUNCHER="ccache" \\
    CMAKE_C_COMPILER_LAUNCHER="ccache" \\
    CMAKE_CUDA_COMPILER_LAUNCHER="ccache"

RUN apt-get update \\
      && apt-get install -y --no-install-recommends ccache && ccache -p \\
      && rm -rf /var/lib/apt/lists/*
""".format(
            os.getenv("CCACHE_REMOTE_STORAGE")
        )

    # Copy in the triton source. We remove existing contents first in
    # case the FROM container has something there already.
    if target_platform() == "windows":
        df += """
WORKDIR /workspace
RUN rmdir /S/Q * || exit 0
COPY . .
"""
    else:
        df += """
WORKDIR /workspace
RUN rm -fr *
COPY . .
ENTRYPOINT []
"""

    df = mount_apt_sources_secret(df)

    with open(os.path.join(ddir, dockerfile_name), "w") as dfile:
        dfile.write(df)

def create_dockerfile_cibase(ddir, dockerfile_name, argmap):
    df = """
ARG TRITON_VERSION={}
ARG TRITON_CONTAINER_VERSION={}
ARG BASE_IMAGE={}
""".format(
        argmap["TRITON_VERSION"],
        argmap["TRITON_CONTAINER_VERSION"],
        argmap["BASE_IMAGE"],
    )

    df += """
FROM ${BASE_IMAGE}

ARG TRITON_VERSION
ARG TRITON_CONTAINER_VERSION

COPY build/ci /workspace

WORKDIR /workspace

ENV TRITON_SERVER_VERSION ${TRITON_VERSION}
ENV NVIDIA_TRITON_SERVER_VERSION ${TRITON_CONTAINER_VERSION}
ENV PIP_BREAK_SYSTEM_PACKAGES=1
"""

    with open(os.path.join(ddir, dockerfile_name), "w") as dfile:
        dfile.write(df)


def create_dockerfile_linux(
    ddir, dockerfile_name, argmap, backends, repoagents, caches, endpoints
):
    df = """
ARG TRITON_VERSION={}
ARG TRITON_CONTAINER_VERSION={}
""".format(
        argmap["TRITON_VERSION"],
        argmap["TRITON_CONTAINER_VERSION"],
    )
    # The upstream NVIDIA vLLM image is CUDA-only. A ROCm build keeps the ROCm
    # base, which has libamdhip64.so.7 and libssh2.so.1. That CUDA image has neither.
    if (
        "vllm" in backends
        and argmap["INFERENCE_IMAGE"] is None
        and not FLAGS.enable_rocm
    ):
        argmap[
            "INFERENCE_IMAGE"
        ] = f"nvcr.io/nvidia/vllm:{FLAGS.upstream_container_version}-py3"
    df += """ARG BASE_IMAGE={}
""".format(
        argmap["INFERENCE_IMAGE"]
        if argmap["INFERENCE_IMAGE"] is not None
        else argmap["BASE_IMAGE"],
    )

    # PyTorch backends need extra CUDA and other
    # dependencies during runtime that are missing in the CPU-only base container.
    # These dependencies must be copied from the Triton Min image.
    # Skip for ROCm builds (ROCm uses a different base image).
    if (not FLAGS.enable_rocm) and (not FLAGS.enable_gpu) and ("pytorch" in backends):
        df += """
############################################################################
##  Triton Min image
############################################################################
FROM {} AS min_container

""".format(
            argmap["GPU_BASE_IMAGE"]
        )

    df += """
############################################################################
##  Production stage: Create container with just inference server executable
############################################################################
FROM ${BASE_IMAGE}

ENV PIP_BREAK_SYSTEM_PACKAGES=1
"""

    df += dockerfile_prepare_container_linux(
        argmap, backends, FLAGS.enable_gpu, FLAGS.enable_rocm, target_machine()
    )

    df += f"""
WORKDIR /opt
COPY build/install tritonserver

WORKDIR /opt/tritonserver
COPY NVIDIA_Deep_Learning_Container_License.pdf .
# TRI-1118 — fail fast if either tritonserver or tritonfrontend wheel is
# missing from /opt/tritonserver/python. The legacy `find | xargs -I` is
# a silent no-op when find returns zero matches: xargs runs the command
# zero times and the layer succeeds, masking the gap until something
# downstream (a wheel publish job, or pip install tritonfrontend)
# discovers nothing was actually installed. Check existence first.
RUN set -e; \\
    for pkg in tritonserver tritonfrontend; do \\
      wheels=$(find /opt/tritonserver/python -maxdepth 1 -type f -name "${{pkg}}-*.whl"); \\
      if [ -z "$wheels" ]; then \\
        echo "ERROR: ${{pkg}}-*.whl missing from /opt/tritonserver/python -- build did not stage the wheel into the image" >&2; \\
        exit 1; \\
      fi; \\
      printf '%s\\n' "$wheels" | xargs -I {{}} pip install --upgrade "{{}}[{FLAGS.triton_wheels_dependencies_group}]"; \\
    done

RUN pip3 install -r python/openai/requirements.txt

"""
    # Debian 12's /usr/bin/python3 is 3.11. The QA scripts used to pip-install
    # these clients after putting /usr/bin first on PATH, so the wheels landed
    # on 3.11 while the suite requires 3.12. Build them into the image for the
    # py312 interpreter instead.
    if FLAGS.enable_rocm and getattr(FLAGS, "linux_distro", "ubuntu") == "debian":
        df += """
RUN /usr/local/bin/python3 -m pip install --no-cache-dir \\
      "tritonclient[http,grpc]" \\
      "geventhttpclient<=2.3.3" \\
      requests \\
      pybind11 \\
      pytest==8.1.1 \\
      "onnx==1.22.0" \\
      "ml_dtypes<=0.5.4" \\
      "botocore>=1.43.126,<1.44" \\
      "s3transfer>=0.19,<0.20"
"""
    if not FLAGS.no_core_build:
        # Add feature labels for SageMaker endpoint
        if "sagemaker" in endpoints:
            df += """
LABEL com.amazonaws.sagemaker.capabilities.accept-bind-to-port=true
LABEL com.amazonaws.sagemaker.capabilities.multi-models=true
COPY docker/sagemaker/serve /usr/bin/.
"""
    # This is required since libcublasLt.so is not present during the build
    # stage of the PyTorch backend. Skip for ROCm builds (no CUDA library).
    if (not FLAGS.enable_rocm) and (not FLAGS.enable_gpu) and ("pytorch" in backends):
        cuda_arch = "sbsa" if target_machine() == "aarch64" else "x86_64"
        df += f"""
RUN patchelf --add-needed /usr/local/cuda/targets/{cuda_arch}-linux/lib/libcublasLt.so.13 backends/pytorch/libtorch_cuda.so
"""
    if "tensorrtllm" in backends:
        df += """
RUN ldconfig && \\
    find /opt/tritonserver -name lib*so -exec dirname {} \\; > /etc/ld.so.conf.d/tritonserver.conf && \\
    ldconfig

"""
    df = mount_apt_sources_secret(df)

    with open(os.path.join(ddir, dockerfile_name), "w") as dfile:
        dfile.write(df)


def dockerfile_prepare_container_linux(argmap, backends, enable_gpu, enable_rocm, target_machine):
    gpu_enabled = 1 if (enable_gpu or enable_rocm) else 0
    # Common steps to produce docker images shared by build.py and compose.py.
    # Sets environment variables, installs dependencies and adds entrypoint
    df = """
ARG TRITON_VERSION
ARG TRITON_CONTAINER_VERSION

ENV TRITON_SERVER_VERSION ${TRITON_VERSION}
ENV NVIDIA_TRITON_SERVER_VERSION ${TRITON_CONTAINER_VERSION}
"""
    if enable_rocm:
        df += """
LABEL com.amd.tritonserver.version="${TRITON_SERVER_VERSION}"
"""
    else:
        df += """
LABEL com.nvidia.tritonserver.version="${TRITON_SERVER_VERSION}"
"""

    df += """
ENV PATH /opt/tritonserver/bin:${PATH}
# Remove once https://github.com/openucx/ucx/pull/9148 is available
# in the min container.
ENV UCX_MEM_EVENTS no
"""

    # Necessary for libtorch.so to find correct HPCX/UCX libraries
    if "pytorch" in backends:
        if enable_rocm:
            if FLAGS.linux_distro == "debian":
                # Same wheel as the build image, only the requested GPU arches.
                torch_archs = [
                    a.strip()
                    for a in (FLAGS.rocm_arch or "gfx942,gfx950").split(",")
                    if a.strip()
                ]
                torch_extra = ",".join(f"device-{a}" for a in torch_archs)
                df += f"""
# Install PyTorch ROCm wheel in the production container for runtime libs
RUN pip3 install --no-cache-dir wheel && \\
    pip3 install --no-cache-dir --index-url https://stable.repo.amd.com/rocm/whl-next/ \\
      --extra-index-url https://pypi.org/simple \\
      "torch[{torch_extra}]==2.14.0+rocm10.2.0"
"""
            else:
                # Ubuntu base image ships ROCm 7.2.x: keep the previous wheel
                df += """
# Install PyTorch ROCm wheel in the production container for runtime libs
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/rocm7.2
"""
            df += """
# Add PyTorch libs to linker search path:
#   ldconfig  — indexes versioned .so files (e.g. libtorch_hip.so.1)
#   LD_LIBRARY_PATH — needed for unversioned .so files (e.g. libgomp.so)
RUN TORCH_LIB=$(python3 -c "import torch, os; print(os.path.join(os.path.dirname(torch.__file__), 'lib'))") \
    && echo "$TORCH_LIB" > /etc/ld.so.conf.d/pytorch.conf && ldconfig \
    && ln -sf "$TORCH_LIB" /opt/pytorch_lib
ENV LD_LIBRARY_PATH /opt/pytorch_lib:${LD_LIBRARY_PATH}
"""
            if FLAGS.linux_distro == "debian":
                # The ROCm 10 wheel does not bundle librocm-openblas.so.0 and its
                # RUNPATH points to the wheel build machine (/opt/python/...), so
                # the C++ backend cannot find it. ROCm 10 keeps host math libs
                # (OpenBLAS, ...) and bundled system libs in versioned core-10.0
                # folders that are not on the default linker path; register them
                # with ldconfig.
                df += """
# Make ROCm 10 host-math (librocm-openblas.so.0, ...) and rocm_sysdeps libs
# visible to the loader for libtorch_cpu.so / libtorch_hip.so
RUN printf '%s\\n' \\
      /opt/rocm/core-10/lib/host-math/lib \\
      /opt/rocm/core-10/lib/rocm_sysdeps/lib \\
      >> /etc/ld.so.conf.d/pytorch.conf && ldconfig
"""
        else:
            df += """
ENV LD_LIBRARY_PATH /opt/hpcx/ucc/lib/:/opt/hpcx/ucx/lib/:${LD_LIBRARY_PATH}
"""

    if enable_rocm and "tensorflow" in backends and FLAGS.linux_distro == "debian":
        # libtriton_tensorflow.so needs librocm_sysdeps_*.so with no RUNPATH to
        # them; without this they only resolve if libtensorflow_framework loads first.
        df += """
RUN echo /opt/rocm/lib/rocm_sysdeps/lib > /etc/ld.so.conf.d/rocm-sysdeps.conf && ldconfig
"""

    backend_dependencies = ""
    # libgomp1 is needed by both onnxruntime and pytorch backends
    if ("onnxruntime" in backends) or ("pytorch" in backends):
        backend_dependencies = "libgomp1"

    # libgfortran5 is needed by pytorch backend on ARM
    if ("pytorch" in backends) and (target_machine == "aarch64"):
        backend_dependencies += " libgfortran5"
    # openssh-server is needed for fastertransformer
    if "fastertransformer" in backends:
        backend_dependencies += " openssh-server"

    df += """
ENV TF_ADJUST_HUE_FUSED         1
ENV TF_ADJUST_SATURATION_FUSED  1
ENV TF_ENABLE_WINOGRAD_NONFUSED 1
ENV TF_AUTOTUNE_THRESHOLD       2
ENV TRITON_SERVER_GPU_ENABLED    {gpu_enabled}

# Create a user that can be used to run triton as
# non-root. Make sure that this user is given ID 1000. Server
# artifacts copied below remain owned by root; the triton-server
# user reads and executes them via standard group/other permissions.
ENV TRITON_SERVER_USER=triton-server
""".format(
        gpu_enabled=gpu_enabled
    )
    if not enable_rocm:
        df += """
RUN userdel tensorrt-server > /dev/null 2>&1 || true \\
      && userdel ubuntu > /dev/null 2>&1 || true \\
      && if ! id -u $TRITON_SERVER_USER > /dev/null 2>&1 ; then \\
          useradd $TRITON_SERVER_USER; \\
        fi \\
      && [ `id -u $TRITON_SERVER_USER` -eq 1000 ] \\
      && [ `id -g $TRITON_SERVER_USER` -eq 1000 ]
"""

    if target_platform() == "rhel":
        df += """
# Common dependencies.
RUN yum install -y \\
        git \\
        gperf \\
        re2-devel \\
        openssl-devel \\
        libtool \\
        libcurl-devel \\
        libb64-devel \\
        gperftools-devel \\
        wget \\
        numactl-devel
"""
        df += set_python_location_to_manylinux_for_rhel()
        df += """
RUN pip3 install patchelf==0.17.2

"""
    else:
        df += """
# Ensure apt-get won't prompt for selecting options
ENV DEBIAN_FRONTEND=noninteractive

# Common dependencies. FIXME (can any of these be conditional? For
# example libcurl only needed for GCS?)
RUN apt-get update \\
      && apt-get install -y --no-install-recommends \\
              clang \\
              curl \\
              dirmngr \\
              git \\
              gperf \\
              libb64-0d \\
              libcurl4-openssl-dev \\
              libgoogle-perftools-dev \\
              libjemalloc-dev \\
              libnuma-dev \\
              libssl-dev \\
              wget \\
              {backend_dependencies} \\
              python3-pip \\
      && rm -rf /var/lib/apt/lists/*
""".format(
            backend_dependencies=backend_dependencies
        )

    df += """
# Set TCMALLOC_RELEASE_RATE for users setting LD_PRELOAD with tcmalloc
ENV TCMALLOC_RELEASE_RATE 200
"""

    if "fastertransformer" in backends:
        be = "fastertransformer"
        url = "https://raw.githubusercontent.com/triton-inference-server/fastertransformer_backend/{}/docker/create_dockerfile_and_build.py".format(
            backends[be]
        )
        response = requests.get(url)
        spec = importlib.util.spec_from_loader(
            "fastertransformer_buildscript", loader=None, origin=url
        )
        fastertransformer_buildscript = importlib.util.module_from_spec(spec)
        exec(response.content, fastertransformer_buildscript.__dict__)
        df += fastertransformer_buildscript.create_postbuild(is_multistage_build=False)

    if enable_gpu:
        df += install_dcgm_libraries(argmap["DCGM_VERSION"], target_machine)
        # This segment will break the RHEL SBSA build. Need to determine whether
        # this is necessary to incorporate.
        if target_platform() != "rhel":
            df += """
# Extra defensive wiring for CUDA Compat lib
RUN ln -sf ${_CUDA_COMPAT_PATH}/lib.real ${_CUDA_COMPAT_PATH}/lib \\
    && echo ${_CUDA_COMPAT_PATH}/lib > /etc/ld.so.conf.d/00-cuda-compat.conf \\
    && ldconfig \\
    && rm -f ${_CUDA_COMPAT_PATH}/lib
"""
    elif enable_rocm:
        df += """
# ROCm, MIGraphX, and ONNX Runtime already installed in base image
# Set ROCm environment variables for runtime
ENV ROCM_PATH=/opt/rocm
ENV HIP_PATH=/opt/rocm
ENV CMAKE_PREFIX_PATH=/opt/rocm:/opt/rocm/lib/cmake:${CMAKE_PREFIX_PATH}
"""
    else:
        df += add_cpu_libs_to_linux_dockerfile(backends, target_machine)

    # Add dependencies needed for python backend
    if "python" in backends:
        if target_platform() == "rhel":
            df += """
# python3, python3-pip and some pip installs required for the python backend
RUN yum install -y \\
        libarchive-devel \\
        openssl-devel \\
        readline-devel
"""
            df += set_python_location_to_manylinux_for_rhel()
            df += """
RUN pip3 install --upgrade pip \\
    && pip3 install --upgrade \\
        wheel \\
        setuptools \\
        \"numpy<2\" \\
        virtualenv
"""
        else:
            df += """
# python3, python3-pip and some pip installs required for the python backend
RUN apt-get update \\
      && apt-get install -y --no-install-recommends \\
            python3 \\
            libarchive-dev \\
            python3-pip \\
            python3-wheel \\
            python3-setuptools \\
            libpython3-dev \\
      && pip3 install --upgrade \\
            \"numpy<2\" \\
            virtualenv \\
      && rm -rf /var/lib/apt/lists/*
"""

    if "vllm" in backends and enable_rocm:
        if FLAGS.linux_distro == "debian":
            # This Debian 12 base does not contain vLLM. Pin the released ROCm
            # cp312 wheel; the nightly index can drop cp312 builds.
            df += install_vllm("https://wheels.vllm.ai/rocm/", "vllm==0.34.0+rocm100")
        else:
            # vLLM engine is installed through a wheel for Ubuntu.
            df += install_vllm()
    if "tensorrtllm" in backends or ("vllm" in backends and not enable_rocm):
        df += """
ENV TRITON_CUDACRT_PATH=/usr/local/cuda/include \\
    TRITON_CUDART_PATH=/usr/local/cuda/include \\
    TRITON_CUOBJDUMP_PATH=/usr/local/cuda/bin/cuobjdump \\
    TRITON_CUPTI_PATH=/usr/local/cuda/include \\
    TRITON_NVDISASM_PATH=/usr/local/cuda/bin/nvdisasm \\
    TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas
"""

    if "dali" in backends:
        df += """
# Update Python path to include DALI
ENV PYTHONPATH=/opt/tritonserver/backends/dali/wheel/dali:$PYTHONPATH
"""

    if target_platform() == "rhel":
        repo_arch = "sbsa" if target_machine == "aarch64" else "x86_64"
        df += """
RUN dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/{repo_arch}/cuda-rhel8.repo \\
    && dnf clean expire-cache \\
    && dnf install --assumeyes libnvshmem3-cuda-13

RUN dirname  $(find /usr -name "libcudart*.so" -o  -name "libnvinf*.so" -o -name "libnvshm*" -type f) | sort -u > /etc/ld.so.conf.d/triton-cuda-libs.conf && ldconfig
""".format(
            repo_arch=repo_arch
        )

    df += """
WORKDIR /opt/tritonserver
RUN rm -fr /opt/tritonserver/*
ENV NVIDIA_PRODUCT_NAME="Triton Server"
"""
    if enable_rocm:
        df += """
COPY docker/cpu_only/ /opt/rocm/
COPY docker/entrypoint.d/ /opt/rocm/entrypoint.d/
RUN chmod +x /opt/rocm/rocm_entrypoint.sh
ENTRYPOINT ["/opt/rocm/rocm_entrypoint.sh"]
"""
        if "tensorflow" in backends and (
            "onnxruntime" in backends or "pytorch" in backends
        ):
            # The TensorFlow libraries register their GPU code in static
            # constructors, so dlopen of the TensorFlow backend can deadlock
            # against another GPU backend initializing HIP when tritonserver
            # loads models on several threads. 80-model-load-threads.sh adds
            # --model-load-thread-count=1 from this variable.
            df += """
ENV TRITON_MODEL_LOAD_THREAD_COUNT=1
"""
        if getattr(FLAGS, "mi300x_only", False):
            # 60-mi300x-check.sh reads this and refuses to start on any other GPU.
            df += """
ENV TRITON_REQUIRE_MI300X=1
LABEL com.amd.build.gpu=mi300x
"""
    else:
        df += """
COPY docker/entrypoint.d/ /opt/nvidia/entrypoint.d/
"""

    # The CPU-only build uses ubuntu as the base image, and so the
    # entrypoint files are not available in /opt/nvidia in the base
    # image, so we must provide them ourselves.
    if not enable_gpu and not enable_rocm:
        df += """
COPY docker/cpu_only/ /opt/nvidia/
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh"]
"""

    if not enable_rocm:
        df += """
COPY docker/cpu_only/ /opt/rocm/
ENTRYPOINT ["/opt/rocm/rocm_entrypoint.sh"]
"""

    df += """
ENV NVIDIA_BUILD_ID {}
LABEL com.nvidia.build.id={}
LABEL com.nvidia.build.ref={}
""".format(
        argmap["NVIDIA_BUILD_ID"], argmap["NVIDIA_BUILD_ID"], argmap["NVIDIA_BUILD_REF"]
    )
    if enable_rocm:
        for name, rev in rocm_source_revs():
            df += "LABEL com.amd.build.source.{}={}\n".format(name, rev)
    if getattr(FLAGS, "enable_coverage", False):
        # process_startup() is a no-op unless COVERAGE_PROCESS_START is set, so
        # Python backend stubs only record coverage when a test run asks for it.
        df += """
RUN python3 -m pip install --no-cache-dir coverage \\
    && echo "import coverage; coverage.process_startup()" \\
       > "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/coverage_startup.pth"
LABEL com.amd.build.coverage=1
"""
    return df


def add_cpu_libs_to_linux_dockerfile(backends, target_machine):
    df = ""
    libs_arch = "aarch64" if target_machine == "aarch64" else "x86_64"
    if "pytorch" in backends:
        # Add extra dependencies for pytorch backend.
        # Note: Even though the build is CPU-only, the version of pytorch
        # we are using depend upon libraries like cuda and cudnn. Since
        # these dependencies are not present in the ubuntu base image,
        # we must copy these from the Triton min container ourselves.
        cuda_arch = "sbsa" if target_machine == "aarch64" else "x86_64"
        df += """
RUN mkdir -p /usr/local/cuda/lib64/stubs
COPY --from=min_container /usr/local/cuda/lib64/stubs/libcusparse.so /usr/local/cuda/lib64/stubs/libcusparse.so.12
COPY --from=min_container /usr/local/cuda/lib64/stubs/libcusolver.so /usr/local/cuda/lib64/stubs/libcusolver.so.12
COPY --from=min_container /usr/local/cuda/lib64/stubs/libcurand.so /usr/local/cuda/lib64/stubs/libcurand.so.10
COPY --from=min_container /usr/local/cuda/lib64/stubs/libcufft.so /usr/local/cuda/lib64/stubs/libcufft.so.12

RUN mkdir -p /usr/local/cuda/targets/{cuda_arch}-linux/lib
COPY --from=min_container /usr/local/cuda/lib64/libcudart.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libcupti.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libnvJitLink.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libcufile.so.0 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libnvrtc.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libcusparseLt.so.0 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libnvshmem_host.so.3 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libcublasLt.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.
COPY --from=min_container /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/targets/{cuda_arch}-linux/lib/.

RUN mkdir -p /opt/hpcx/ucc/lib/ /opt/hpcx/ucx/lib/
COPY --from=min_container /opt/hpcx/ucc/lib/libucc.so.1 /opt/hpcx/ucc/lib/libucc.so.1
COPY --from=min_container /opt/hpcx/ucx/lib/libucm.so.0 /opt/hpcx/ucx/lib/libucm.so.0
COPY --from=min_container /opt/hpcx/ucx/lib/libucp.so.0 /opt/hpcx/ucx/lib/libucp.so.0
COPY --from=min_container /opt/hpcx/ucx/lib/libucs.so.0 /opt/hpcx/ucx/lib/libucs.so.0
COPY --from=min_container /opt/hpcx/ucx/lib/libuct.so.0 /opt/hpcx/ucx/lib/libuct.so.0

COPY --from=min_container /usr/lib/{libs_arch}-linux-gnu/libcudnn.so.9 /usr/lib/{libs_arch}-linux-gnu/libcudnn.so.9

# patchelf is needed to add deps of libcublasLt.so.12 to libtorch_cuda.so
RUN apt-get update \\
      && apt-get install -y --no-install-recommends openmpi-bin
RUN pip3 install patchelf==0.17.2

ENV LD_LIBRARY_PATH /usr/local/cuda/targets/{cuda_arch}-linux/lib:/usr/local/cuda/lib64/stubs:${{LD_LIBRARY_PATH}}
""".format(
            cuda_arch=cuda_arch, libs_arch=libs_arch
        )

    if "pytorch" in backends:
        # Add NCCL dependency for pytorch backend.
        # Note: Even though the build is CPU-only, the version of
        # pytorch we are using depends upon the NCCL library.
        # Since this dependency is not present in the ubuntu base image,
        # we must copy it from the Triton min container ourselves.
        df += """
COPY --from=min_container /usr/lib/{libs_arch}-linux-gnu/libnccl.so.2 /usr/lib/{libs_arch}-linux-gnu/libnccl.so.2
""".format(
            libs_arch=libs_arch
        )

    return df


def set_python_location_to_manylinux_for_rhel():
    df = """
ENV PATH="/opt/_internal/pipx/shared/bin:$PATH"
"""
    return df


def restore_embeddable_python_lib_rhel():
    # The manylinux base container configures CPython with --disable-shared,
    # so no libpython*.so is ever built, and its finalize.sh then compresses
    # every libpython*.a into static-libs-for-embedding-only.tar.xz and drops
    # the originals. triton_python_backend_stub links pybind11::embed and so
    # needs that archive. Restore it in place -- the path it unpacks to is
    # exactly the LIBDIR the interpreter's sysconfig reports, which is where
    # pybind11's FindPythonLibsNew looks.
    #
    # This deliberately fails the build if the archive is absent: without it
    # the stub link fails much later with an unresolvable -lpython<ver>.
    return """
RUN tar -xvf /opt/_internal/static-libs-for-embedding-only.tar.xz \\
        -C /opt/_internal
"""


def rocm_image_suffix():
    """Suffix of the gfx942-only base and TensorFlow images (--mi300x-only).

    The default images cover gfx942 and gfx950. With --mi300x-only the build
    uses images made with ROCM_GFX_ARCHS=gfx942 (see scripts/), tagged with
    this suffix so they never replace the two-arch images.
    """
    return "-gfx942" if getattr(FLAGS, "mi300x_only", False) else ""


def get_base_image_rocm_debian():
    """Return base image for ROCm Debian.

    The tritonserver wheel requires Python >=3.12. debian12_rocm10.2.0 ships
    Debian's 3.11, so the Debian build uses the py312 image.
    """
    return "localhost/debian12_rocm10.2.0-py312" + rocm_image_suffix()


def docker_image_exists(name):
    return (
        subprocess.run(
            ["docker", "image", "inspect", name],
            capture_output=True,
        ).returncode
        == 0
    )


def ensure_rocm_base_images():
    """Build the Debian ROCm base images if they are not present locally.

    The Debian ROCm build uses localhost/debian12_rocm10.2.0-py312 as its base.
    When it is missing, build it with the same scripts the README documents,
    so users only need to run build.py. The gfx arch list and image suffix
    come from --rocm-arch and --mi300x-only, so the scripts build the
    matching images. Existing images are reused.
    """
    if not (FLAGS.enable_rocm and FLAGS.linux_distro == "debian") or FLAGS.dryrun:
        return
    py312_image = get_base_image_rocm_debian()
    if docker_image_exists(py312_image):
        return

    base_image = "localhost/debian12_rocm10.2.0" + rocm_image_suffix()
    env = dict(os.environ)
    env["ROCM_GFX_ARCHS"] = FLAGS.rocm_arch.replace(" ", "")
    skip_base = docker_image_exists(base_image)
    env["SKIP_BASE"] = "1" if skip_base else "0"
    log(
        "Base image {} not found; building it{} (ROCM_GFX_ARCHS={}). This can "
        "take a long time.".format(
            py312_image,
            "" if skip_base else " and {}".format(base_image),
            env["ROCM_GFX_ARCHS"],
        ),
        force=True,
    )
    script = os.path.join(THIS_SCRIPT_DIR, "scripts", "build_debian12_rocm_102_py312_base.sh")
    p = subprocess.run(["bash", script], cwd=THIS_SCRIPT_DIR, env=env)
    fail_if(
        p.returncode != 0 or not docker_image_exists(py312_image),
        "failed to build base image {}".format(py312_image),
    )


def ensure_rocm_tensorflow_image(backends):
    """Build the TensorFlow ROCm image when the backend needs it and it is missing.

    The image is required only for --backend=tensorflow. Other backends, including
    a build with no --backend, do not use it.
    """
    if not (FLAGS.enable_rocm and FLAGS.linux_distro == "debian") or FLAGS.dryrun:
        return
    if "tensorflow" not in backends:
        return
    image = "localhost/debian12_rocm10.2.0_tensorflow" + rocm_image_suffix()
    if docker_image_exists(image):
        return
    log(
        "WARNING: TensorFlow image {} was not found, and --backend=tensorflow "
        "needs it. Starting that image build now (ROCM_GFX_ARCHS={}). Compiling "
        "TensorFlow takes hours.".format(image, FLAGS.rocm_arch.replace(" ", "")),
        force=True,
    )
    env = dict(os.environ)
    env["ROCM_GFX_ARCHS"] = FLAGS.rocm_arch.replace(" ", "")
    script = os.path.join(
        THIS_SCRIPT_DIR, "scripts", "build_debian12_rocm_102_tensorflow.sh"
    )
    p = subprocess.run(["bash", script], cwd=THIS_SCRIPT_DIR, env=env)
    fail_if(
        p.returncode != 0 or not docker_image_exists(image),
        "failed to build TensorFlow image {}".format(image),
    )


def get_base_image_rocm_ubuntu():
    """Return base image for ROCm Ubuntu"""
    return "localhost/ubuntu24.04_rocm7.2.3"


def create_build_dockerfiles(
    container_build_dir, images, backends, repoagents, caches, endpoints
):
    if "base" in images:
        base_image = images["base"]
        if target_platform() == "rhel":
            print(
                "warning: RHEL is not an officially supported target and you will probably experience errors attempting to build this container."
            )
    elif target_platform() == "rhel":
        raise KeyError("A base image must be specified when targeting RHEL")
    elif FLAGS.enable_rocm:
        # Only onnxruntime and python backends share the same base image (debian or ubuntu)
        if FLAGS.linux_distro == "debian":
            base_image = get_base_image_rocm_debian()
        else:
            base_image = get_base_image_rocm_ubuntu()
    elif FLAGS.enable_gpu:
        base_image = default_build_container_image()
    else:
        base_image = "ubuntu:24.04"

    # Unless --image=inference is given, the runtime image is the build image.
    # The cuda-dl-base inference-runtime image lacks libnvinfer-bin, so
    # shipping on it drops trtexec from the tritonserver image and from every
    # image built on top of it, such as the QA image.
    inference_image = images.get("inference")

    build_sha, build_id = FLAGS.build_sha, FLAGS.build_id
    if FLAGS.enable_rocm:
        if build_sha is None:
            build_sha = git_rev(THIS_SCRIPT_DIR)
        if build_id is None:
            build_id = git_rev(THIS_SCRIPT_DIR, describe=True)

    dockerfileargmap = {
        "NVIDIA_BUILD_REF": "" if build_sha is None else build_sha,
        "NVIDIA_BUILD_ID": "<unknown>" if build_id is None else build_id,
        "TRITON_VERSION": FLAGS.version,
        "TRITON_CONTAINER_VERSION": FLAGS.container_version,
        "BASE_IMAGE": base_image,
        "INFERENCE_IMAGE": inference_image,
        "DCGM_VERSION": FLAGS.dcgm_version,
    }

    # For CPU-only image we need to copy some cuda libraries and dependencies
    # since we are using PyTorch containers that are not CPU-only.
    # Skip for ROCm builds (ROCm uses a different base; no min container).
    if (
        not FLAGS.enable_gpu
        and not FLAGS.enable_rocm
        and ("pytorch" in backends)
        and (target_platform() != "windows")
    ):
        if "gpu-base" in images:
            gpu_base_image = images["gpu-base"]
        else:
            gpu_base_image = "nvcr.io/nvidia/tritonserver:{}-py3-min".format(
                FLAGS.upstream_container_version
            )
        dockerfileargmap["GPU_BASE_IMAGE"] = gpu_base_image

    if target_platform() == "rhel":
        create_dockerfile_buildbase_rhel(
            FLAGS.build_dir, "Dockerfile.buildbase", dockerfileargmap
        )
    else:
        create_dockerfile_buildbase(
            FLAGS.build_dir, "Dockerfile.buildbase", dockerfileargmap
        )

    create_dockerfile_linux(
        FLAGS.build_dir,
        "Dockerfile",
        dockerfileargmap,
        backends,
        repoagents,
        caches,
        endpoints,
    )

    # Dockerfile used for the creating the CI base image.
    create_dockerfile_cibase(FLAGS.build_dir, "Dockerfile.cibase", dockerfileargmap)


def create_docker_build_script(script_name, container_install_dir, container_ci_dir):
    with BuildScript(
        os.path.join(FLAGS.build_dir, script_name),
        verbose=FLAGS.verbose,
        desc=("Docker-based build script for Triton Inference Server"),
    ) as docker_script:
        #
        # Build base image... tritonserver_buildbase
        #
        docker_script.commentln(8)
        docker_script.comment("Create Triton base build image")
        docker_script.comment(
            "This image contains all dependencies necessary to build Triton"
        )
        docker_script.comment()

        cachefrommap = [
            "tritonserver_buildbase",
            "tritonserver_buildbase_cache0",
            "tritonserver_buildbase_cache1",
        ]

        baseargs = [
            "docker",
            "build",
            "-t",
            "tritonserver_buildbase",
            "-f",
            os.path.join(FLAGS.build_dir, "Dockerfile.buildbase"),
        ]

        if not FLAGS.no_container_pull:
            baseargs += [
                "--pull",
            ]

        baseargs += ["--cache-from={}".format(k) for k in cachefrommap]

        baseargs += secret_build_args()

        baseargs += ["."]

        docker_script.cwd(THIS_SCRIPT_DIR)
        docker_script.cmd(baseargs, check_exitcode=True)

        #
        # Build...
        #
        docker_script.blankln()
        docker_script.commentln(8)
        docker_script.comment("Run build in tritonserver_buildbase container")
        docker_script.comment("Mount a directory into the container where the install")
        docker_script.comment("artifacts will be placed.")
        if getattr(FLAGS, "reuse_third_party_build", False):
            docker_script.comment("With --reuse-third-party-build, build/tritonbuild_cache is mounted so third-party libs are reused.")
        docker_script.comment()

        # Don't use '-v' to communicate the built artifacts out of the
        # build, because we want this code to work even if run within
        # Docker (i.e. docker-in-docker) and not just if run directly
        # from host.
        image_tag = os.environ.get("TRITON_IMAGE_TAG", "").strip()
        if image_tag:
            builder_name = "tritonserver_builder_" + "".join(
                ch if ch.isalnum() else "" for ch in image_tag
            )
        else:
            builder_name = "tritonserver_builder"

        runargs = [
            "docker",
            "run",
            "-w",
            "/workspace/build",
            "--name",
            builder_name,
            "-e",
            "GIT_TERMINAL_PROMPT=0",  # avoid credential prompt for public FetchContent clones
        ]

        # Optional: mount persistent build dir so third-party libs are reused.
        # TRITON_ROCM_COMPILE_TREE puts that tree on a large filesystem. The
        # container's own /tmp cannot hold a ROCm third-party build.
        compile_tree = os.environ.get("TRITON_ROCM_COMPILE_TREE", "").strip()
        if compile_tree and target_platform() != "windows":
            compile_tree = os.path.abspath(os.path.expanduser(compile_tree))
            os.makedirs(compile_tree, exist_ok=True)
            runargs += ["-v", "{}:/tmp/tritonbuild".format(compile_tree)]
        elif getattr(FLAGS, "reuse_third_party_build", False) and target_platform() != "windows":
            tritonbuild_cache = os.path.abspath(
                os.path.join(FLAGS.build_dir, "tritonbuild_cache")
            )
            runargs += ["-v", "{}:/tmp/tritonbuild".format(tritonbuild_cache)]

        if FLAGS.enable_rocm and target_platform() != "windows":
            for src, dest in rocm_local_src_bind_mounts():
                runargs += ["-v", "{}:{}:ro".format(src, dest)]

        # Optional: bind-mount a local ONNX Runtime backend source tree so
        # --onnxruntime-backend-dir can build from uncommitted local changes
        # instead of a git clone. The image is built with "COPY . ." from the
        # server repo, so the host backend dir is otherwise invisible inside the
        # container. backend_build() copies from this mount path. NOTE: the path
        # is resolved on the Docker host, so this requires running build.py on
        # the host (not docker-in-docker).
        if (
            getattr(FLAGS, "onnxruntime_backend_dir", None)
            and target_platform() != "windows"
        ):
            onnxruntime_backend_hostdir = os.path.abspath(
                FLAGS.onnxruntime_backend_dir
            )
            runargs += [
                "-v",
                "{}:{}:ro".format(
                    onnxruntime_backend_hostdir, ONNXRUNTIME_BACKEND_CONTAINER_SRC
                ),
            ]

        if not FLAGS.no_container_interactive:
            runargs += ["-it"]

        runargs += ["-v", "/var/run/docker.sock:/var/run/docker.sock"]
        if FLAGS.use_user_docker_config:
            if os.path.exists(FLAGS.use_user_docker_config):
                runargs += [
                    "-v",
                    os.path.expanduser(
                        FLAGS.use_user_docker_config + ":/root/.docker/config.json"
                    ),
                ]

        # TRI-1118 — propagate TRITON_RELEASE_VERSION into the wheel build
        # only when it was actually set in main() (release-semantic version
        # or explicit --release-version). Dev / pre-release builds leave it
        # unset so build_wheel.py reads the in-tree TRITON_VERSION file and
        # takes the PEP 817 variant path.
        # Authenticate the GitHub clones cmake_build performs in this container.
        # It runs the build rather than an image build, so a build secret cannot
        # reach it, and a bind mount cannot either: docker resolves the source
        # path on the daemon, which need not share the filesystem this script
        # runs on, and silently creates a directory when it does not find it.
        # Hand the container the contents instead and let it write the file.
        #
        # Passed by name rather than as NAME=value, so the contents, which carry
        # a credential, stay out of this script, which CI publishes as a build
        # artifact.
        if os.environ.get(GIT_CONFIG_CONTENT_ENV):
            runargs += ["-e", GIT_CONFIG_CONTENT_ENV]

        if "TRITON_RELEASE_VERSION" in os.environ:
            runargs += [
                "-e",
                f"TRITON_RELEASE_VERSION={os.environ['TRITON_RELEASE_VERSION']}",
            ]
        # TRI-1118 — forward PEP 427 build-tag and PEP 817 nv-part inputs so
        # build_wheel.py inside the buildbase container can emit pipeline-correct
        # wheel filenames. CUDA_VERSION is deliberately NOT forwarded -- the
        # container's own CUDA base image defines it; host CUDA may differ
        # (see core/python/build_wheel.py:_detect_cuda_version).
        for var in ("CI_PIPELINE_ID", "NVIDIA_UPSTREAM_VERSION", "NVIDIA_BUILD_ID"):
            if os.environ.get(var):
                runargs += ["-e", f"{var}={os.environ[var]}"]

        runargs += ["tritonserver_buildbase"]

        # Write the git config out inside the container, where the contents
        # arrived as an environment variable, and point git at it for the build
        # only. Single quoted so the outer shell leaves the expansion to the
        # container, whose environment is the one holding the value.
        if os.environ.get(GIT_CONFIG_CONTENT_ENV):
            runargs += [
                "bash",
                "-c",
                '\'printf "%s" "${}" > {} && export GIT_CONFIG_GLOBAL={} && '
                "./cmake_build'".format(
                    GIT_CONFIG_CONTENT_ENV,
                    GIT_CONFIG_CONTAINER_PATH,
                    GIT_CONFIG_CONTAINER_PATH,
                ),
            ]
        else:
            runargs += ["./cmake_build"]

        # Remove existing builder container. Match the name exactly so a
        # parallel distro build's container is left alone.
        docker_script._file.write(
            'if [ "$(docker ps -aq -f name=^{}$)" ]; then docker rm -f {}; fi\n'.format(
                builder_name, builder_name
            )
        )

        docker_script.cmd(runargs, check_exitcode=True)

        docker_script.cmd(
            [
                "docker",
                "cp",
                "{}:/tmp/tritonbuild/install".format(builder_name),
                FLAGS.build_dir,
            ],
            check_exitcode=True,
        )
        docker_script.cmd(
            [
                "docker",
                "cp",
                "{}:/tmp/tritonbuild/ci".format(builder_name),
                FLAGS.build_dir,
            ],
            check_exitcode=True,
        )

        #
        # Final image... tritonserver
        #
        docker_script.blankln()
        docker_script.commentln(8)
        docker_script.comment("Create final tritonserver image")
        docker_script.comment()

        finalargs = [
            "docker",
            "build",
        ]
        finalargs += secret_build_args()
        finalargs += [
            "-t",
            "tritonserver:{}".format(image_tag) if image_tag else "tritonserver",
            "-f",
            os.path.join(FLAGS.build_dir, "Dockerfile"),
            ".",
        ]
        docker_script.cwd(THIS_SCRIPT_DIR)
        docker_script.cmd(finalargs, check_exitcode=True)

        #
        # CI base image... tritonserver_cibase
        #
        docker_script.blankln()
        docker_script.commentln(8)
        docker_script.comment("Create CI base image")
        docker_script.comment()

        cibaseargs = [
            "docker",
            "build",
            "-t",
            "tritonserver_cibase:{}".format(image_tag) if image_tag else "tritonserver_cibase",
            "-f",
            os.path.join(FLAGS.build_dir, "Dockerfile.cibase"),
            ".",
        ]

        docker_script.cwd(THIS_SCRIPT_DIR)
        docker_script.cmd(cibaseargs, check_exitcode=True)


def core_build(
    cmake_script, repo_dir, cmake_dir, build_dir, install_dir, components, backends
):
    repo_build_dir = os.path.join(build_dir, "tritonserver", "build")
    repo_install_dir = os.path.join(build_dir, "tritonserver", "install")

    cmake_script.commentln(8)
    cmake_script.comment("Triton core library and tritonserver executable")
    cmake_script.comment()
    cmake_script.mkdir(repo_build_dir)
    cmake_script.cwd(repo_build_dir)
    cmake_script.cmake(
        core_cmake_args(components, backends, cmake_dir, repo_install_dir)
    )
    # if FLAGS.enable_rocm and ("tensorflow" in backends):
    #     cmake_script.comment(
    #         "Avoid duplicate LLVM CommandLine registration when loading TensorFlow backend"
    #     )
    #     cmake_script.cmd(
    #         "find . -name shared_library.cc -exec "
    #         "sed -i 's/RTLD_NOW | RTLD_LOCAL/RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND/' {} +"
    #     )
    cmake_script.makeinstall()

    if target_platform() == "rhel":
        cmake_script.mkdir(os.path.join(install_dir, "bin"))
        cmake_script.cp(
            os.path.join(repo_install_dir, "bin", "tritonserver"),
            os.path.join(install_dir, "bin"),
        )
        cmake_script.mkdir(os.path.join(install_dir, "lib64"))
        cmake_script.cp(
            os.path.join(repo_install_dir, "lib64", "libtritonserver.so"),
            os.path.join(install_dir, "lib64"),
        )
    else:
        cmake_script.mkdir(os.path.join(install_dir, "bin"))
        cmake_script.cp(
            os.path.join(repo_install_dir, "bin", "tritonserver"),
            os.path.join(install_dir, "bin"),
        )
        cmake_script.mkdir(os.path.join(install_dir, "lib"))
        cmake_script.cp(
            os.path.join(repo_install_dir, "lib", "libtritonserver.so"),
            os.path.join(install_dir, "lib"),
        )
    # [FIXME] Placing the tritonserver and tritonfrontend wheel files in 'python' for now,
    # should be uploaded to pip registry to be able to install directly
    cmake_script.mkdir(os.path.join(install_dir, "python"))
    # TRI-1118 — tritonfrontend wheel is built by the triton-server
    # sub-build's `frontend-server-wheel` target, but its CMake
    # `install(DIRECTORY ${WHEEL_OUT_DIR})` rule doesn't traverse the
    # outer install pass, so the wheel never lands in
    # repo_install_dir/python/ alongside the core's tritonserver wheel.
    # Pull it in from the build tree directly so the subsequent
    # `triton*.whl` glob picks it up. Safe no-op when the wheel is
    # absent (e.g. downstream builds that disable the frontend).
    # Clear tritonfrontend wheels left by earlier builds before copying the
    # current one. Stale wheels from another platform tag (manylinux_2_39)
    # otherwise win the newest-by-mtime pick in the filter below.
    cmake_script.cmd(
        f"rm -f {os.path.join(repo_install_dir, 'python', 'tritonfrontend-*.whl')}"
    )
    cmake_script.cmd(
        f"find {repo_build_dir} -path '*/wheel/dist/tritonfrontend-*.whl' "
        f"-exec cp {{}} {os.path.join(repo_install_dir, 'python')}/ \\;"
    )
    cmake_script.cmd(
        f"rm -f {os.path.join(install_dir, 'python', 'triton*.whl')}"
    )
    cmake_script.cp(
        os.path.join(repo_install_dir, "python", "triton*.whl"),
        os.path.join(install_dir, "python"),
    )
    # Drop wheels built for another CPython (a stale cp314 wheel from an
    # earlier Ubuntu build) and keep only the newest wheel that matches
    # the interpreter in this image. The final image installs every
    # tritonserver-*.whl and tritonfrontend-*.whl it finds.
    py_dir = os.path.join(install_dir, "python")
    cmake_script.cmd(
        f"""python3 - << 'PY'
import sys
from pathlib import Path
root = Path({py_dir!r})
abi = "cp%d%d" % (sys.version_info[0], sys.version_info[1])
for pkg in ("tritonserver", "tritonfrontend"):
    wheels = list(root.glob(pkg + "-*.whl"))
    match = [w for w in wheels if "-%s-%s-" % (abi, abi) in w.name]
    match.sort(key=lambda p: p.stat().st_mtime)
    keep = set(match[-1:])
    for w in wheels:
        if w not in keep:
            w.unlink()
PY"""
    )

    cmake_script.mkdir(os.path.join(install_dir, "include", "triton"))
    cmake_script.cpdir(
        os.path.join(repo_install_dir, "include", "triton", "core"),
        os.path.join(install_dir, "include", "triton", "core"),
    )

    cmake_script.cpdir(
        os.path.join(repo_dir, "python", "openai"), os.path.join(install_dir, "python")
    )

    cmake_script.cp(os.path.join(repo_dir, "LICENSE"), install_dir)
    cmake_script.cp(os.path.join(repo_dir, "TRITON_VERSION"), install_dir)

    # If requested, package the source code for all OSS used to build.
    if (
        (not FLAGS.no_container_build)
        and (not FLAGS.no_core_build)
        and (not FLAGS.no_container_source)
    ):
        cmake_script.mkdir(os.path.join(install_dir, "third-party-src"))
        cmake_script.cwd(repo_build_dir)
        cmake_script.tar(
            "third-party-src",
            os.path.join(install_dir, "third-party-src", "src.tar.gz"),
        )
        cmake_script.cp(
            os.path.join(repo_dir, "docker", "README.third-party-src"),
            os.path.join(install_dir, "third-party-src", "README"),
        )

    cmake_script.comment()
    cmake_script.comment("end Triton core library and tritonserver executable")
    cmake_script.commentln(8)
    cmake_script.blankln()


def tensorrtllm_prebuild(cmake_script):
    # Export the TRT_ROOT environment variable
    cmake_script.cmd("export TRT_ROOT=/usr/local/tensorrt")
    cmake_script.cmd("export ARCH=$(uname -m)")
    cmake_script.cmd(
        'export LD_LIBRARY_PATH="/usr/local/cuda/compat/lib.real:${LD_LIBRARY_PATH}"'
    )


def tensorrtllm_postbuild(cmake_script, repo_install_dir, tensorrtllm_be_dir):
    # TODO: Update the CMakeLists.txt of TRT-LLM backend to install the artifacts to the correct location
    cmake_destination_dir = os.path.join(repo_install_dir, "backends/tensorrtllm")
    cmake_script.mkdir(cmake_destination_dir)

    # Copy over the TRT-LLM backend libraries
    cmake_script.cp(
        os.path.join(tensorrtllm_be_dir, "build", "libtriton_tensorrtllm*.so"),
        cmake_destination_dir,
    )
    cmake_script.cp(
        os.path.join(tensorrtllm_be_dir, "build", "trtllmExecutorWorker"),
        cmake_destination_dir,
    )


def install_vllm(index="https://wheels.vllm.ai/rocm/nightly/rocm721", spec="vllm"):
    """Return Dockerfile fragment to install vLLM for ROCm."""
    df = f"""
# Install vLLM pre-built wheel for ROCm
RUN apt-get update && apt-get install -y --no-install-recommends libopenmpi-dev && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir uv
RUN uv pip install --system --no-cache --break-system-packages "{spec}" --pre \\
        --extra-index-url {index} \\
        --upgrade
"""
    return df


def rocm_repo_tag():
    """Git tag for the ROCm core, backend, third_party, and backend repos.

    Debian 12 builds use the rocm10.2_r26.10 branches. Ubuntu builds
    keep the rocm10.2.0_r26.11_ubuntu2604 tags.
    """
    if getattr(FLAGS, "linux_distro", "ubuntu") == "debian":
        return "rocm10.2_r26.10"
    return "rocm10.2.0_r26.11_ubuntu2604"


# Checkouts build.py will bind-mount when --rocm-src-root names their parent.
# Core, backend, and third_party are required under that root: a missing one
# used to fall through to a git clone of a different tree.
ROCM_SRC_REPOS = (
    ("triton-inference-server-core", "/mnt/core", True),
    ("triton-inference-server-backend", "/mnt/backend", True),
    ("triton-inference-server-third_party", "/mnt/third_party", True),
    ("triton-inference-server-python_backend", "/mnt/python_backend", False),
    ("triton-inference-server-pytorch_backend", "/mnt/pytorch_backend", False),
    ("triton-inference-server-vllm_backend", "/mnt/vllm_backend", False),
    ("triton-inference-server-onnxruntime_backend", "/mnt/onnxruntime_backend", False),
)


def rocm_local_src_bind_mounts():
    """Bind local ROCm checkouts into the builder.

    Nothing is discovered from a fixed home directory. A backend's
    --<name>-backend-dir flag, when set, names that checkout. Otherwise
    checkouts are taken from --rocm-src-root, and only when that flag is set.
    A flag or required checkout that points nowhere is an error, so the build
    never falls back to a different source silently. With no root and no
    backend-dir flag, the repo is cloned.
    """
    mounts = []
    root = getattr(FLAGS, "rocm_src_root", None)
    if root:
        root = os.path.abspath(os.path.expanduser(root))
        if not os.path.isdir(root):
            raise FileNotFoundError(
                "--rocm-src-root is not a directory: {}".format(root)
            )
    flag_for_dest = {
        "/mnt/python_backend": "python_backend_dir",
        "/mnt/pytorch_backend": "pytorch_backend_dir",
        "/mnt/vllm_backend": "vllm_backend_dir",
    }
    missing = []
    for name, dest, required in ROCM_SRC_REPOS:
        flag_name = flag_for_dest.get(dest)
        flag_dir = getattr(FLAGS, flag_name, None) if flag_name else None
        if flag_dir:
            if not os.path.isdir(flag_dir):
                raise FileNotFoundError(
                    "--{} is not a directory: {}".format(
                        flag_name.replace("_", "-"), flag_dir
                    )
                )
            mounts.append((os.path.abspath(flag_dir), dest))
            continue
        if not root:
            continue
        src = os.path.join(root, name)
        if os.path.isdir(src):
            mounts.append((os.path.abspath(src), dest))
        elif required:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            "--rocm-src-root {} is missing required checkouts: {}".format(
                root, ", ".join(missing)
            )
        )
    return mounts


def git_rev(path, describe=False):
    """Commit of the checkout at path, suffixed -dirty for uncommitted edits.

    describe=True prefers a tag (e.g. v26.10.amd0). Returns None when path is
    not a git checkout, e.g. a source copy made without .git.
    """
    if describe:
        cmd = ["git", "-C", path, "describe", "--tags", "--always", "--dirty", "--abbrev=12"]
    else:
        cmd = ["git", "-C", path, "rev-parse", "--short=12", "HEAD"]
    try:
        rev = subprocess.run(
            cmd, check=True, capture_output=True, text=True
        ).stdout.strip()
        if not describe:
            status = subprocess.run(
                ["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            if status.strip():
                rev += "-dirty"
    except (OSError, subprocess.CalledProcessError):
        return None
    return rev or None


def rocm_source_revs():
    """(name, commit) for the server and every local checkout mounted into the build."""
    revs = []
    server = git_rev(THIS_SCRIPT_DIR)
    if server:
        revs.append(("server", server))
    for src, dest in rocm_local_src_bind_mounts():
        rev = git_rev(src)
        if rev:
            revs.append((os.path.basename(dest), rev))
    return revs


def rocm_use_local_tree(cmake_script, dest_name, mount_dest):
    """Copy a bind-mounted backend tree into the container build directory."""
    cmake_script.comment(f"Using bind-mounted sources from {mount_dest}")
    cmake_script.cmd(
        "rm -rf {dest} && mkdir {dest} && "
        "tar -C {mount} --exclude=.git -cf - . | tar -C {dest} -xf -".format(
            dest=dest_name, mount=mount_dest
        )
    )


def backend_build(
    be,
    cmake_script,
    tag,
    build_dir,
    install_dir,
    github_organization,
    images,
    components,
    library_paths,
):
    repo_build_dir = os.path.join(build_dir, be, "build")
    repo_install_dir = os.path.join(build_dir, be, "install")

    cmake_script.commentln(8)
    cmake_script.comment(f"'{be}' backend")
    cmake_script.comment("Delete this section to remove backend from build")
    cmake_script.comment()
    cmake_script.mkdir(build_dir)
    cmake_script.cwd(build_dir)

    if be == "tensorrtllm":
        repository_name = "TensorRT-LLM"
        cmake_script.gitclone(repository_name, tag, be, github_organization)
    elif be == "onnxruntime" and FLAGS.enable_rocm:
        # ROCm ONNX Runtime backend: use local dir from --onnxruntime-backend-dir if set, else clone
        if getattr(FLAGS, "onnxruntime_backend_dir", None):
            cmake_script.comment(
                "Using local ONNX Runtime backend from --onnxruntime-backend-dir ({})".format(
                    FLAGS.onnxruntime_backend_dir
                )
            )
            cmake_script.cmd("rm -rf onnxruntime")
            # For a container build the cmake_build script runs inside the
            # tritonserver_buildbase container, where the host path is not
            # visible. container_build() bind-mounts the host directory at
            # ONNXRUNTIME_BACKEND_CONTAINER_SRC, so copy from there. For a
            # --no-container-build (host) build, copy directly from the host path.
            if not FLAGS.no_container_build:
                onnxruntime_backend_src = ONNXRUNTIME_BACKEND_CONTAINER_SRC
            else:
                onnxruntime_backend_src = FLAGS.onnxruntime_backend_dir
            cmake_script.cmd(
                "cp -r {} onnxruntime".format(onnxruntime_backend_src)
            )
        elif any(
            dest == "/mnt/onnxruntime_backend"
            for _, dest in rocm_local_src_bind_mounts()
        ):
            rocm_use_local_tree(cmake_script, "onnxruntime", "/mnt/onnxruntime_backend")
        else:
            # ROCm 10.2 branch for r26.10 (release/r26.10 does not exist in any backend repo)
            cmake_script.gitclone(
                "triton-inference-server-onnxruntime_backend",
                "rocm10.2_r26.10",
                be,
                "https://github.com/AMD-Ecosystem",
            )
        cmake_script.comment(
            "Patch ONNX Runtime ROCm backend templates so MIGraphX deb install pulls required ROCm deps"
        )
        cmake_script.cmd(
            "if grep -R -q \"dpkg -i \\*\\.deb\" onnxruntime; then "
            "grep -R -l \"dpkg -i \\*\\.deb\" onnxruntime | "
            "xargs sed -i \"s#dpkg -i \\*\\.deb#dpkg -i --force-depends *.deb#\"; "
            "fi"
        )
        cmake_script.comment(
            "Patch ONNX Runtime build template to relax flatbuffers header version guard"
        )
        cmake_script.cmd(
            "if grep -R -q \"pip install numpy packaging\" onnxruntime; then "
            "grep -R -l \"pip install numpy packaging\" onnxruntime | "
            "xargs sed -i \"s#pip install numpy packaging &&#pip install numpy packaging \\\\&\\\\& find onnxruntime -name '*.fbs.h' -print0 | xargs -0 sed -i -E 's/FLATBUFFERS_VERSION_MAJOR == [0-9]+/FLATBUFFERS_VERSION_MAJOR >= 0/; s/FLATBUFFERS_VERSION_MINOR == [0-9]+/FLATBUFFERS_VERSION_MINOR >= 0/; s/FLATBUFFERS_VERSION_REVISION == [0-9]+/FLATBUFFERS_VERSION_REVISION >= 0/' \\\\&\\\\&#\"; "
            "fi"
        )
        cmake_script.comment(
            "Patch ONNX Runtime build template to avoid failing on compiler warnings"
        )
        cmake_script.cmd(
            "if grep -R -q -- \"--build_wheel\" onnxruntime; then "
            "grep -R -l -- \"--build_wheel\" onnxruntime | "
            "xargs sed -i \"s#--build_wheel#--build_wheel --compile_no_warning_as_error#\"; "
            "fi"
        )
        # git clone -b accepts only a branch/tag. Fetch/checkout accepts a
        # branch, tag, or commit (same pattern as --rocmlir-commit).
        cmake_script.comment(
            "MIGraphX and onnxruntime-ep-amdgpu: fetch branch, tag, or commit"
        )
        patch_ort_git_clone_b_to_fetch(
            cmake_script, "migraphx_src", "MIGRAPHX_REPO", "MIGRAPHX_BRANCH"
        )
        patch_ort_git_clone_b_to_fetch(
            cmake_script,
            "onnxruntime-ep-amdgpu",
            "MIGRAPHX_EP_REPO",
            "MIGRAPHX_EP_BRANCH",
        )
    elif be == "python" and FLAGS.enable_rocm:
        if any(dest == "/mnt/python_backend" for _, dest in rocm_local_src_bind_mounts()):
            rocm_use_local_tree(cmake_script, "python", "/mnt/python_backend")
        else:
            cmake_script.gitclone(
                "triton-inference-server-python_backend",
                rocm_repo_tag(),
                "python",
                "https://github.com/AMD-Ecosystem",
            )
    elif be == "pytorch" and FLAGS.enable_rocm:
        if any(dest == "/mnt/pytorch_backend" for _, dest in rocm_local_src_bind_mounts()):
            rocm_use_local_tree(cmake_script, "pytorch", "/mnt/pytorch_backend")
        else:
            cmake_script.gitclone(
                "triton-inference-server-pytorch_backend",
                rocm_repo_tag(),
                "pytorch",
                "https://github.com/AMD-Ecosystem",
            )
    elif be == "tensorflow" and FLAGS.enable_rocm:
        cmake_script.gitclone(
            "triton-inference-server-tensorflow_backend", 
            "rocm10.2_r25.07", 
            "tensorflow_backend", 
            "https://github.com/AMD-Ecosystem"
        )
        cmake_script.mkdir("tensorflow_backend/build")
        cmake_script.cwd("tensorflow_backend/build")
        cmake_script.cmake(
            backend_cmake_args(images, components, be, repo_install_dir, library_paths)
        )
        cmake_script.makeinstall()
        cmake_script.mkdir(os.path.join(install_dir, "backends"))
        cmake_script.rmdir(os.path.join(install_dir, "backends", be))
        cmake_script.cpdir(
            os.path.join(repo_install_dir, "backends", be),
            os.path.join(install_dir, "backends"),
        )
    else:
        cmake_script.gitclone(backend_repo(be), tag, be, github_organization)

    if be == "tensorrtllm":
        tensorrtllm_prebuild(cmake_script)

    if be == "onnxruntime" and FLAGS.enable_rocm:
        # ONNX Runtime library is pre-built in base image; Triton backend code needs hipification
        cmake_script.mkdir(repo_build_dir)
        cmake_script.cwd(repo_build_dir)
        cmake_script.comment("")
        cmake_script.comment(
            "Find all the source files containing string \"cuda\", and hipify"
        )
        cmake_script.comment(
            "the \"|| echo...\" prevents exiting the script if grep finds nothing"
        )
        cmake_script.cmd(
            "grep -il cuda $(find .. -name '*.cc') > cudafiles.txt  || echo \"\""
        )
        cmake_script.cmd(
            "grep -il cuda $(find .. -name '*.h') >> cudafiles.txt || echo \"\""
        )
        cmake_script.cmd("date && hipify-perl -inplace $(cat cudafiles.txt) && date")
        onnxruntime_src = os.path.join(build_dir, be, "src", "onnxruntime.cc")
        cmake_script.comment(
            "sed substitution so backend calls RocmStream() (ROCm backend API)"
        )
        cmake_script.cmd(
            'sed -i "s/CudaStream()/RocmStream()/" ' + onnxruntime_src
        )
        cmake_script.comment("")
        cmake_script.cmake(
            backend_cmake_args(images, components, be, repo_install_dir, library_paths)
        )
        cmake_script.comment(
            "Patch generated Dockerfile.ort so MIGraphX .deb install pulls required ROCm deps"
        )
        cmake_script.cmd(
            "if find . -name Dockerfile.ort -type f | grep -q Dockerfile.ort; then "
            "find . -name Dockerfile.ort -type f | "
            "xargs sed -i \"s#dpkg -i \\*\\.deb#dpkg -i --force-depends *.deb#\"; "
            "fi"
        )
        cmake_script.makeinstall()
    elif be == "tensorflow" and FLAGS.enable_rocm:
        # TensorFlow ROCm backend is already built above, skip normal build
        pass
    else:
        cmake_script.mkdir(repo_build_dir)
        cmake_script.cwd(repo_build_dir)
        if be == "pytorch" and FLAGS.enable_rocm:
            cmake_script.comment(
                "PyTorch's CMake (LoadHIP.cmake) fails with 'No GPU arch "
                "specified for ROCm build' unless PYTORCH_ROCM_ARCH is set, "
                "so export it before configuring the pytorch backend."
            )
            cmake_script.cmd(
                "export PYTORCH_ROCM_ARCH={}".format(FLAGS.rocm_arch)
            )
        cmake_script.cmake(
            backend_cmake_args(images, components, be, repo_install_dir, library_paths)
        )
        cmake_script.makeinstall()

    if be == "tensorrtllm":
        tensorrtllm_be_dir = os.path.join(build_dir, be)
        tensorrtllm_postbuild(cmake_script, repo_install_dir, tensorrtllm_be_dir)

    cmake_script.mkdir(os.path.join(install_dir, "backends"))
    cmake_script.rmdir(os.path.join(install_dir, "backends", be))

    cmake_script.cpdir(
        os.path.join(repo_install_dir, "backends", be),
        os.path.join(install_dir, "backends"),
    )

    cmake_script.comment()
    cmake_script.comment(f"end '{be}' backend")
    cmake_script.commentln(8)
    cmake_script.blankln()


def backend_clone(
    be,
    clone_script,
    tag,
    build_dir,
    install_dir,
    github_organization,
):
    clone_script.commentln(8)
    clone_script.comment(f"'{be}' backend")
    clone_script.comment("Delete this section to remove backend from build")
    clone_script.comment()
    clone_script.mkdir(build_dir)
    clone_script.cwd(build_dir)
    repo = backend_repo(be)
    if be == "vllm" and FLAGS.enable_rocm:
        repo = "triton-inference-server-vllm_backend"
    if (
        be == "vllm"
        and FLAGS.enable_rocm
        and any(dest == "/mnt/vllm_backend" for _, dest in rocm_local_src_bind_mounts())
    ):
        rocm_use_local_tree(clone_script, be, "/mnt/vllm_backend")
    else:
        clone_script.gitclone(repo, tag, be, github_organization)

    repo_target_dir = os.path.join(install_dir, "backends")
    clone_script.mkdir(repo_target_dir)
    backend_dir = os.path.join(repo_target_dir, be)
    clone_script.rmdir(backend_dir)
    clone_script.mkdir(backend_dir)

    clone_script.cp(
        os.path.join(build_dir, be, "src", "model.py"),
        backend_dir,
    )
    clone_script.cpdir(
        os.path.join(build_dir, be, "src", "utils"),
        backend_dir,
    )

    clone_script.comment()
    clone_script.comment(f"end '{be}' backend")
    clone_script.commentln(8)
    clone_script.blankln()


def repo_agent_build(
    ra, cmake_script, build_dir, install_dir, repoagent_repo, repoagents
):
    repo_build_dir = os.path.join(build_dir, ra, "build")
    repo_install_dir = os.path.join(build_dir, ra, "install")

    cmake_script.commentln(8)
    cmake_script.comment(f"'{ra}' repository agent")
    cmake_script.comment("Delete this section to remove repository agent from build")
    cmake_script.comment()
    cmake_script.mkdir(build_dir)
    cmake_script.cwd(build_dir)
    cmake_script.gitclone(
        repoagent_repo(ra), repoagents[ra], ra, FLAGS.github_organization
    )

    # Upstream repo agents download core from TRITON_REPO_ORGANIZATION.
    # rocm10.2_r26.10 exists on github.com/ROCm, not on that organization.
    # A local ~/triton_work core checkout is already passed as
    # FETCHCONTENT_SOURCE_DIR_REPO-CORE and does not need this rewrite.
    if FLAGS.enable_rocm and not any(
        dest == "/mnt/core" for _, dest in rocm_local_src_bind_mounts()
    ):
        cmake_script.comment(
            "Point repo-core at the ROCm core repo that carries this branch"
        )
        cmake_script.cmd(
            (
                "grep -q '${{TRITON_REPO_ORGANIZATION}}/core.git' {ra}/CMakeLists.txt && "
                "sed -i 's#${{TRITON_REPO_ORGANIZATION}}/core.git#"
                "https://github.com/ROCm/triton-inference-server-core.git#' "
                "{ra}/CMakeLists.txt"
            ).format(ra=ra),
            check_exitcode=True,
        )

    cmake_script.mkdir(repo_build_dir)
    cmake_script.cwd(repo_build_dir)
    cmake_script.cmake(repoagent_cmake_args(images, components, ra, repo_install_dir))
    cmake_script.makeinstall()

    cmake_script.mkdir(os.path.join(install_dir, "repoagents"))
    cmake_script.rmdir(os.path.join(install_dir, "repoagents", ra))
    cmake_script.cpdir(
        os.path.join(repo_install_dir, "repoagents", ra),
        os.path.join(install_dir, "repoagents"),
    )
    cmake_script.comment()
    cmake_script.comment(f"end '{ra}' repository agent")
    cmake_script.commentln(8)
    cmake_script.blankln()


def cache_build(cache, cmake_script, build_dir, install_dir, cache_repo, caches):
    repo_build_dir = os.path.join(build_dir, cache, "build")
    repo_install_dir = os.path.join(build_dir, cache, "install")

    cmake_script.commentln(8)
    cmake_script.comment(f"'{cache}' cache")
    cmake_script.comment("Delete this section to remove cache from build")
    cmake_script.comment()
    cmake_script.mkdir(build_dir)
    cmake_script.cwd(build_dir)
    cmake_script.gitclone(
        cache_repo(cache), caches[cache], cache, FLAGS.github_organization
    )

    cmake_script.mkdir(repo_build_dir)
    cmake_script.cwd(repo_build_dir)
    cmake_script.cmake(cache_cmake_args(images, components, cache, repo_install_dir))
    cmake_script.makeinstall()

    cmake_script.mkdir(os.path.join(install_dir, "caches"))
    cmake_script.rmdir(os.path.join(install_dir, "caches", cache))
    cmake_script.cpdir(
        os.path.join(repo_install_dir, "caches", cache),
        os.path.join(install_dir, "caches"),
    )
    cmake_script.comment()
    cmake_script.comment(f"end '{cache}' cache")
    cmake_script.commentln(8)
    cmake_script.blankln()


def cibase_build(
    cmake_script, repo_dir, cmake_dir, build_dir, install_dir, ci_dir, backends
):
    repo_install_dir = os.path.join(build_dir, "tritonserver", "install")

    cmake_script.commentln(8)
    cmake_script.comment("Collect Triton CI artifacts")
    cmake_script.comment()

    cmake_script.mkdir(ci_dir)

    # The core build produces some artifacts that are needed for CI
    # testing, so include those in the install.
    cmake_script.cpdir(os.path.join(repo_dir, "qa"), ci_dir)
    cmake_script.cpdir(os.path.join(repo_dir, "deploy"), ci_dir)
    cmake_script.mkdir(os.path.join(ci_dir, "docs"))
    cmake_script.cpdir(
        os.path.join(repo_dir, "docs", "examples"), os.path.join(ci_dir, "docs")
    )
    cmake_script.mkdir(os.path.join(ci_dir, "src", "test"))
    cmake_script.cpdir(
        os.path.join(repo_dir, "src", "test", "models"),
        os.path.join(ci_dir, "src", "test"),
    )
    # Skip copying the artifacts in the bin, lib, and python as those directories will
    # be missing when the core build is not enabled.
    if not FLAGS.no_core_build:
        cmake_script.cpdir(os.path.join(repo_install_dir, "bin"), ci_dir)
        cmake_script.mkdir(os.path.join(ci_dir, "lib"))
        cmake_script.cp(
            os.path.join(repo_install_dir, "lib", "libtritonrepoagent_relocation.so"),
            os.path.join(ci_dir, "lib"),
        )
        cmake_script.cpdir(os.path.join(repo_install_dir, "python"), ci_dir)

    # Some of the backends are needed for CI testing
    cmake_script.mkdir(os.path.join(ci_dir, "backends"))
    for be in ("identity", "repeat", "square"):
        be_install_dir = os.path.join(build_dir, be, "install", "backends", be)
        cmake_script.cmd(f"if [[ -e {be_install_dir} ]]; then")
        cmake_script.cpdir(be_install_dir, os.path.join(ci_dir, "backends"))
        cmake_script.cmd("fi")

    # Some of the unit-test built backends are needed for CI testing
    cmake_script.mkdir(os.path.join(ci_dir, "tritonbuild", "tritonserver", "backends"))
    for be in (
        "query",
        "implicit_state",
        "sequence",
        "dyna_sequence",
        "distributed_addsub",
        "iterative_sequence",
    ):
        be_install_dir = os.path.join(repo_install_dir, "backends", be)
        cmake_script.cmd(f"if [[ -e {be_install_dir} ]]; then")
        cmake_script.cpdir(
            be_install_dir,
            os.path.join(ci_dir, "tritonbuild", "tritonserver", "backends"),
        )
        cmake_script.cmd("fi")

    # The onnxruntime_backend build produces some artifacts that
    # are needed for CI testing.
    # Skip when test dir does not exist (e.g. ROCm build may not produce test artifacts)
    if "onnxruntime" in backends:
        ort_install_dir = os.path.join(build_dir, "onnxruntime", "install")
        ort_test_dir = os.path.join(ort_install_dir, "test")
        if target_platform() == "windows":
            cmake_script.cmd(f"if (Test-Path -Path {ort_test_dir}) {{")
        else:
            cmake_script.cmd(f"if [[ -d {ort_test_dir} ]]; then")

        cmake_script.mkdir(os.path.join(ci_dir, "qa", "L0_custom_ops"))
        if target_platform() != "igpu":
            cmake_script.cp(
                os.path.join(ort_install_dir, "test", "libcustom_op_library.so"),
                os.path.join(ci_dir, "qa", "L0_custom_ops"),
            )
            cmake_script.cp(
                os.path.join(ort_install_dir, "test", "custom_op_test.onnx"),
                os.path.join(ci_dir, "qa", "L0_custom_ops"),
            )
        backend_tests = os.path.join(build_dir, "onnxruntime", "test", "*")
        cmake_script.cpdir(backend_tests, os.path.join(ci_dir, "qa"))

        cmake_script.cmd("}" if target_platform() == "windows" else "fi")

    # Need the build area for some backends so that they can be
    # rebuilt with specific options.
    cmake_script.mkdir(os.path.join(ci_dir, "tritonbuild"))
    for be in ("identity", "python"):
        if be in backends:
            if FLAGS.enable_coverage:
                # Coverage reports need the .gcno notes next to the objects,
                # so keep this build tree outside the CI copy.
                kept = os.path.join(build_dir, "coverage-notes", be)
                cmake_script.rmdir(kept)
                cmake_script.mkdir(os.path.dirname(kept))
                cmake_script.cmd(
                    "mv {} {}".format(os.path.join(build_dir, be, "build"), kept)
                )
            cmake_script.rmdir(os.path.join(build_dir, be, "build"))
            cmake_script.rmdir(os.path.join(build_dir, be, "install"))
            cmake_script.cpdir(
                os.path.join(build_dir, be), os.path.join(ci_dir, "tritonbuild")
            )

    cmake_script.comment()
    cmake_script.comment("end Triton CI artifacts")
    cmake_script.commentln(8)
    cmake_script.blankln()


def finalize_build(cmake_script, install_dir, ci_dir):
    cmake_script.cmd(f"chmod -R u+rwX,go+rX,go-w {install_dir}")
    cmake_script.cmd(f"chmod -R u+rwX,go+rX,go-w {ci_dir}")


def enable_all():
    all_backends = [
        "ensemble",
        "identity",
        "square",
        "repeat",
        "onnxruntime",
        "python",
        "dali",
        "pytorch",
        "openvino",
        "fil",
        "tensorrt",
    ]
    all_repoagents = ["checksum"]
    all_caches = ["local", "redis"]
    all_filesystems = ["gcs", "s3", "azure_storage"]
    all_endpoints = ["http", "grpc", "sagemaker", "vertex-ai"]

    FLAGS.enable_logging = True
    FLAGS.enable_stats = True
    FLAGS.enable_metrics = True
    FLAGS.enable_gpu_metrics = True
    FLAGS.enable_cpu_metrics = True
    FLAGS.enable_tracing = True
    FLAGS.enable_nvtx = True
    FLAGS.enable_gpu = True
    FLAGS.enable_rocm = True

    requested_backends = []
    for be in FLAGS.backend:
        parts = be.split(":")
        requested_backends += [parts[0]]
    for be in all_backends:
        if be not in requested_backends:
            FLAGS.backend += [be]

    requested_repoagents = []
    for ra in FLAGS.repoagent:
        parts = ra.split(":")
        requested_repoagents += [parts[0]]
    for ra in all_repoagents:
        if ra not in requested_repoagents:
            FLAGS.repoagent += [ra]

    requested_caches = []
    for cache in FLAGS.cache:
        parts = cache.split(":")
        requested_caches += [parts[0]]
    for cache in all_caches:
        if cache not in requested_caches:
            FLAGS.cache += [cache]

    for fs in all_filesystems:
        if fs not in FLAGS.filesystem:
            FLAGS.filesystem += [fs]

    for ep in all_endpoints:
        if ep not in FLAGS.endpoint:
            FLAGS.endpoint += [ep]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    group_qv = parser.add_mutually_exclusive_group()
    group_qv.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        required=False,
        help="Disable console output.",
    )
    group_qv.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        required=False,
        help="Enable verbose output.",
    )

    parser.add_argument(
        "--dryrun",
        action="store_true",
        required=False,
        help="Output the build scripts, but do not perform build.",
    )
    parser.add_argument(
        "--no-container-build",
        action="store_true",
        required=False,
        help="Do not use Docker container for build.",
    )
    parser.add_argument(
        "--use-user-docker-config",
        default=None,
        required=False,
        help="Path to the Docker configuration file to be used when performing container build.",
    )
    parser.add_argument(
        "--no-container-interactive",
        action="store_true",
        required=False,
        help='Do not use -it argument to "docker run" when performing container build.',
    )
    parser.add_argument(
        "--no-container-pull",
        action="store_true",
        required=False,
        help="Do not use Docker --pull argument when building container.",
    )
    parser.add_argument(
        "--target-platform",
        required=False,
        default=None,
        help='Target platform for build, can be "linux", "rhel" or "igpu". If not specified, build targets the current platform.',
    )
    parser.add_argument(
        "--target-machine",
        required=False,
        default=None,
        help="Target machine/architecture for build. If not specified, build targets the current machine/architecture.",
    )

    parser.add_argument(
        "--build-id",
        type=str,
        required=False,
        help="Build ID associated with the build.",
    )
    parser.add_argument(
        "--build-sha", type=str, required=False, help="SHA associated with the build."
    )
    parser.add_argument(
        "--enable-coverage",
        action="store_true",
        required=False,
        help="Build core and backends with gcc --coverage and add coverage.py to the image. "
        "The image is labeled com.amd.build.coverage=1 and is for measurement only, not release.",
    )
    parser.add_argument(
        "--build-dir",
        type=str,
        required=False,
        help="Build directory. All repo clones and builds will be performed in this directory.",
    )
    parser.add_argument(
        "--install-dir",
        type=str,
        required=False,
        default=None,
        help="Install directory, default is <builddir>/opt/tritonserver.",
    )
    parser.add_argument(
        "--cmake-dir",
        type=str,
        required=False,
        help="Directory containing the CMakeLists.txt file for Triton server.",
    )
    parser.add_argument(
        "--tmp-dir",
        type=str,
        required=False,
        default="/tmp",
        help="Temporary directory used for building inside docker. Default is /tmp.",
    )
    parser.add_argument(
        "--reuse-third-party-build",
        action="store_true",
        required=False,
        help="Mount a persistent directory for the in-container build so third-party libs (e.g. libevhtp, re2, grpc) are reused across runs instead of rebuilding from scratch. Uses build/tritonbuild_cache on the host.",
    )
    parser.add_argument(
        "--library-paths",
        action="append",
        required=False,
        default=None,
        help="Specify library paths for respective backends in build as <backend-name>[:<library_path>].",
    )
    parser.add_argument(
        "--build-type",
        required=False,
        default="Release",
        help='Build type, one of "Release", "Debug", "RelWithDebInfo" or "MinSizeRel". Default is "Release".',
    )
    parser.add_argument(
        "-j",
        "--build-parallel",
        type=int,
        required=False,
        default=None,
        help="Build parallelism. Defaults to the usable core count, "
        "capped so each parallel compile job has ~2 GB of RAM headroom "
        "to avoid out-of-memory build failures.",
    )

    parser.add_argument(
        "--github-organization",
        type=str,
        required=False,
        default="https://github.com/triton-inference-server",
        help='The GitHub organization containing the repos used for the build. Defaults to "https://github.com/triton-inference-server".',
    )
    parser.add_argument(
        "--version",
        type=str,
        required=False,
        help="The Triton version. If not specified defaults to the value in the TRITON_VERSION file.",
    )
    parser.add_argument(
        "--container-version",
        type=str,
        required=False,
        help="The Triton container version to build. If not specified the container version will be chosen automatically based on --version value.",
    )
    parser.add_argument(
        "--container-prebuild-command",
        type=str,
        required=False,
        help="When performing a container build, this command will be executed within the container just before the build it performed.",
    )
    parser.add_argument(
        "--no-container-source",
        action="store_true",
        required=False,
        help="Do not include OSS source code in Docker container.",
    )
    parser.add_argument(
        "--image",
        action="append",
        required=False,
        help='Use specified Docker image in build as <image-name>,<full-image-name>. <image-name> can be "base", "gpu-base", "pytorch", or "inference".',
    )

    parser.add_argument(
        "--enable-all",
        action="store_true",
        required=False,
        help="Enable all standard released Triton features, backends, repository agents, caches, endpoints and file systems.",
    )
    parser.add_argument(
        "--enable-logging", action="store_true", required=False, help="Enable logging."
    )
    parser.add_argument(
        "--enable-stats",
        action="store_true",
        required=False,
        help="Enable statistics collection.",
    )
    parser.add_argument(
        "--enable-metrics",
        action="store_true",
        required=False,
        help="Enable metrics reporting.",
    )
    parser.add_argument(
        "--enable-gpu-metrics",
        action="store_true",
        required=False,
        help="Include GPU metrics in reported metrics.",
    )
    parser.add_argument(
        "--enable-cpu-metrics",
        action="store_true",
        required=False,
        help="Include CPU metrics in reported metrics.",
    )
    parser.add_argument(
        "--enable-tracing", action="store_true", required=False, help="Enable tracing."
    )
    parser.add_argument(
        "--enable-nvtx", action="store_true", required=False, help="Enable NVTX."
    )
    parser.add_argument(
        "--enable-gpu", action="store_true", required=False, help="Enable GPU support."
    )
    parser.add_argument(
        "--enable-rocm", action="store_true", required=False, help="Enable AMD GPU support."
    )
    parser.add_argument(
        "--rocm-src-root",
        type=str,
        required=False,
        default=None,
        help="Directory of local ROCm checkouts, named "
        "triton-inference-server-core, triton-inference-server-backend, "
        "triton-inference-server-third_party, and the backend repos. "
        "When omitted, those repos are cloned. When set, core, backend, and "
        "third_party must exist under this directory; a missing one is an "
        "error. Other checkouts are used when present and cloned otherwise. "
        "Pass . to use the current working directory.",
    )
    parser.add_argument(
        "--rocm-arch",
        type=str,
        required=False,
        default=None,
        help="Comma-separated AMD GPU target architecture(s) to build ROCm "
        "backends for. Default gfx942,gfx950 covers MI300X and MI355X, or gfx942 "
        "with --mi300x-only. Exported as the "
        "PYTORCH_ROCM_ARCH environment variable before configuring the "
        "pytorch backend, since PyTorch's CMake (LoadHIP.cmake) fails with "
        "'No GPU arch specified for ROCm build' otherwise.",
    )
    parser.add_argument(
        "--mi300x-only",
        action="store_true",
        required=False,
        help="Build the ROCm image for AMD Instinct gfx942 GPUs only (MI300X, "
        "MI308X, MI325X, MI300A). Uses the "
        "gfx942-only base and TensorFlow images (localhost/*-gfx942, built with "
        "ROCM_GFX_ARCHS=gfx942 by the scripts under scripts/), and the image "
        "entrypoint refuses to start unless every visible GPU is gfx942. Set "
        "TRITON_SKIP_GPU_CHECK=1 in the container to skip that check.",
    )
    parser.add_argument(
        "--linux-distro",
        type=str,
        required=False,
        default=None,
        help="Linux distro to use for the build (e.g. ubuntu, debian). Default: debian when --enable-rocm is set, ubuntu otherwise. --enable-rocm supports only debian.",
    )
    parser.add_argument(
        "--enable-mali-gpu",
        action="store_true",
        required=False,
        help="Enable ARM MALI GPU support.",
    )
    parser.add_argument(
        "--min-compute-capability",
        type=str,
        required=False,
        default="6.0",
        help="Minimum CUDA compute capability supported by server.",
    )

    parser.add_argument(
        "--endpoint",
        action="append",
        required=False,
        help='Include specified endpoint in build. Allowed values are "grpc", "http", "vertex-ai" and "sagemaker".',
    )
    parser.add_argument(
        "--filesystem",
        action="append",
        required=False,
        help='Include specified filesystem in build. Allowed values are "gcs", "azure_storage" and "s3".',
    )
    parser.add_argument(
        "--no-core-build",
        action="store_true",
        required=False,
        help="Do not build Triton core shared library or executable.",
    )
    parser.add_argument(
        "--backend",
        action="append",
        required=False,
        help='Include specified backend in build as <backend-name>[:<repo-tag>]. If <repo-tag> starts with "pull/" then it refers to a pull-request reference, otherwise <repo-tag> indicates the git tag/branch to use for the build. If the version is non-development then the default <repo-tag> is the release branch matching the container version (e.g. version YY.MM -> branch rYY.MM); otherwise the default <repo-tag> is "main" (e.g. version YY.MMdev -> branch main).',
    )
    parser.add_argument(
        "--repo-tag",
        action="append",
        required=False,
        help='The version of a component to use in the build as <component-name>:<repo-tag>. <component-name> can be "common", "core", "backend" or "thirdparty". <repo-tag> indicates the git tag/branch to use for the build. Currently <repo-tag> does not support pull-request reference. If the version is non-development then the default <repo-tag> is the release branch matching the container version (e.g. version YY.MM -> branch rYY.MM); otherwise the default <repo-tag> is "main" (e.g. version YY.MMdev -> branch main).',
    )
    parser.add_argument(
        "--repoagent",
        action="append",
        required=False,
        help='Include specified repo agent in build as <repoagent-name>[:<repo-tag>]. If <repo-tag> starts with "pull/" then it refers to a pull-request reference, otherwise <repo-tag> indicates the git tag/branch to use for the build. If the version is non-development then the default <repo-tag> is the release branch matching the container version (e.g. version YY.MM -> branch rYY.MM); otherwise the default <repo-tag> is "main" (e.g. version YY.MMdev -> branch main).',
    )
    parser.add_argument(
        "--cache",
        action="append",
        required=False,
        help='Include specified cache in build as <cache-name>[:<repo-tag>]. If <repo-tag> starts with "pull/" then it refers to a pull-request reference, otherwise <repo-tag> indicates the git tag/branch to use for the build. If the version is non-development then the default <repo-tag> is the release branch matching the container version (e.g. version YY.MM -> branch rYY.MM); otherwise the default <repo-tag> is "main" (e.g. version YY.MMdev -> branch main).',
    )
    parser.add_argument(
        "--no-force-clone",
        action="store_true",
        default=False,
        help="Do not create fresh clones of repos that have already been cloned.",
    )
    parser.add_argument(
        "--extra-core-cmake-arg",
        action="append",
        required=False,
        help="Extra CMake argument as <name>=<value>. The argument is passed to CMake as -D<name>=<value> and is included after all CMake arguments added by build.py for the core builds.",
    )
    parser.add_argument(
        "--override-core-cmake-arg",
        action="append",
        required=False,
        help="Override specified CMake argument in the build as <name>=<value>. The argument is passed to CMake as -D<name>=<value>. This flag only impacts CMake arguments that are used by build.py. To unconditionally add a CMake argument to the core build use --extra-core-cmake-arg.",
    )
    parser.add_argument(
        "--extra-backend-cmake-arg",
        action="append",
        required=False,
        help="Extra CMake argument for a backend build as <backend>:<name>=<value>. The argument is passed to CMake as -D<name>=<value> and is included after all CMake arguments added by build.py for the backend.",
    )
    parser.add_argument(
        "--override-backend-cmake-arg",
        action="append",
        required=False,
        help="Override specified backend CMake argument in the build as <backend>:<name>=<value>. The argument is passed to CMake as -D<name>=<value>. This flag only impacts CMake arguments that are used by build.py. To unconditionally add a CMake argument to the backend build use --extra-backend-cmake-arg.",
    )
    parser.add_argument(
        "--build-presets-file",
        type=str,
        required=False,
        default=None,
        help="(EXPERIMENTAL; requires TRITON_BUILD_EXPERIMENTAL=1) Path to a build "
        "presets JSON file that pins per-component cmake flags (tag, cmake_args, "
        "extra_cmake_args, library_path) for core/backends/repoagents/caches. "
        "Command-line flags take precedence over the file. With --dryrun, a "
        "provenance-annotated snapshot of every resolved cmake flag (labeled "
        "cli/preset/default) is written to build_presets.json in the build "
        "directory; that file can be loaded back with this flag. See "
        "tools/build/build_presets.py for the schema.",
    )
    parser.add_argument(
        "--release-version",
        required=False,
        default=None,
        help="Override the wheel base version (TRI-1118). When set, exported "
        "as TRITON_RELEASE_VERSION so build_wheel.py uses it as the bare "
        "PEP 440 version. When unset, build.py falls back to --version when "
        "it matches X.Y.Z release-semantic, otherwise leaves the env var "
        "unset and lets the in-tree TRITON_VERSION file rule (PEP 817 path).",
    )
    parser.add_argument(
        "--triton-container-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["triton_container_version"],
        help="This flag sets the container version for Triton Inference Server to be built. Default: the latest released version.",
    )
    parser.add_argument(
        "--upstream-container-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["upstream_container_version"],
        help="This flag sets the upstream container version for Triton Inference Server to be built. Default: the latest released version.",
    )
    parser.add_argument(
        "--cuda-dl-base-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["cuda_dl_base_version"],
        help="This flag sets the cuda-dl-base container train and its CUDA version, as a matched pair, used for the default build base image. Default: the latest supported version.",
    )
    parser.add_argument(
        "--ort-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["ort_version"],
        help="This flag sets the ORT version for Triton Inference Server to be built. Default: the latest supported version.",
    )
    parser.add_argument(
        "--ort-openvino-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["ort_openvino_version"],
        help="This flag sets the OpenVino version for Triton Inference Server to be built. Default: the latest supported version.",
    )
    parser.add_argument(
        "--ort-repo",
        required=False,
        type=str,
        default="https://github.com/microsoft/onnxruntime",
        help="ONNX Runtime git repo URL for source builds. NOTE: the ROCm/MIGraphX "
        "plugin-EP path does NOT build ONNX Runtime core from source; it fetches the "
        "prebuilt upstream release tarball selected by --ort-version. Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--ort-branch",
        required=False,
        type=str,
        default="v1.29.0",
        help="ONNX Runtime git branch/tag for source builds. NOTE: unused by the "
        "ROCm/MIGraphX plugin-EP path, which uses the prebuilt release tarball "
        "(see --ort-version). Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--migraphx-repo",
        required=False,
        type=str,
        default="https://github.com/ROCm/AMDMIGraphX.git",
        help="MIGraphX git repo URL when building from source. Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--migraphx-branch",
        required=False,
        type=str,
        default="remove_output_concats2",
        help="MIGraphX git branch, tag, or commit when building from source. "
        "Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--migraphx-build-mode",
        required=False,
        type=str,
        choices=["source", "package"],
        default="source",
        help="How to provision MIGraphX for the ROCm build. 'source' builds "
        "--migraphx-branch from source, reusing a prebuilt rocMLIR (no LLVM "
        "recompile). 'package' pulls prebuilt amdrocm-migraphx packages and "
        "skips the MIGraphX/rocMLIR source builds entirely. Used by onnxruntime "
        "backend.",
    )
    parser.add_argument(
        "--migraphx-package-url",
        required=False,
        type=str,
        default="https://stable.repo.amd.com/rocm/migraphx/packages/debian12/pool/main",
        help="Base URL of the prebuilt amdrocm-migraphx .deb pool (used when "
        "--migraphx-build-mode=package). Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--migraphx-package-version",
        required=False,
        type=str,
        default="2.19.0+rocm10.2.0",
        help="Version tag of the prebuilt amdrocm-migraphx packages (used when "
        "--migraphx-build-mode=package). Must match the base image ROCm train "
        "(e.g. 2.17.0 => rocm10.0.0) and Debian release (debian12). Used by "
        "onnxruntime backend.",
    )
    parser.add_argument(
        "--rocmlir-repo",
        required=False,
        type=str,
        default="https://github.com/ROCm/rocmlirTriton.git",
        help="rocmlirTriton git repo URL. rocmlirTriton (librockCompiler) is "
        "prebuilt once in its own cached Docker layer and MIGraphX links it "
        "instead of rebuilding LLVM/MLIR from source. AMDMIGraphX "
        "release/rocm-rel-10.1 pins ROCm/rocmlirTriton in requirements.txt. "
        "Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--rocmlir-commit",
        required=False,
        type=str,
        default="f347064fea12aa0ab325e1244b65766652a2530c",
        help="rocmlirTriton git commit to prebuild. Freeze a commit from the "
        "ROCm/rocmlirTriton ref named in AMDMIGraphX requirements.txt "
        "(release/rocm-rel-10.1). A branch name is accepted by git fetch, but "
        "it will not invalidate the Docker layer when that branch moves. "
        "Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--onnxruntime-backend-dir",
        required=False,
        type=str,
        default=None,
        help="Path to a local ROCm onnxruntime_backend checkout to build "
        "instead of cloning. When set, this directory is copied into the build "
        "tree in place of the upstream clone. Used by onnxruntime backend (ROCm).",
    )
    for flag, what in (
        ("--python-backend-dir", "python_backend"),
        ("--pytorch-backend-dir", "pytorch_backend"),
        ("--vllm-backend-dir", "vllm_backend"),
    ):
        parser.add_argument(
            flag,
            required=False,
            type=str,
            default=None,
            help="Path to a local ROCm {} checkout to build instead of "
            "cloning or using the checkout under --rocm-src-root. It is "
            "bind-mounted into the build container. Used by the {} backend "
            "(ROCm).".format(what, what.split("_")[0]),
        )
    # Default pin is onnxruntime/onnxruntime-ep-amdgpu@71e1b3d ("Cleanup pad
    # slice overhead" #148 on main), which includes the #output_N-by-name remap.
    # Pass --migraphx-ep-branch=main to follow the branch tip instead.
    parser.add_argument(
        "--migraphx-ep-repo",
        required=False,
        type=str,
        default="https://github.com/onnxruntime/onnxruntime-ep-amdgpu.git",
        help="MIGraphX plugin EP (onnxruntime-ep-amdgpu) git repo URL when "
        "building from source. Produces libmigraphx-ep.so. Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--migraphx-ep-branch",
        required=False,
        type=str,
        default="71e1b3d9345044b574fddeb9d53b91dd5fdb39be",
        help="MIGraphX plugin EP (onnxruntime-ep-amdgpu) git branch, tag, or "
        "commit when building from source. Default is commit 71e1b3d "
        "(Cleanup pad slice overhead #148 on main). Pass 'main' to follow "
        "the branch tip. Used by onnxruntime backend.",
    )
    parser.add_argument(
        "--standalone-openvino-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["standalone_openvino_version"],
        help="This flag sets the standalon OpenVino version for Triton Inference Server to be built. Default: the latest supported version.",
    )
    parser.add_argument(
        "--dcgm-version",
        required=False,
        default=DEFAULT_TRITON_VERSION_MAP["dcgm_version"],
        help="This flag sets the DCGM version for Triton Inference Server to be built. Default: the latest supported version.",
    )
    parser.add_argument(
        "--docker-build-secret",
        action="append",
        required=False,
        metavar="spec",
        help="Pass a build secret to 'docker build' using Docker's own syntax. The spec is forwarded "
        "unchanged, so every form 'docker build --secret' accepts is supported:\n\n"
        "  - 'id=<id>,src=<path>'  read the secret from a file (source= is an accepted alias)\n"
        "  - 'id=<id>,env=<var>'   read the secret from an environment variable\n"
        "  - 'id=<id>'             read the environment variable of the same name\n\n"
        "May be repeated. The secret is available to a Dockerfile step that mounts it with "
        "'RUN --mount=type=secret,id=<id>', and never becomes part of an image layer.\n\n"
        "A spec may additionally carry 'target=<path>'. Docker rejects that key on the command line "
        "because it belongs to the Dockerfile mount, so it is stripped from the build command and "
        "applied where the Dockerfile is generated.\n\n"
        "The id 'apt_sources' carries extra meaning: it is also mounted for the duration of each apt step "
        "in the generated Dockerfile and Dockerfile.buildbase, so package installs resolve through a "
        "package mirror. It lands on 'target' when the spec sets one, and on "
        "/etc/apt/sources.list.d/nvidia-artifactory-ubuntu.list otherwise. When the secret is omitted the "
        "generated Dockerfiles are unchanged and apt uses the distribution repositories.",
    )
    parser.add_argument(
        "--triton-wheels-dependencies-group",
        required=False,
        type=str,
        default="all",
        help="The group of dependencies for Triton wheels to be installed. Default value is 'all'.",
    )
    FLAGS = parser.parse_args()

    if FLAGS.image is None:
        FLAGS.image = []
    if FLAGS.repo_tag is None:
        FLAGS.repo_tag = []
    if FLAGS.backend is None:
        FLAGS.backend = []
    if FLAGS.endpoint is None:
        FLAGS.endpoint = []
    if FLAGS.filesystem is None:
        FLAGS.filesystem = []
    if FLAGS.repoagent is None:
        FLAGS.repoagent = []
    if FLAGS.cache is None:
        FLAGS.cache = []
    if FLAGS.library_paths is None:
        FLAGS.library_paths = []
    if FLAGS.extra_core_cmake_arg is None:
        FLAGS.extra_core_cmake_arg = []
    if FLAGS.override_core_cmake_arg is None:
        FLAGS.override_core_cmake_arg = []
    if FLAGS.override_backend_cmake_arg is None:
        FLAGS.override_backend_cmake_arg = []
    if FLAGS.extra_backend_cmake_arg is None:
        FLAGS.extra_backend_cmake_arg = []
    if FLAGS.docker_build_secret is None:
        FLAGS.docker_build_secret = []

    FLAGS.boost_url = os.getenv(
        "TRITON_BOOST_URL",
        "https://archives.boost.io/release/1.80.0/source/boost_1_80_0.tar.gz",
    )
    FLAGS.boost_sha256 = (
        "4b2136f98bdd1f5857f1c3dea9ac2018effe65286cf251534b6ae20cc45e1847"
    )
    # if --enable-all is specified, then update FLAGS to enable all
    # settings, backends, repo-agents, caches, file systems, endpoints, etc.
    if FLAGS.enable_all:
        enable_all()

    # Resolve the distro after --enable-all, which can turn on ROCm. ROCm
    # builds default to Debian 12 (ROCm 10.2); non-ROCm builds keep ubuntu.
    if FLAGS.linux_distro is None:
        FLAGS.linux_distro = "debian" if FLAGS.enable_rocm else "ubuntu"

    # ROCm 10.2 is Debian 12 only. The Ubuntu 24.04 ROCm 7.2.x path has been
    # removed from this branch, so fail early instead of building it.
    if FLAGS.enable_rocm and FLAGS.linux_distro != "debian":
        raise Exception(
            "ROCm builds on this branch support only --linux-distro=debian "
            f"(ROCm 10.2, Debian 12); got --linux-distro={FLAGS.linux_distro}"
        )

    if FLAGS.mi300x_only and not FLAGS.enable_rocm:
        raise Exception("--mi300x-only requires --enable-rocm")
    if FLAGS.rocm_arch is None:
        FLAGS.rocm_arch = "gfx942" if FLAGS.mi300x_only else "gfx942,gfx950"
    if FLAGS.mi300x_only and FLAGS.rocm_arch.replace(" ", "") != "gfx942":
        raise Exception(
            "--mi300x-only builds for gfx942 only; "
            f"got --rocm-arch={FLAGS.rocm_arch}"
        )

    # Debian 12 is CPython 3.11 and has no CUDA. The default "all" extra
    # installs cupy-cuda13x, which cannot be installed in this image.
    if (
        FLAGS.enable_rocm
        and FLAGS.linux_distro == "debian"
        and FLAGS.triton_wheels_dependencies_group == "all"
    ):
        FLAGS.triton_wheels_dependencies_group = "test"

    # When doing a docker build, --build-dir, --install-dir and
    # --cmake-dir must not be set. We will use the build/ subdir
    # within the server/ repo that contains this build.py script for
    # --build-dir. If not doing a docker build, --build-dir must be
    # set.
    if FLAGS.no_container_build:
        if FLAGS.build_dir is None:
            fail("--no-container-build requires --build-dir")
        if FLAGS.install_dir is None:
            FLAGS.install_dir = os.path.join(FLAGS.build_dir, "opt", "tritonserver")
        if FLAGS.cmake_dir is None:
            FLAGS.cmake_dir = THIS_SCRIPT_DIR
    else:
        if FLAGS.build_dir is not None:
            fail("--build-dir must not be set for container-based build")
        if FLAGS.install_dir is not None:
            fail("--install-dir must not be set for container-based build")
        if FLAGS.cmake_dir is not None:
            fail("--cmake-dir must not be set for container-based build")
        FLAGS.build_dir = os.path.join(THIS_SCRIPT_DIR, "build")

    # Determine the versions. Start with Triton version, if --version
    # is not explicitly specified read from TRITON_VERSION file.
    if FLAGS.version is None:
        FLAGS.version = DEFAULT_TRITON_VERSION_MAP["release_version"]

    # TRI-1118 — choose whether to export TRITON_RELEASE_VERSION based on
    # the resolved Triton version:
    #   - --release-version explicitly passed     -> use it (override)
    #   - FLAGS.version matches X.Y.Z             -> propagate FLAGS.version
    #   - anything else (dev / pre-release / etc) -> leave unset so the
    #                                                wheel build reads the
    #                                                in-tree TRITON_VERSION
    #                                                file (PEP 817 variant).
    # The container build forwards this env var via `docker run -e`
    # (create_docker_build_script). For --no-container-build, the
    # cmake_build subprocess inherits the host env directly.
    if FLAGS.release_version is not None:
        os.environ.setdefault("TRITON_RELEASE_VERSION", FLAGS.release_version)
    elif re.match(r"^\d+\.\d+\.\d+$", FLAGS.version):
        os.environ.setdefault("TRITON_RELEASE_VERSION", FLAGS.version)

    if FLAGS.build_parallel is None:
        FLAGS.build_parallel = default_build_parallel()

    log("Building Triton Inference Server")
    log("platform {}".format(target_platform()))
    log("machine {}".format(target_machine()))
    log("version {}".format(FLAGS.version))
    log("build dir {}".format(FLAGS.build_dir))
    log("install dir {}".format(FLAGS.install_dir))
    log("cmake dir {}".format(FLAGS.cmake_dir))

    # Determine the default repo-tag that should be used for images,
    # backends, repo-agents, and caches if a repo-tag is not given
    # explicitly. For release branches we use the release branch as
    # the default, otherwise we use 'main'.
    default_repo_tag = (
        "main"
        if FLAGS.triton_container_version.endswith("dev")
        else "r" + FLAGS.triton_container_version
    )
    log("default repo-tag: {}".format(default_repo_tag))
    # Upstream core tag used by repo agents on ROCm builds. It is kept apart
    # from components so that --repo-tag cannot change it.
    FLAGS.upstream_core_tag = default_repo_tag

    # For other versions use the TRITON_VERSION_MAP unless explicitly
    # given.
    FLAGS.container_version, FLAGS.upstream_container_version = container_versions(
        FLAGS.version, FLAGS.container_version, FLAGS.upstream_container_version
    )

    log("container version {}".format(FLAGS.container_version))
    log("upstream container version {}".format(FLAGS.upstream_container_version))

    for ep in FLAGS.endpoint:
        log(f'endpoint "{ep}"')
    for fs in FLAGS.filesystem:
        log(f'filesystem "{fs}"')

    # Initialize map of backends to build and repo-tag for each.
    backends = {}
    for be in FLAGS.backend:
        parts = be.split(":")
        if len(parts) == 1:
            parts.append(default_repo_tag)
        log('backend "{}" at tag/branch "{}"'.format(parts[0], parts[1]))
        backends[parts[0]] = parts[1]

    if "vllm" in backends:
        if "python" not in backends:
            log(
                "vLLM backend requires Python backend, adding Python backend with tag {}".format(
                    backends["vllm"]
                )
            )
            backends["python"] = backends["vllm"]

    # ROCm: warn about backends that are not yet enabled
    if FLAGS.enable_rocm and backends:
        backend_names = list(backends.keys())
        rocm_enabled = ("onnxruntime", "python", "pytorch", "vllm", "tensorflow")
        not_enabled = [b for b in backend_names if b not in rocm_enabled]
        if not_enabled:
            print(
                "Backend(s) {} are not yet enabled for ROCm.".format(
                    ", ".join(not_enabled)
                )
            )

    # ROCm builds always include the checksum repo agent. Its .so is installed
    # into /opt/tritonserver/repoagents, which the release docs promise; without
    # it, models that request the agent fail to load.
    if FLAGS.enable_rocm and not any(
        ra.split(":")[0] == "checksum" for ra in FLAGS.repoagent
    ):
        FLAGS.repoagent.append("checksum")

    # Initialize map of repo agents to build and repo-tag for each.
    repoagents = {}
    for be in FLAGS.repoagent:
        parts = be.split(":")
        if len(parts) == 1:
            parts.append(default_repo_tag)
        log('repoagent "{}" at tag/branch "{}"'.format(parts[0], parts[1]))
        repoagents[parts[0]] = parts[1]

    # Initialize map of caches to build and repo-tag for each.
    caches = {}
    for be in FLAGS.cache:
        parts = be.split(":")
        if len(parts) == 1:
            parts.append(default_repo_tag)
        log('cache "{}" at tag/branch "{}"'.format(parts[0], parts[1]))
        caches[parts[0]] = parts[1]

    # Initialize map of docker images.
    images = {}
    for img in FLAGS.image:
        parts = img.split(",")
        fail_if(
            len(parts) != 2, "--image must specify <image-name>,<full-image-registry>"
        )
        fail_if(
            parts[0] not in ["base", "gpu-base", "pytorch", "inference"],
            "unsupported value for --image",
        )
        log('image "{}": "{}"'.format(parts[0], parts[1]))
        images[parts[0]] = parts[1]

    # Initialize map of library paths for each backend.
    library_paths = {}
    for lpath in FLAGS.library_paths:
        parts = lpath.split(":")
        if len(parts) == 2:
            log('backend "{}" library path "{}"'.format(parts[0], parts[1]))
            library_paths[parts[0]] = parts[1]

    # Parse any explicitly specified cmake arguments
    for cf in FLAGS.extra_core_cmake_arg:
        parts = cf.split("=")
        fail_if(len(parts) != 2, "--extra-core-cmake-arg must specify <name>=<value>")
        log('CMake core extra "-D{}={}"'.format(parts[0], parts[1]))
        EXTRA_CORE_CMAKE_FLAGS[parts[0]] = parts[1]

    for cf in FLAGS.override_core_cmake_arg:
        parts = cf.split("=")
        fail_if(
            len(parts) != 2, "--override-core-cmake-arg must specify <name>=<value>"
        )
        log('CMake core override "-D{}={}"'.format(parts[0], parts[1]))
        OVERRIDE_CORE_CMAKE_FLAGS[parts[0]] = parts[1]

    for cf in FLAGS.extra_backend_cmake_arg:
        parts = cf.split(":", 1)
        fail_if(
            len(parts) != 2,
            "--extra-backend-cmake-arg must specify <backend>:<name>=<value>",
        )
        be = parts[0]
        parts = parts[1].split("=", 1)
        fail_if(
            len(parts) != 2,
            "--extra-backend-cmake-arg must specify <backend>:<name>=<value>",
        )
        fail_if(
            be not in backends,
            '--extra-backend-cmake-arg specifies backend "{}" which is not included in build'.format(
                be
            ),
        )
        log('backend "{}" CMake extra "-D{}={}"'.format(be, parts[0], parts[1]))
        if be not in EXTRA_BACKEND_CMAKE_FLAGS:
            EXTRA_BACKEND_CMAKE_FLAGS[be] = {}
        EXTRA_BACKEND_CMAKE_FLAGS[be][parts[0]] = parts[1]

    for cf in FLAGS.override_backend_cmake_arg:
        parts = cf.split(":", 1)
        fail_if(
            len(parts) != 2,
            "--override-backend-cmake-arg must specify <backend>:<name>=<value>",
        )
        be = parts[0]
        parts = parts[1].split("=", 1)
        fail_if(
            len(parts) != 2,
            "--override-backend-cmake-arg must specify <backend>:<name>=<value>",
        )
        fail_if(
            be not in backends,
            '--override-backend-cmake-arg specifies backend "{}" which is not included in build'.format(
                be
            ),
        )
        log('backend "{}" CMake override "-D{}={}"'.format(be, parts[0], parts[1]))
        if be not in OVERRIDE_BACKEND_CMAKE_FLAGS:
            OVERRIDE_BACKEND_CMAKE_FLAGS[be] = {}
        OVERRIDE_BACKEND_CMAKE_FLAGS[be][parts[0]] = parts[1]

    # Per-backend clone-organization overrides. Empty unless the experimental
    # --build-presets-file supplies a TRITON_REPO_ORGANIZATION for a backend, in
    # which case the backend build loop below clones from that organization.
    backend_org_overrides = {}

    # Snapshots captured BEFORE applying a preset, so the --dryrun dump can tell
    # which values came from the CLI vs the preset file vs build.py defaults.
    _bp_before_backends = dict(backends)
    _bp_before_repoagents = dict(repoagents)
    _bp_before_caches = dict(caches)
    _bp_cli_extra_be = {be: set(m) for be, m in EXTRA_BACKEND_CMAKE_FLAGS.items()}
    _bp_cli_override_be = {be: set(m) for be, m in OVERRIDE_BACKEND_CMAKE_FLAGS.items()}
    _bp_cli_core = set(EXTRA_CORE_CMAKE_FLAGS) | set(OVERRIDE_CORE_CMAKE_FLAGS)

    # Experimental: apply a build preset (all load/validate/precedence logic lives
    # in tools/build/build_presets.py). Command-line flags win over the file.
    if FLAGS.build_presets_file is not None:
        from tools.build import build_presets

        try:
            for msg in build_presets.apply(
                FLAGS.build_presets_file,
                backends=backends,
                repoagents=repoagents,
                caches=caches,
                cli_backend_specs=FLAGS.backend,
                cli_repoagent_specs=FLAGS.repoagent,
                cli_cache_specs=FLAGS.cache,
                library_paths=library_paths,
                extra_backend_flags=EXTRA_BACKEND_CMAKE_FLAGS,
                override_backend_flags=OVERRIDE_BACKEND_CMAKE_FLAGS,
                extra_core_flags=EXTRA_CORE_CMAKE_FLAGS,
                override_core_flags=OVERRIDE_CORE_CMAKE_FLAGS,
                backend_org_overrides=backend_org_overrides,
            ):
                log(msg)
        except build_presets.BuildPresetError as e:
            fail(str(e))

    if FLAGS.enable_coverage:
        coverage_flags = [EXTRA_CORE_CMAKE_FLAGS]
        for be in backends:
            coverage_flags.append(EXTRA_BACKEND_CMAKE_FLAGS.setdefault(be, {}))
        for flags in coverage_flags:
            for name in ("CMAKE_C_FLAGS", "CMAKE_CXX_FLAGS"):
                flags[name] = (flags.get(name, "") + " --coverage").strip()
        log("coverage: core and backends built with --coverage")

    # Initialize map of common components and repo-tag for each.
    # ROCm builds use ROCm org repos and tags (triton-inference-server-core, triton-inference-server-backend, triton-inference-server-third_party).
    if FLAGS.enable_rocm:
        # Leave the organization on github.com/triton-inference-server.
        # repo-common is fetched from ${TRITON_REPO_ORGANIZATION}/common.git,
        # and AMD-Ecosystem/common is not readable from the build container.
        # Core, backend, and third_party are cloned from the ROCm org unless
        # --rocm-src-root bind-mounts local checkouts over those fetches.
        components = {
            "common": default_repo_tag,
            "core": rocm_repo_tag(),
            "backend": rocm_repo_tag(),
            "thirdparty": rocm_repo_tag(),
        }
        local_mounts = rocm_local_src_bind_mounts()
        mounted_dests = {dest for _, dest in local_mounts}
        for src, dest in local_mounts:
            log("ROCm local source {} -> {}".format(src, dest))
        if "/mnt/core" not in mounted_dests:
            log(
                "ROCm core, backend, and third_party will be cloned "
                "at {}".format(rocm_repo_tag())
            )
        elif FLAGS.rocm_src_root:
            for name, dest, required in ROCM_SRC_REPOS:
                if not required and dest not in mounted_dests:
                    log(
                        "ROCm {} is not under {}; it will be cloned".format(
                            name, os.path.abspath(os.path.expanduser(FLAGS.rocm_src_root))
                        )
                    )
        if any(dest == "/mnt/core" for _, dest in local_mounts):
            EXTRA_CORE_CMAKE_FLAGS.setdefault(
                "FETCHCONTENT_SOURCE_DIR_REPO-CORE", "/mnt/core"
            )
        if any(dest == "/mnt/backend" for _, dest in local_mounts):
            EXTRA_CORE_CMAKE_FLAGS.setdefault(
                "FETCHCONTENT_SOURCE_DIR_REPO-BACKEND", "/mnt/backend"
            )
        if any(dest == "/mnt/third_party" for _, dest in local_mounts):
            EXTRA_CORE_CMAKE_FLAGS.setdefault(
                "FETCHCONTENT_SOURCE_DIR_REPO-THIRD-PARTY", "/mnt/third_party"
            )
    else:
        components = {
            "common": default_repo_tag,
            "core": default_repo_tag,
            "backend": default_repo_tag,
            "thirdparty": default_repo_tag,
        }
    for be in FLAGS.repo_tag:
        parts = be.split(":")
        fail_if(len(parts) != 2, "--repo-tag must specify <component-name>:<repo-tag>")
        fail_if(
            parts[0] not in components,
            '--repo-tag <component-name> must be "common", "core", "backend", or "thirdparty"',
        )
        components[parts[0]] = parts[1]
    for c in components:
        log('component "{}" at tag/branch "{}"'.format(c, components[c]))

    # Set the build, install, and cmake directories to use for the
    # generated build scripts and Dockerfiles. If building without
    # Docker, these are the directories specified on the cmdline. If
    # building with Docker, we change these to be directories within
    # FLAGS.tmp_dir inside the Docker container.
    script_repo_dir = THIS_SCRIPT_DIR
    script_build_dir = FLAGS.build_dir
    script_install_dir = script_ci_dir = FLAGS.install_dir
    script_cmake_dir = FLAGS.cmake_dir
    if not FLAGS.no_container_build:
        script_build_dir = os.path.normpath(os.path.join(FLAGS.tmp_dir, "tritonbuild"))
        script_install_dir = os.path.normpath(os.path.join(script_build_dir, "install"))
        script_ci_dir = os.path.normpath(os.path.join(script_build_dir, "ci"))
        script_repo_dir = script_cmake_dir = "/workspace"

    script_name = "cmake_build"

    # Write the build script that invokes cmake for the core, backends, repo-agents, and caches.
    pathlib.Path(FLAGS.build_dir).mkdir(parents=True, exist_ok=True)

    # Experimental: on a --dryrun, emit a provenance-annotated snapshot of the
    # fully-resolved cmake configuration -- every -D each component receives, as
    # in cmake_build -- to <build-dir>/build_presets.json, labeling each value's
    # source (cli / preset / default). The file can be loaded back with
    # --build-presets-file to pin every flag. Gated behind
    # TRITON_BUILD_EXPERIMENTAL=1.
    if FLAGS.dryrun and os.getenv("TRITON_BUILD_EXPERIMENTAL") == "1":
        from tools.build import build_presets

        _bp_be = [b for b in backends if b not in CORE_BACKENDS]
        try:
            for msg in build_presets.write_snapshot(
                os.path.join(FLAGS.build_dir, "build_presets.json"),
                parser=parser,
                argv=sys.argv,
                core_args=core_cmake_args(
                    components, backends, script_cmake_dir, script_install_dir
                ),
                backend_args={
                    be: backend_cmake_args(
                        images, components, be, script_install_dir, library_paths
                    )
                    for be in _bp_be
                },
                repoagent_args={
                    ra: repoagent_cmake_args(images, components, ra, script_install_dir)
                    for ra in repoagents
                },
                cache_args={
                    ca: cache_cmake_args(images, components, ca, script_install_dir)
                    for ca in caches
                },
                backends=backends,
                repoagents=repoagents,
                caches=caches,
                before_backends=_bp_before_backends,
                before_repoagents=_bp_before_repoagents,
                before_caches=_bp_before_caches,
                cli_backend_specs=FLAGS.backend,
                cli_repoagent_specs=FLAGS.repoagent,
                cli_cache_specs=FLAGS.cache,
                cli_extra_be=_bp_cli_extra_be,
                cli_override_be=_bp_cli_override_be,
                cli_core=_bp_cli_core,
                extra_backend_flags=EXTRA_BACKEND_CMAKE_FLAGS,
                override_backend_flags=OVERRIDE_BACKEND_CMAKE_FLAGS,
                extra_core_flags=EXTRA_CORE_CMAKE_FLAGS,
                override_core_flags=OVERRIDE_CORE_CMAKE_FLAGS,
                library_paths=library_paths,
            ):
                log(msg)
        except build_presets.BuildPresetError as e:
            fail(str(e))

    with BuildScript(
        os.path.join(FLAGS.build_dir, script_name),
        verbose=FLAGS.verbose,
        desc=("Build script for Triton Inference Server"),
    ) as cmake_script:
        # Avoid Git credential prompt when cloning public FetchContent repos
        if target_platform() == "windows":
            cmake_script.cmd("$env:GIT_TERMINAL_PROMPT=0")
        else:
            cmake_script.cmd("export GIT_TERMINAL_PROMPT=0")
        cmake_script.blankln()

        # Run the container pre-build command if the cmake build is
        # being done within the build container.
        if not FLAGS.no_container_build and FLAGS.container_prebuild_command:
            cmake_script.cmd(FLAGS.container_prebuild_command, check_exitcode=True)
            cmake_script.blankln()

        # Commands to build the core shared library and the server executable.
        if not FLAGS.no_core_build:
            core_build(
                cmake_script,
                script_repo_dir,
                script_cmake_dir,
                script_build_dir,
                script_install_dir,
                components,
                backends,
            )

        # Commands to build each backend...
        for be in backends:
            # Core backends are not built separately from core so skip...
            if be in CORE_BACKENDS:
                continue

            # If armnn_tflite backend, source from external repo for git clone
            if be == "armnn_tflite":
                github_organization = "https://gitlab.com/arm-research/smarter/"
            else:
                github_organization = backend_org_overrides.get(
                    be, FLAGS.github_organization
                )

            if be == "vllm":
                if FLAGS.enable_rocm:
                    github_organization = "https://github.com/AMD-Ecosystem"
                    backends[be] = rocm_repo_tag()
                backend_clone(
                    be,
                    cmake_script,
                    backends[be],
                    script_build_dir,
                    script_install_dir,
                    github_organization,
                )
            else:
                backend_build(
                    be,
                    cmake_script,
                    backends[be],
                    script_build_dir,
                    script_install_dir,
                    github_organization,
                    images,
                    components,
                    library_paths,
                )

        # Commands to build each repo agent...
        for ra in repoagents:
            repo_agent_build(
                ra,
                cmake_script,
                script_build_dir,
                script_install_dir,
                repoagent_repo,
                repoagents,
            )

        # Commands to build each cache...
        for cache in caches:
            cache_build(
                cache,
                cmake_script,
                script_build_dir,
                script_install_dir,
                cache_repo,
                caches,
            )

        # Commands needed only when building with Docker...
        if not FLAGS.no_container_build:
            # Commands to collect all the build artifacts needed for CI
            # testing.
            cibase_build(
                cmake_script,
                script_repo_dir,
                script_cmake_dir,
                script_build_dir,
                script_install_dir,
                script_ci_dir,
                backends,
            )

            # When building with Docker the install and ci artifacts
            # written to the build-dir while running the docker container
            # may have root ownership, so give them permissions to be
            # managed by all users on the host system.
            finalize_build(cmake_script, script_install_dir, script_ci_dir)

    # If --no-container-build is not specified then we perform the
    # actual build within a docker container and from that create the
    # final tritonserver docker image. For the build we need to
    # generate a few Dockerfiles and a top-level script that drives
    # the build process.
    if not FLAGS.no_container_build:
        script_name = "docker_build"

        ensure_rocm_base_images()
        create_build_dockerfiles(
            script_build_dir, images, backends, repoagents, caches, FLAGS.endpoint
        )
        create_docker_build_script(script_name, script_install_dir, script_ci_dir)

    ensure_rocm_tensorflow_image(backends)

    # In not dry-run, execute the script to perform the build...  If a
    # container-based build is requested use 'docker_build' script,
    # otherwise build directly on this system using cmake script.
    if not FLAGS.dryrun:
        p = subprocess.Popen([f"./{script_name}"], cwd=FLAGS.build_dir)
        p.wait()
        fail_if(p.returncode != 0, "build failed")
