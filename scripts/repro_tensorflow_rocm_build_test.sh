#!/usr/bin/env bash
#
# Reproduce TensorFlow ROCm build (py3.12 target) and run a GPU visibility test.
#

set -euo pipefail

TF_REPO="${TF_REPO:-https://github.com/ROCm/tensorflow-upstream.git}"
TF_BRANCH="${TF_BRANCH:-develop-upstream}"
TF_WORKDIR="${TF_WORKDIR:-/workspace}"
TF_PYTHON_VERSION="${TF_PYTHON_VERSION:-3.12}"
TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS:-gfx908,gfx90a,gfx942,gfx950,gfx1030,gfx1100,gfx1101,gfx1102,gfx1200,gfx1201}"
TF_CLANG_PATH="${TF_CLANG_PATH:-/usr/lib/llvm-19/bin/clang}"
TF_PATCH_FILE="${TF_PATCH_FILE:-/workspace/patches/tensorflow_tritonapi_build_develop-upstream_adjusted.patch}"
TF_TEST_VENV="${TF_TEST_VENV:-/opt/tf-test-venv}"
# Set to 0 where no GPU is visible (e.g. inside `docker build`).
TF_RUN_GPU_TEST="${TF_RUN_GPU_TEST:-1}"

echo "== TensorFlow ROCm reproduce script =="
echo "Repo:   ${TF_REPO}"
echo "Branch: ${TF_BRANCH}"
echo "Workdir:${TF_WORKDIR}"
echo "Py:     ${TF_PYTHON_VERSION}"
echo "GPU targets: ${TF_ROCM_AMDGPU_TARGETS}"
echo "Clang:  ${TF_CLANG_PATH}"
echo "Patch:  ${TF_PATCH_FILE}"

mkdir -p "${TF_WORKDIR}"
cd "${TF_WORKDIR}"

if [ -d tensorflow-upstream/.git ]; then
  echo "Using existing tensorflow-upstream checkout"
else
  echo "Cloning tensorflow-upstream"
  git clone "${TF_REPO}" tensorflow-upstream
fi

cd tensorflow-upstream
git fetch --all --tags
# A patch applied by a previous run (possibly an older version of the patch)
# blocks switching commits, so restore the files it modifies and remove the
# files it adds. Any other local change still makes the checkout fail rather
# than being discarded.
if [ -f "${TF_PATCH_FILE}" ]; then
  echo "Restoring files touched by ${TF_PATCH_FILE} before checkout"
  for f in $(sed -n 's#^+++ b/##p' "${TF_PATCH_FILE}"); do
    if git ls-files --error-unmatch -- "${f}" >/dev/null 2>&1; then
      git checkout -- "${f}"
    else
      rm -f -- "${f}"
    fi
  done
fi
git checkout "${TF_BRANCH}"

# Patch is required: a missing patch would silently produce an unpatched build.
if [ ! -f "${TF_PATCH_FILE}" ]; then
  echo "ERROR: Patch file not found: ${TF_PATCH_FILE}"
  exit 1
fi

# Persistent checkouts may already have the patch applied from a previous run.
if git apply --reverse --check "${TF_PATCH_FILE}" 2>/dev/null; then
  echo "Patch already applied, skipping: ${TF_PATCH_FILE}"
elif git apply --check "${TF_PATCH_FILE}"; then
  echo "Applying patch: ${TF_PATCH_FILE}"
  git apply "${TF_PATCH_FILE}"
else
  echo "ERROR: Patch does not apply cleanly: ${TF_PATCH_FILE}"
  exit 1
fi

python3 -m pip install --upgrade pip setuptools wheel
python3 -m pip install -r requirements_lock_3_12.txt

# Avoid SIGPIPE/141 from 'yes' under pipefail once configure stops reading.
set +o pipefail
yes "" | TF_NEED_CLANG=0 TF_NEED_ROCM=1 ROCM_PATH=/opt/rocm PYTHON_BIN_PATH=/usr/bin/python3 ./configure
set -o pipefail

# Bazel's external repo name depends on the bzlmod setup (e.g. "python_3_12_..." or
# "rules_python++python+python_3_12_..."), so search for the interpreter instead of
# hard-coding one path. Prints nothing if Bazel hasn't fetched it yet.
find_hermetic_python() {
  local py_tag="${TF_PYTHON_VERSION//./_}"
  ls -1 "$(bazel info output_base)"/external/*python_${py_tag}_x86_64-unknown-linux-gnu/bin/python"${TF_PYTHON_VERSION}" 2>/dev/null | head -n 1 || true
}

# Older versions of this script pip-installed the wheel into Bazel's hermetic interpreter.
# Bazel's build tools run on that interpreter, and an installed `tensorflow` shadows the
# source tree, so the TF API extraction step fails with "cannot import name 'test' from
# partially initialized module tensorflow._api.v2.__internal__". Clean a reused cache.
HERMETIC_PY="$(find_hermetic_python)"
if [ -n "${HERMETIC_PY}" ] && (cd /tmp && "${HERMETIC_PY}" -c "import tensorflow" >/dev/null 2>&1); then
  echo "Removing packages pip-installed into Bazel's hermetic Python: ${HERMETIC_PY}"
  "${HERMETIC_PY}" -m pip freeze --all | cut -d= -f1 | cut -d' ' -f1 | grep -vx pip \
    | xargs -r "${HERMETIC_PY}" -m pip uninstall -y
fi

# ROCm build flags. Do NOT use `--config=rocm` alone: in this tree it only expands to
# `no_tfrt`, and the ROCm toolchain (`rocm_clang_hermetic` in third_party/xla/tensorflow.bazelrc)
# is never imported, so the build silently produces a CPU-only wheel.
# These flags mirror `rocm_clang_hermetic` (rocm_base is defined in the root .bazelrc).
# `no_tfrt` still applies via the `build --config=rocm` line that ./configure writes.
ROCM_BAZEL_FLAGS=(
  --config=rocm_base
  --@rules_ml_toolchain//common:enable_rocm=True
  --@rules_ml_toolchain//common:enable_cuda=False
  --@rules_ml_toolchain//common:enable_sycl=False
  --@rules_ml_toolchain//common:enable_hermetic_cc=True
  --@local_config_rocm//rocm:rocm_path_type=hermetic
  # rocm_base selects the sysroot's libstdc++ (GCC 8), which lacks <span> needed by
  # flatbuffers' host tools. Use libc++ like the CPU build (common:linux). Must come
  # after --config=rocm_base so it overrides it.
  --@rules_ml_toolchain//common:stdlib=libc++
  --@rules_ml_toolchain//common:static_libcxx=true
  # The hermetic clang driver warns about -rtlib=compiler-rt on C compiles, and -Werror
  # from the toolchain turns that into a failure (e.g. brotli). Demote just that warning.
  --copt=-Wno-error=unused-command-line-argument
  --host_copt=-Wno-error=unused-command-line-argument
)

bazel build \
  "${ROCM_BAZEL_FLAGS[@]}" \
  --repo_env=HERMETIC_PYTHON_VERSION="${TF_PYTHON_VERSION}" \
  --repo_env=WHEEL_NAME=tensorflow_rocm \
  --repo_env=TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS}" \
  --action_env=TF_PYTHON_VERSION="${TF_PYTHON_VERSION}" \
  --action_env=CLANG_COMPILER_PATH="${TF_CLANG_PATH}" \
  --action_env=CC="${TF_CLANG_PATH}" \
  --action_env=CXX="${TF_CLANG_PATH}++" \
  --action_env=TF_ROCM_AMDGPU_TARGETS="${TF_ROCM_AMDGPU_TARGETS}" \
  //tensorflow/tools/pip_package:wheel \
  --verbose_failures

WHEEL_PATH="$(ls -1 bazel-bin/tensorflow/tools/pip_package/wheel_house/tensorflow_rocm-*.whl | tail -n 1)"
echo "Built wheel: ${WHEEL_PATH}"

PY312="$(find_hermetic_python)"

if [ -z "${PY312}" ] || [ ! -x "${PY312}" ]; then
  echo "ERROR: Hermetic Python ${TF_PYTHON_VERSION} not found under $(bazel info output_base)/external"
  exit 1
fi

# The venv must not depend on Bazel's output base: the Dockerfile keeps that directory in a
# cache mount, so it is not part of the image. Copy the hermetic interpreter out of it.
PY_ROOT="$(dirname "$(dirname "${PY312}")")"
TF_PY_RUNTIME="${TF_PY_RUNTIME:-/opt/tf-python${TF_PYTHON_VERSION}}"
rm -rf "${TF_PY_RUNTIME}"
cp -a "${PY_ROOT}" "${TF_PY_RUNTIME}"
PY_RUNTIME="${TF_PY_RUNTIME}/bin/python${TF_PYTHON_VERSION}"
if [ ! -x "${PY_RUNTIME}" ]; then
  echo "ERROR: copied interpreter missing: ${PY_RUNTIME}"
  exit 1
fi
if find "${TF_PY_RUNTIME}" -lname "*/.cache/bazel/*" | grep -q .; then
  echo "ERROR: ${TF_PY_RUNTIME} still contains symlinks into the Bazel output base"
  exit 1
fi
"${PY_RUNTIME}" -c 'import sys; print("Runtime Python:", sys.version)'

# Install into a throwaway venv, never into Bazel's hermetic interpreter: Bazel's build
# tools (e.g. the TF API extractor) run on that interpreter, and an installed `tensorflow`
# package shadows the source tree and breaks later builds with circular-import errors.
rm -rf "${TF_TEST_VENV}"
"${PY_RUNTIME}" -m venv "${TF_TEST_VENV}"
"${TF_TEST_VENV}/bin/python" -m pip install --upgrade pip
"${TF_TEST_VENV}/bin/python" -m pip install --upgrade "${WHEEL_PATH}"

echo "Wheel location: ${TF_WORKDIR}/tensorflow-upstream/${WHEEL_PATH}"
echo "Test venv:      ${TF_TEST_VENV}"

if [ "${TF_RUN_GPU_TEST}" = "1" ]; then
  TF_TEST_VENV="${TF_TEST_VENV}" "$(dirname "${BASH_SOURCE[0]}")/test_tensorflow_rocm_gpu.sh"
else
  echo "Skipping GPU test (TF_RUN_GPU_TEST=${TF_RUN_GPU_TEST})"
fi

echo "Repro completed successfully."
