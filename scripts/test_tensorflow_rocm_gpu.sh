#!/usr/bin/env bash
#
# GPU visibility + smoke test for the TensorFlow ROCm wheel installed by
# repro_tensorflow_rocm_build_test.sh. Needs the GPU device nodes, e.g.:
#   docker run --rm --device=/dev/kfd --device=/dev/dri \
#     --group-add "$(stat -c %g /dev/kfd)" --group-add "$(getent group video | cut -d: -f3)" \
#     <image> /usr/local/bin/test_tensorflow_rocm_gpu.sh
#

set -euo pipefail

TF_TEST_VENV="${TF_TEST_VENV:-/opt/tf-test-venv}"
TEST_PY="${TF_TEST_VENV}/bin/python"

if [ ! -x "${TEST_PY}" ]; then
  echo "ERROR: Test venv not found: ${TF_TEST_VENV} (run repro_tensorflow_rocm_build_test.sh first)"
  exit 1
fi

if [ ! -e /dev/kfd ]; then
  echo "ERROR: /dev/kfd not found; pass --device=/dev/kfd --device=/dev/dri to docker run"
  exit 1
fi

# The hermetic-ROCm build links against ROCm Core SDK system deps (e.g.
# librocm_sysdeps_drm.so.2) that live outside /opt/rocm/lib. Only set this for the test:
# changing LD_LIBRARY_PATH before `bazel build` changes action keys and forces a rebuild.
export LD_LIBRARY_PATH="/opt/rocm/lib/rocm_sysdeps/lib:${LD_LIBRARY_PATH:-}"

# Run outside the source tree so `import tensorflow` resolves to the installed wheel.
cd /tmp

"${TEST_PY}" - <<'PY'
import sys
import tensorflow as tf

# Fail loudly on a CPU-only build instead of reporting success.
if not tf.sysconfig.get_build_info().get("is_rocm_build", False):
    print("ERROR: installed TensorFlow is not a ROCm build (is_rocm_build=False)")
    sys.exit(1)

# Query the list of physical GPU devices
gpus = tf.config.list_physical_devices("GPU")

# Print the total count
print(f"Number of GPUs available: {len(gpus)}")

if not gpus:
    print("ERROR: TensorFlow sees no GPUs")
    sys.exit(1)

# Optionally, list their details
for i, gpu in enumerate(gpus):
    print(f"GPU {i}: {gpu}")

# Smoke test: run a kernel on the GPU, not just enumerate it.
with tf.device("/GPU:0"):
    a = tf.random.normal([1024, 1024])
    b = tf.matmul(a, a)
print(f"GPU matmul ran on {b.device}")
PY

echo "GPU test passed."
