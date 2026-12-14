.. meta::
  :description: installing Triton Inference Server for ROCm
  :keywords: installation instructions, Docker, AMD, ROCm, Triton Inference Server

.. _triton-inference-server-on-rocm-installation:

********************************************************************
Triton Inference Server on ROCm installation
********************************************************************

System requirements
====================================================================

To use Triton Inference Server `26.10 <https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0>`__, you need the following prerequisites:

- **ROCm version:** `10.2.0 <https://rocm.docs.amd.com/en/docs-10.2.0/>`__
- **Container operating system:** `Debian 12 with ROCm 10.2.0 <https://rocm.docs.amd.com/en/docs-10.2.0/install/rocm.html?fam=instinct&os=debian&debian-ver=12&w=compute&i=pkgman>`__. The prebuilt image includes this operating system. Use the linked ROCm installation guide when building the base image from source.
- **GPU platform:** AMD Instinct™ MI300X, MI325X, MI350X, MI355X
- **ONNX Runtime:** `1.29.0 <https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html#install-onnx-runtime-for-rocm>`__
- **MIGraphX EP:** `1.0.0+rocm10.2.0 <https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html#install-onnx-runtime-using-pip>`__
- **PyTorch:** `2.14.0 <https://github.com/ROCm/pytorch/tree/release/2.14>`__
- **Python:** `3.12 <https://www.python.org/downloads/release/python-31216/>`__

Install Triton Inference Server
================================================================================

To install Triton Inference Server on ROCm, you have the following options:

* :ref:`using-docker-with-triton-inference-server-pre-installed` **(recommended)**
* :ref:`build-triton-inference-server-rocm-docker-image`

.. _using-docker-with-triton-inference-server-pre-installed:

Use a prebuilt Docker image with Triton Inference Server pre-installed
--------------------------------------------------------------------------------------

Docker is the recommended method to set up a Triton Inference Server environment for model serving,
as it avoids dependency conflicts. The tested, prebuilt image includes Triton Inference Server, Python,
ROCm, and all other requirements.

1. Pull the Docker image. This all-in-one image is built on Debian 12 and ROCm 10.2.0 with the ONNX Runtime, Python,
   PyTorch, and TensorFlow backends enabled. It includes code objects for both ``gfx942`` (MI300X, MI325X) and
   ``gfx950`` (MI350X, MI355X) GPUs.

   .. code-block:: bash

      docker pull rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12

   .. note::

     The vLLM backend isn't supported in this release. It is not included in this image because of PyTorch version
     dependency conflicts. For more information, see :ref:`triton-inference-server-backends`.

2. Start a Docker container using the image.

   .. code-block:: bash

      docker run \
      --name tritonserver_container \
      --device=/dev/kfd \
      --device=/dev/dri \
      --group-add video \
      --ipc=host \
      -it \
      --net=host \
      -e ORT_MIGRAPHX_MODEL_CACHE_PATH=/migraphx_cache \
      -e ORT_MIGRAPHX_CACHE_PATH=/migraphx_cache \
      -v /path/to/your/model_repository/on/host:/models \
      -v /path/to/your/migraphx_cache_save_dir/on/host:/migraphx_cache \
      rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12 \
      tritonserver --model-repository=/models --exit-on-error=false

3. The prebuilt image contains the Triton Server executable, required shared libraries, backends, and repository agents in the following locations:

   - Triton Inference Server executable: ``/opt/tritonserver/bin``
   - Shared libraries: ``/opt/tritonserver/lib``
   - Backends: ``/opt/tritonserver/backends``
   - Repository agents: ``/opt/tritonserver/repoagents``

.. _build-triton-inference-server-rocm-docker-image:

Build from source
--------------------------------------------------------------------------------------

You can build Triton Inference Server on ROCm from source in a Docker container. ROCm builds target
Debian 12 only: ``build.py --enable-rocm`` rejects ``--linux-distro=ubuntu``.

Before you begin, ensure that Docker is installed and running, and that the host has a ROCm 10.2-compatible driver
and a supported AMD Instinct GPU.

1. Clone the `https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0 <https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0>`__
   repository on the ``release/r26.10.amd0`` branch and enter the directory.

   .. code-block:: bash

      git clone -b release/r26.10.amd0 https://github.com/AMD-Ecosystem/triton-inference-server-server.git
      cd triton-inference-server-server

2. Build the Debian 12 and ROCm 10.2.0 base image with Python 3.12.

   .. code-block:: bash

      bash scripts/build_debian12_rocm_102_py312_base.sh

   This script builds the ``localhost/debian12_rocm10.2.0`` image and then the
   ``localhost/debian12_rocm10.2.0-py312`` image, which ``build.py`` uses as the base image.
   Python 3.12 is required by the ``tritonserver`` wheel.

3. Build the TensorFlow ROCm image. This step is required only if you build the TensorFlow backend
   (``--backend=tensorflow``). To build without the TensorFlow backend, skip this step and omit that option
   in the next step.

   .. code-block:: bash

      ./scripts/build_debian12_rocm_102_tensorflow.sh

   This script builds the ``localhost/debian12_rocm10.2.0_tensorflow`` image, which ``build.py`` passes to the
   TensorFlow backend as ``TRITON_TENSORFLOW_DOCKER_IMAGE``. The TensorFlow backend is based on the upstream
   Triton Inference Server r25.07 release, the latest upstream release of this backend.

   Compiling TensorFlow takes hours. For a persistent build that you can retry, see
   :ref:`triton-inference-server-incremental-tensorflow-build`.

4. Build the Triton Inference Server Docker image. The command uses the following options:

   - ``--enable-rocm``: Enable ROCm support.
   - ``--endpoint``: Build with HTTP and gRPC endpoints.
   - ``--backend=onnxruntime``: Build the ONNX Runtime backend with the MIGraphX execution provider.
   - ``--backend=python``, ``--backend=pytorch``, and ``--backend=tensorflow``: Build the Python, PyTorch, and
     TensorFlow backends into the server.
   - ``--linux-distro=debian``: Build on Debian 12 using the ``localhost/debian12_rocm10.2.0-py312`` image.

   .. code-block:: bash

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

5. The above settings build a Triton server with the ONNX Runtime, Python, PyTorch, and TensorFlow backends enabled.
   After the build completes, you can run the Docker container using the same command shown in the
   :ref:`using-docker-with-triton-inference-server-pre-installed` section.

   .. note::

     The vLLM backend isn't supported in this release, so the ``--backend=vllm`` option is not part of this build
     flow, and these instructions don't cover it.

.. _triton-inference-server-incremental-tensorflow-build:

Build the TensorFlow backend incrementally
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

A TensorFlow build inside ``docker build`` can't keep its checkout or Bazel cache, so every retry clones and
recompiles TensorFlow from scratch. The ``scripts/run_tf_build_volume.sh`` script builds the image without the
TensorFlow step, and then runs the TensorFlow build in a container that mounts the following host directories.
Retries then redo only what changed.

.. list-table::
   :header-rows: 1
   :widths: 35 25 40

   * - Host path (environment variable to override)
     - Container path
     - Contents
   * - ``~/tf-workspace`` (``TF_HOST_WORKSPACE``)
     - ``/workspace``
     - ``tensorflow-upstream`` checkout
   * - ``~/.cache/bazel-tf`` (``TF_HOST_BAZEL_CACHE``)
     - ``/root/.cache/bazel``
     - Bazel output base and compiled objects
   * - ``~/.cache/pip-tf`` (``TF_HOST_PIP_CACHE``)
     - ``/root/.cache/pip``
     - pip downloads

1. Run the build inside ``tmux`` and keep a log, because the build takes hours.

   .. code-block:: bash

      tmux new -s tfbuild
      ./scripts/run_tf_build_volume.sh 2>&1 | tee ~/tf_build.log

2. To retry a build and reuse the existing image, set ``SKIP_IMAGE_BUILD=1``.

   .. code-block:: bash

      SKIP_IMAGE_BUILD=1 ./scripts/run_tf_build_volume.sh 2>&1 | tee ~/tf_build.log

When the build succeeds, the script runs ``scripts/package_tf_wheel_image.sh``, which unpacks the
``tensorflow/`` package from the wheel into the ``localhost/debian12_rocm10.2.0_tensorflow`` image. The Triton
TensorFlow backend copies ``libtensorflow_cc.so.2`` and ``libtensorflow_framework.so.2`` from that path.
The ``build.py --backend=tensorflow`` step needs this; otherwise the backend build fails with
``Could not find the file .../tensorflow/libtensorflow_cc.so.2 in container tensorflow_backend_tflib``.
The script keeps the clean build environment as ``localhost/debian12_rocm10.2.0_tensorflow_buildenv``.

To repackage after a build without rerunning it, run ``./scripts/package_tf_wheel_image.sh``.

Keep the following in mind when using this build:

- The build container is named ``tf-rocm-build``. Follow its output with ``docker logs -f tf-rocm-build``, and stop it
  with ``Ctrl+C`` or ``docker stop tf-rocm-build``.
- The build script and patch are mounted from the repository, so edits take effect without rebuilding the image.
- The run fails, instead of reporting success, if the installed TensorFlow isn't a ROCm build or doesn't see any GPUs.
- In this TensorFlow tree, ``--config=rocm`` expands only to ``no_tfrt`` and silently produces a CPU-only wheel.
  ``repro_tensorflow_rocm_build_test.sh`` passes the ``rocm_clang_hermetic`` flags explicitly, along with libc++ and a
  clang warning override. Keep these flags when you change the build command.
- The ``Dockerfile.debian12_rocm10.2.0_tensorflow`` file sets ``TF_ROCM_AMDGPU_TARGETS=gfx942,gfx950``, so a single
  image supports both ``gfx942`` (MI300X, MI325X) and ``gfx950`` (MI350X, MI355X) GPUs. You don't need to build
  separate images for each architecture.

Test the Triton Inference Server installation
======================================================================================

After launching Triton using the ``docker run`` command, you should see the model repository load
successfully. Your models will also show as "READY" in the server logs.

To validate that the server is up and serving models, run the following commands from the host while the
server is running:

.. code-block:: bash

   curl -f localhost:8000/v2/health/ready
   curl -s localhost:8000/v2

The first command exits with status ``0`` and no error output when the server is ready to serve inference requests.
The second command returns the server metadata. The output is similar to the following:

.. code-block:: text

   {"name":"triton","version":"2.74.0","extensions":["classification","sequence","model_repository","model_repository(unload_dependents)","schedule_policy","model_configuration","system_shared_memory","rocm_shared_memory","binary_tensor_data","parameters","statistics","trace","logging"]}

To send an inference request to a model and run a benchmark, see :ref:`run-a-triton-inference-server-example`.
