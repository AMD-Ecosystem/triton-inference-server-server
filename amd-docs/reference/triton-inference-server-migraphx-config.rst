.. meta::
  :description: MIGraphX configuration reference for Triton Inference Server on ROCm
  :keywords: Triton Inference Server, ROCm, MIGraphX, ONNX Runtime, environment variables, model cache, HIP graph, configuration

.. _triton-inference-server-migraphx-configuration:

********************************************************************
MIGraphX configuration reference
********************************************************************

The Triton Inference Server ONNX Runtime backend runs models on AMD Instinct GPUs through the MIGraphX execution provider.
An execution provider is a pluggable component of ONNX Runtime that runs a model on specific hardware. The
MIGraphX execution provider is similar to the CUDA and TensorRT execution providers.
This page describes the environment variables, model cache behavior, and model configuration settings that control
MIGraphX when it runs in Triton Inference Server.

.. note::

  The ``ORT_MIGRAPHX_*`` and ``MIGRAPHX_*`` environment variables apply only to ONNX Runtime models that use the
  MIGraphX execution provider. They don't apply to PyTorch or TensorFlow models.

Run Triton Inference Server with MIGraphX settings
====================================================================

Pass the MIGraphX settings to the container as environment variables when you start Triton Inference Server.

.. code-block:: bash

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
   rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12 \
   tritonserver --model-repository=/models --exit-on-error=false

The options in this command have the following effects:

- ``--device=/dev/kfd --device=/dev/dri``: Grants the container access to the AMD GPU devices.
- ``--group-add video --ipc=host --net=host``: Adds the GPU device group, shares host memory, and uses host networking.
- ``-v /path/to/your/model_repository/on/host:/models``: Mounts your model repository. Ensure that this host path
  contains only model checkpoints and model configuration files.
- ``-v /path/to/your/migraphx_cache_save_dir/on/host:/models/cache``: Mounts the compiled model (``.mxr``) cache.
  If you use ``--model-control-mode=explicit``, keep this directory outside the model repository tree so that Triton
  doesn't treat the cache as a model.

Environment variables
====================================================================

The ``ORT_MIGRAPHX_MODEL_CACHE_PATH``, ``ORT_MIGRAPHX_HIP_GRAPH_ENABLE``, ``ORT_MIGRAPHX_COALESCE_IO``, and
``ORT_MIGRAPHX_COMPILE_BATCHES`` variables are defined by the MIGraphX plugin execution provider
(`onnxruntime-ep-amdgpu <https://github.com/onnxruntime/onnxruntime-ep-amdgpu>`__), which Triton Inference Server on
ROCm builds by default. The public
`ONNX Runtime MIGraphX execution provider page <https://onnxruntime.ai/docs/execution-providers/MIGraphX-ExecutionProvider.html>`__
documents ``ORT_MIGRAPHX_MODEL_CACHE_PATH`` but doesn't document ``ORT_MIGRAPHX_HIP_GRAPH_ENABLE``,
``ORT_MIGRAPHX_COALESCE_IO``, or ``ORT_MIGRAPHX_COMPILE_BATCHES``.

.. list-table::
   :header-rows: 1
   :widths: 28 52 20

   * - Variable
     - Description
     - Reference
   * - ``ROCR_VISIBLE_DEVICES``
     - ROCm runtime GPU isolation. Only the listed GPU index or UUID is visible to the container. On Linux, use this
       variable instead of ``HIP_VISIBLE_DEVICES``.
     - `ROCm environment variables <https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html>`__,
       `GPU isolation techniques <https://rocm.docs.amd.com/en/latest/reference/system-optimization/gpu-isolation.html>`__
   * - ``MIGRAPHX_MLIR_USE_SPECIFIC_OPS``
     - Forces the listed operators through rocMLIR. For example, ``attention,convolution,dot,fused``. Don't use spaces
       in the list. Prefix an operator with ``~`` to disable it.
     - `MIGraphX environment variables <https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/reference/MIGraphX-dev-env-vars.html>`__,
       `Tune model performance <https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/how-to/model-performance-tuning.html>`__
   * - ``ORT_MIGRAPHX_MODEL_CACHE_PATH``
     - Directory where compiled MIGraphX ``.mxr`` files are saved, so that later server starts skip recompilation.
     - `Plugin execution provider environment variables <https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables>`__
   * - ``ORT_MIGRAPHX_HIP_GRAPH_ENABLE``
     - Enables HIP graph capture and replay for the compiled MIGraphX model. Set to ``1`` to enable or ``0`` to disable.
     - `Plugin execution provider environment variables <https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables>`__
   * - ``ORT_MIGRAPHX_COALESCE_IO``
     - Packs all host inputs into one host-to-device copy on the pinned memory path. Requires
       ``ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1``; otherwise, the setting is ignored.
     - `Plugin execution provider environment variables <https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables>`__
   * - ``ORT_MIGRAPHX_COMPILE_BATCHES``
     - Comma-separated list of batch sizes to precompile. For example, ``"1,2,4,8,16,32,64,128"``. Fewer batch sizes
       result in a faster first compilation.
     - `Plugin execution provider environment variables <https://github.com/onnxruntime/onnxruntime-ep-amdgpu/blob/main/docs/MIGraphX-ExecutionProvider.md#environment-variables>`__

Model cache behavior
====================================================================

MIGraphX compiles each ONNX model for the target GPU the first time Triton Inference Server loads it. When you set
``ORT_MIGRAPHX_MODEL_CACHE_PATH``, MIGraphX saves the compiled models as ``.mxr`` files in that directory and
reuses them on later server starts.

Keep the following in mind when you use the model cache:

- **Persist the cache:** Mount the cache directory from the host, as shown in the previous ``docker run`` command.
  Otherwise, the cache is lost when the container is removed and every start recompiles the models.
- **Change in MLIR operators:** If you change ``MIGRAPHX_MLIR_USE_SPECIFIC_OPS``, delete the ``*.mxr`` files in the
  cache directory. Otherwise, MIGraphX reuses the graphs that were compiled with the previous setting.
- **Explicit model control:** If you use ``--model-control-mode=explicit``, keep the cache directory outside the
  model repository tree.

Model configuration
====================================================================

The model configuration (``config.pbtxt``) selects the MIGraphX execution provider for a model. Specify the
``migraphx`` name in ``gpu_execution_accelerator``, as shown in
:ref:`run-a-triton-inference-server-example`.

.. code-block:: text

   optimization {
       execution_accelerators {
           gpu_execution_accelerator {
               name: "migraphx"
           }
       }
   }

Model configuration settings and environment variables are independent. The model configuration chooses the execution
provider and its parameters for each model, and the environment variables configure the MIGraphX execution provider for
the whole server. You can combine them in the same deployment. For example, a model configuration that also sets
``cuda { graphs: true }`` can run with ``ORT_MIGRAPHX_HIP_GRAPH_ENABLE=1`` set in the environment.

If a model configuration doesn't specify an execution accelerator, ONNX Runtime uses the default CPU execution
provider.
