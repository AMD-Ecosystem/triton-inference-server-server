.. meta::
  :description: What is Triton Inference Server?
  :keywords: Triton Inference Server, documentation, deep learning, framework, GPU, AMD, ROCm, overview, introduction

.. _what-is-triton-inference-server:

********************************************************************
What is Triton Inference Server?
********************************************************************

Triton Inference Server is a high-performance model server for general machine learning inference.
It supports a wide range of model types and deep learning frameworks, handles concurrent model
execution and dynamic batching, and maximizes GPU/CPU utilization for production deployments.
Triton Inference Server on ROCm integrates AMD ROCm libraries and optimized kernel backends,
delivering efficient inference across all supported model types and frameworks on AMD Instinct GPUs.

Features and use cases
====================================================================

.. note::

  The ROCm port of Triton Inference Server is under active development, and some features are not yet available.
  For the most up-to-date feature support, refer to the ``README`` in the
  `https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0 <https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0>`__ repository.

Triton Inference Server provides the following key features:

- **Multi-Framework Backends:** Serve models from multiple frameworks using multiple backends,
  including ROCm-enabled backends on AMD Instinct GPUs, with CPU and GPU execution.

- **Dynamic and Sequence Batching:** Automatically batch individual requests to
  improve throughput while meeting latency targets, with sequence batching for
  stateful models such as conversational agents.

- **Concurrent Model Execution and Instances:** Run multiple model instances per
  device to saturate hardware, isolate tenants, and tune latency/throughput trade-offs.

- **Model Repository and Versioning:** Manage models stored on local filesystems or
  object storage (for example, S3, GCS, and Azure Blob), with hot reload, versioning, and a
  model control API for lifecycle management.

- **Ensembles and Pipelines:** Compose end-to-end inference graphs for pre/post-processing
  and multi-stage workflows using ensemble models with DAG-style scheduling.

- **Standard Serving Protocols:** Expose HTTP/REST and gRPC endpoints for online
  inference, with support for streaming and shared-memory IPC for lower overhead.

- **Observability and Tooling:** Export Prometheus metrics, traces, and logs; use
  perf analyzer to size instances, tune batching, and validate SLAs.

- **Cloud-Native Deployment:** Ship as Docker images with Helm charts and Kubernetes
  integrations, supporting autoscaling, canary rollouts, and
  multi-tenant isolation.

- **Extensibility with Python/Custom Backends:** Implement custom backends and
  Python-based logic to integrate specialized runtimes, tokenizers, or business
  rules alongside framework-native backends.

Triton Inference Server is commonly used in the following scenarios:

- **Real-Time LLM and Generative AI Serving:** Host chat, summarization, and
  code-completion services with dynamic batching and concurrent instances to
  balance latency and throughput.

- **Computer Vision and Multimodal Inference:** Serve image, video, and audio
  models with pre/post-processing pipelines as ensembles.

- **Recommendation Systems:** Deploy recommendation and ranking models with
  dynamic batching and ensemble pipelines for real-time personalization.

- **Batch and Offline Scoring:** Run large-scale, cost-efficient batch inference
  jobs integrated with data pipelines and object storage.

- **A/B Testing and Canary Deployments:** Safely roll out new model versions and
  compare performance under production traffic.

- **Multi-Tenant Model Hosting:** Consolidate diverse models and frameworks on a
  shared cluster with per-model resource controls.

- **Edge-to-Cloud Deployments:** Use lightweight containers and standardized
  protocols to deploy consistently across environments.

- **RAG and Workflow Orchestration:** Chain retrieval, ranking, and generation
  steps via ensembles or Python backends for end-to-end applications.

Why Triton Inference Server?
====================================================================

Triton Inference Server is well suited for production ML/AI serving for the following reasons:

- **Unified serving stack across frameworks:** Serve models from any supported
  backend on AMD Instinct GPUs through a single serving platform, without
  bespoke per-framework services.

- **High utilization with batching and concurrency:** Dynamic batching, sequence
  batching, and concurrent instances help meet strict SLAs while maximizing GPU use.

- **ROCm performance and flexibility:** Leverage HIP-accelerated
  kernels on AMD Instinct MI300X, MI325X, MI350X, and MI355X GPUs, with portable deployment from on-prem to cloud.

- **Enterprise-ready operations:** Cloud-native packaging, rich telemetry, and model
  lifecycle management streamline production deployments at scale.

.. _triton-inference-server-backends:

Supported backends and limitations
====================================================================

Triton Inference Server on ROCm supports the following backends. The :ref:`prebuilt all-in-one Docker image
<using-docker-with-triton-inference-server-pre-installed>` supports the AMD Instinct MI300X,
MI325X, MI350X, and MI355X GPUs.

.. list-table::
   :header-rows: 1
   :widths: 18 14 18 50

   * - Backend
     - Supported
     - In the all-in-one image
     - Notes
   * - ONNX Runtime
     - Yes
     - Yes
     - Runs on AMD Instinct GPUs using the MIGraphX execution provider. If a model configuration doesn't set
       ``gpu_execution_accelerator``, ONNX Runtime uses the default CPU execution provider. For configuration details,
       see :ref:`triton-inference-server-migraphx-configuration`.
   * - Python
     - Yes
     - Yes
     - Runs Python-based model logic and custom backends.
   * - PyTorch
     - Yes
     - Yes
     - Uses PyTorch 2.14.0.
   * - TensorFlow
     - Yes
     - Yes
     - Based on the Triton Inference Server r25.07 TensorFlow backend, which is the latest upstream release.
       To build the backend from source, see :ref:`build-triton-inference-server-rocm-docker-image`.
   * - vLLM
     - No
     - No
     - Not supported in this release. It is not included in the all-in-one image because of PyTorch version
       dependency conflicts.

The following limitations apply to this release:

- **vLLM backend:** Not supported in this release, and not included in the all-in-one image.
- **MIGraphX settings:** The ``ORT_MIGRAPHX_*`` and ``MIGRAPHX_*`` environment variables apply only to ONNX Runtime
  models that use the MIGraphX execution provider. They don't apply to PyTorch or TensorFlow models.
- **Operating system:** ROCm builds of Triton Inference Server target Debian 12 only.
- **GPU architectures:** The prebuilt image includes code objects for ``gfx942`` (MI300X, MI325X) and
  ``gfx950`` (MI350X, MI355X) only.
