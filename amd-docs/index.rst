.. meta::
  :description: Triton Inference Server documentation
  :keywords: Triton Inference Server, ROCm, documentation, deep learning, framework, GPU

.. _triton-inference-server-documentation-index:

********************************************************************
Triton Inference Server on ROCm documentation
********************************************************************

Use Triton Inference Server on ROCm to serve large language models, computer vision models,
recommender systems, and custom pipelines, all from a single platform.

Triton Inference Server is a high-performance model server for machine learning inference.
It supports a wide range of model types and deep learning frameworks, including
Pytorch, Tensorflow, ONNX runtime, and Python. Triton Inference
Server handles concurrent model execution, dynamic batching, model ensembles, and streaming
inference, maximizing throughput and GPU/CPU utilization for production deployments at scale.

Triton Inference Server on ROCm is optimized by the AMD ROCm software stack for high performance on
AMD Instinct GPUs. It integrates ROCm-aware runtime libraries and optimized kernel backends,
delivering efficient inference across all supported model types and frameworks on AMD hardware.

.. note::

  The ROCm port of Triton Inference Server is under active development, and some features are not yet available.
  For the most up-to-date feature support, refer to the ``README`` in the
  `https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0 <https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0>`__ repository.

Triton Inference Server is part of the `AMD LLM Extension toolkit
<https://rocm.docs.amd.com/projects/llmextension/en/docs-26.11/>`__.

The Triton Inference Server public repository is located at `https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0 <https://github.com/AMD-Ecosystem/triton-inference-server-server/tree/release/r26.10.amd0>`__.

.. grid:: 2
  :gutter: 3

  .. grid-item-card:: Install

    * :doc:`Install Triton Inference Server <install/triton-inference-server-install>`

  .. grid-item-card:: Examples

    * :doc:`Run a Triton Inference Server example <examples/triton-inference-server-examples>`

  .. grid-item-card:: Reference

    * :doc:`MIGraphX configuration reference <reference/triton-inference-server-migraphx-config>`

To contribute to the documentation, refer to
`Contributing to Triton Inference Server <https://github.com/AMD-Ecosystem/triton-inference-server-server/blob/main/CONTRIBUTING.md>`__.

You can find licensing information on the :doc:`Licensing <about/license>` page.
