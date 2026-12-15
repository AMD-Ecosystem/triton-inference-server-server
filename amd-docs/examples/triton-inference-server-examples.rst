.. meta::
  :description: Triton Inference Server examples
  :keywords: Triton Inference Server, programming, ROCm, example, sample, tutorial, MI300X, MI325X, MI350X, MI355X, ONNX Runtime, MIGraphX, perf_analyzer

.. _run-a-triton-inference-server-example:

********************************************************************
Run a Triton Inference Server example
********************************************************************

This example shows how to deploy and run a simple ONNX model using the Triton Inference Server ONNX Runtime backend with the MIGraphX execution provider on AMD Instinct MI300X, MI325X, MI350X, or MI355X GPUs.

1. Prepare a Triton model repository with a simple ONNX model.

   Create a dummy two-layer MLP ONNX model and a Triton model repository layout that uses the ONNX Runtime backend with the MIGraphX execution provider.

   .. code-block:: bash

      # Create the model repository directory
      mkdir -p $PWD/model_repository/dummy_migraphx_onnx/0

      # Write the Triton model configuration
      cat > $PWD/model_repository/dummy_migraphx_onnx/config.pbtxt << 'EOF'
      name: "dummy_migraphx_onnx"
      backend: "onnxruntime"
      max_batch_size: 64

      dynamic_batching {
          max_queue_delay_microseconds: 300
          preserve_ordering: true
      }

      optimization {
          cuda {
              graphs: true
          }
          input_pinned_memory {
              enable: true
          }
          execution_accelerators {
              gpu_execution_accelerator {
                  name: "migraphx"
                  parameters: {
                      key: "migraphx_max_dynamic_batch"
                      value: "64"
                  }
              }
          }
      }

      input: [
          { name: "input", data_type: TYPE_FP32, dims: [8] }
      ]
      output: [
          { name: "output", data_type: TYPE_FP32, dims: [4] }
      ]

      instance_group [
          { kind: KIND_GPU, count: 2, gpus: [0] }
      ]
      EOF

   Save the following Python script to generate a dummy two-layer MLP ONNX model (input dimension 8, hidden dimension 16, output dimension 4) with dynamic batching support.

   .. code-block:: python

      # save as create_dummy_onnx.py under your current working directory (run with: python create_dummy_onnx.py)
      import os
      import numpy as np
      import onnx
      from onnx import helper, TensorProto

      INPUT_SIZE = 8
      HIDDEN_SIZE = 16
      OUTPUT_SIZE = 4

      MODEL_DIR = os.path.join(os.getcwd(), "model_repository", "dummy_migraphx_onnx", "0")
      MODEL_PATH = os.path.join(MODEL_DIR, "model.onnx")
      os.makedirs(MODEL_DIR, exist_ok=True)

      x = helper.make_tensor_value_info("input", TensorProto.FLOAT, ["batch", INPUT_SIZE])
      y = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", OUTPUT_SIZE])

      np.random.seed(42)
      W1 = np.random.randn(INPUT_SIZE, HIDDEN_SIZE).astype(np.float32) * 0.1
      b1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
      W2 = np.random.randn(HIDDEN_SIZE, OUTPUT_SIZE).astype(np.float32) * 0.1
      b2 = np.zeros(OUTPUT_SIZE, dtype=np.float32)

      w1 = helper.make_tensor("W1", TensorProto.FLOAT, [INPUT_SIZE, HIDDEN_SIZE], W1.flatten().tolist())
      b1_t = helper.make_tensor("b1", TensorProto.FLOAT, [HIDDEN_SIZE], b1.tolist())
      w2 = helper.make_tensor("W2", TensorProto.FLOAT, [HIDDEN_SIZE, OUTPUT_SIZE], W2.flatten().tolist())
      b2_t = helper.make_tensor("b2", TensorProto.FLOAT, [OUTPUT_SIZE], b2.tolist())

      nodes = [
          helper.make_node("MatMul", ["input", "W1"], ["h1"], name="matmul1"),
          helper.make_node("Add", ["h1", "b1"], ["h1b"], name="add1"),
          helper.make_node("Relu", ["h1b"], ["h1r"], name="relu1"),
          helper.make_node("MatMul", ["h1r", "W2"], ["h2"], name="matmul2"),
          helper.make_node("Add", ["h2", "b2"], ["output"], name="add2"),
      ]

      graph = helper.make_graph(
          nodes, "dummy_mlp", [x], [y],
          initializer=[w1, b1_t, w2, b2_t],
      )
      model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
      model.ir_version = 9
      onnx.checker.check_model(model)
      onnx.save(model, MODEL_PATH)
      print(f"Saved: {MODEL_PATH}")
      print(f"Input shape: [batch, {INPUT_SIZE}], Output shape: [batch, {OUTPUT_SIZE}]")

   .. code-block:: bash

      # Generate the ONNX model file in the model repository
      python create_dummy_onnx.py
      ls -R $PWD/model_repository/

2. Start Triton Inference Server (ROCm-enabled) with your model repository.

   Use a ROCm-enabled Triton container and pass through the AMD GPU devices. The example below uses the Triton Inference Server 26.10 image, which is built on ROCm 10.2.0 and Debian 12.

   .. code-block:: bash

      # Pull the ROCm-enabled Triton Server image
      docker pull rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12

      # Create a host directory for MIGraphX compilation cache
      mkdir -p $PWD/migraphx_cache

      # Launch Triton Server, mapping your model repository and MIGraphX cache
      docker run --rm -it --net=host \
        --name tritonserver_container \
        --device=/dev/kfd --device=/dev/dri \
        --group-add video \
        --ipc=host \
        -e ORT_MIGRAPHX_MODEL_CACHE_PATH=/migraphx_cache \
        -e ORT_MIGRAPHX_CACHE_PATH=/migraphx_cache \
        -v $PWD/model_repository:/models \
        -v $PWD/migraphx_cache:/migraphx_cache \
        rocm/tritoninferenceserver:tritoninferenceserver-26.10.amd0_rocm10.2_debian12_py3.12 \
        tritonserver --model-repository=/models --exit-on-error=false

   Keep this terminal running. You should see Triton load the ``dummy_migraphx_onnx`` model and report that the model is ready.

   For the MIGraphX environment variables and model cache behavior, see :ref:`triton-inference-server-migraphx-configuration`.

3. Send a client request to the model. In a new terminal, run the following command to start a Python client
   inside the ``tritonserver_container`` container. The script checks that the ``dummy_migraphx_onnx`` model is ready,
   sends it one request with random input data, and prints the model output.

   .. code-block:: bash

      docker exec -i tritonserver_container python3 - <<'EOF'
      import numpy as np
      import tritonclient.http as httpclient
      client = httpclient.InferenceServerClient("localhost:8000")
      if not client.is_model_ready("dummy_migraphx_onnx"):
          raise SystemExit("model is not ready")
      x = np.random.rand(1, 8).astype(np.float32)
      inp = httpclient.InferInput("input", x.shape, "FP32")
      inp.set_data_from_numpy(x)
      print(client.infer("dummy_migraphx_onnx", [inp]).as_numpy("output"))
      EOF

   The output is similar to the following. The values differ on each run because the input is random.

   .. code-block:: text

      [[-0.0017589  -0.00903294 -0.04954451  0.00788845]]

   You can also use the ``perf_analyzer`` tool to send client requests for end-to-end benchmark tests. For
   installation instructions, see
   `perf_analyzer/docs/install.md <https://github.com/triton-inference-server/perf_analyzer/blob/main/docs/install.md>`__
   in the ``triton-inference-server/perf_analyzer`` repository.

4. Run ``perf_analyzer`` from the host. Alternatively, to benchmark the model without installing ``perf_analyzer`` on
   the host, run the following command in a new terminal. The command starts a temporary ``ubuntu:24.04`` container on the host
   network, installs the ``perf-analyzer`` package in a Python virtual environment, and then benchmarks the
   ``dummy_migraphx_onnx`` model at batch size 16 with concurrency levels 1 and 8.

   .. code-block:: bash

      docker run --rm -i --net=host ubuntu:24.04 bash -s <<'EOF'
      set -euo pipefail
      export DEBIAN_FRONTEND=noninteractive
      apt-get update -qq
      apt-get install -y -qq python3-venv libssl3 zlib1g
      python3 -m venv /v
      /v/bin/pip -q install perf-analyzer
      /v/bin/perf_analyzer -m dummy_migraphx_onnx -u localhost:8000 \
          -b 16 --concurrency-range 1:8:7 --measurement-interval 3000
      EOF

   The output is similar to the following. The throughput and latency values vary depending on your system.

   .. code-block:: text

      *** Measurement Settings ***
        Batch size: 16
        Service Kind: TRITON
        Using "time_windows" mode for stabilization
        Stabilizing using average latency and throughput
        Measurement window: 3000 msec
        Latency limit: 0 msec
        Concurrency limit: 8 concurrent requests
        Using synchronous calls for inference

      Request concurrency: 1
        Client:
          Request count: 18747
          Throughput: 27751.2 infer/sec
          Avg latency: 575 usec (standard deviation 29 usec)
          p50 latency: 569 usec
          p90 latency: 612 usec
          p95 latency: 625 usec
          p99 latency: 645 usec
          Avg HTTP time: 574 usec (send/recv 19 usec + response wait 555 usec)
        Server:
          Inference count: 299952
          Execution count: 18747
          Successful request count: 18747
          Avg request latency: 497 usec (overhead 17 usec + queue 371 usec + compute input 24 usec + compute infer 79 usec + compute output 5 usec)
      Request concurrency: 8
        Client:
          Request count: 322483
          Throughput: 471294 infer/sec
          Avg latency: 269 usec (standard deviation 36 usec)
          p50 latency: 259 usec
          p90 latency: 305 usec
          p95 latency: 325 usec
          p99 latency: 372 usec
          Avg HTTP time: 268 usec (send/recv 32 usec + response wait 236 usec)
        Server:
          Inference count: 5159792
          Execution count: 80626
          Successful request count: 322489
          Avg request latency: 159 usec (overhead 29 usec + queue 47 usec + compute input 22 usec + compute infer 54 usec + compute output 5 usec)
      Inferences/Second vs. Client Average Batch Latency
      Concurrency: 1, throughput: 27751.2 infer/sec, latency 575 usec
      Concurrency: 8, throughput: 471294 infer/sec, latency 269 usec
