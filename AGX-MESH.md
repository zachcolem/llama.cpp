# AGX Mesh changes to llama.cpp

Part of [**agx-mesh**](https://github.com/zachcolem/agx-mesh), which runs one language model across several Macs on Linux.

This branch starts at upstream llama.cpp commit `e922afc6eaafefa3aafe1ef5a806643171b46841`. The fork adds experimental tensor-split inference changes, optional TCP pipelining for queued tensor reads, a fix that makes the rank-zero bootstrap listener use the RPC server's bind address, and a Qwen4 MTP catch-up optimization. See the [upstream RPC guide](tools/rpc/README.md) for the existing server options and device setup.

When the Qwen4 MTP draft context requests masked hidden states and zero output rows during catch-up, its graph keeps the KV cache and index updates and skips layers whose outputs are unused. The optimization is compiled into this build and requires no `kv.so` preload.

## Build for Apple Silicon Linux

Use this fork alongside `agx-mesh` and `boltlink`.
From the `agx-mesh` checkout, run `./build.sh verify` and then
`JOBS=2 ./build.sh all g13s`. This builds the coordinator, workers and
loadable backend against the same ggml headers. The upstream binaries
lack the fork's scheduler and RPC changes. Start with the hardware guide
in `agx-mesh` before starting a worker.

## Build a CPU configuration on macOS

Build both the client and the worker from this revision. Install CMake and a C/C++ toolchain first.

```sh
cmake -S . -B build/agx-mesh -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON \
  -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF -DGGML_METAL=OFF
cmake --build build/agx-mesh --parallel 4 --target ggml-rpc-server llama-cli llama-bench
```

## Try RPC locally

Run the worker in one terminal and list its devices from another.

```sh
build/agx-mesh/bin/ggml-rpc-server --host 127.0.0.1 --port 50052
```

```sh
build/agx-mesh/bin/llama-cli --rpc 127.0.0.1:50052 --list-devices
```

To run inference, pass a local model with `-m model.gguf` and choose devices and layer offload for that model. Run `llama-cli --help` for the available inference options. Use RPC only on loopback or an isolated, trusted network.

The experimental client switches are environment variables. Set `GGML_RPC_PIPELINE_GETS=1` to send consecutive queued TCP reads together and collect replies in order. Set `GGML_RPC_COALESCE=1` to batch queued commands that do not expect replies. Start with the defaults to establish a baseline before comparing either switch. The CPU build and loopback commands exercise setup. Accelerator and multi-host workloads need their own validation.
