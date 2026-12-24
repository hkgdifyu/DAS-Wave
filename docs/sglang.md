# Offline inference with SGLang

Only this optional backend needs [LoopSpec](https://github.com/kaist-flexml-lab/loopspec). It uses LoopSpec's `sglang_recurrent` runtime for model registration and execution. [DAS-Wave](../das_wave/decoder.py) controls drafting, verification and token selection.

Run one process per GPU. The adapter uses a dedicated SGLang ModelRunner with batch size 1, BF16 and Triton attention. It clears the request and KV pools between requests. Do not attach it to a live server.

## Prepare the environment

Start in the repository root on Linux x86-64. The following setup uses Python 3.12 and CUDA 12.8. Use a separate environment because the [SGLang dependencies](../sglang_backend/requirements.txt) differ from the default PyTorch setup. Run directly from the repository without installing the root package in this environment.

```bash
python3.12 -m venv .venv-sg
source .venv-sg/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r sglang_backend/requirements.txt
python -m pip check
```

The [PyTorch wheels](https://pytorch.org/get-started/previous-versions/) above use CUDA 12.8. The Linux `sglang-kernel` wheel also links against CUDA 13 runtime libraries. The requirements file installs these in the virtual environment. The exports below make them visible without changing the system toolkit.

## Set up LoopSpec

Install Git, GNU patch and tar. Run the next three commands once. The [setup script](../sglang_backend/prepare.py) exports `sglang_recurrent` from the specified commit to a new directory and adds DAS-Wave support there. The original checkout stays unchanged.

```bash
git clone https://github.com/kaist-flexml-lab/loopspec.git vendor/loopspec
git -C vendor/loopspec checkout --detach f32fcb6e23b281fe526a99b43bab1f31f4f0fb82
python sglang_backend/prepare.py vendor/loopspec .runtime/das
```

In each new shell, activate the SGLang environment and set the variables below. Choose a free port for each process.

```bash
source .venv-sg/bin/activate
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
CU13_LIB="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13/lib"
export LD_LIBRARY_PATH="$CU13_LIB:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
command -v ninja && command -v nvcc && command -v g++
export PYTHONPATH="$PWD/.runtime/das:$PWD"
export USE_TF=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export LOOPSPEC_DISABLE_TINYGEMM=1 FLASHINFER_USE_CUDA_NORM=1
export CUDA_VISIBLE_DEVICES=0 DAS_PORT=30608
python -c 'import torch, sgl_kernel, sglang_recurrent; print(torch.__version__)'
```

## Run GSM8K

Use the [TinyLlama checkpoint](../README.md) and the [GSM8K test file](protocol.md#gsm8k-data), or set the paths below to your own local copies. Review the checkpoint's custom Python code before loading. The first launch can take longer while CUDA kernels compile.

```bash
export MODEL="$PWD/checkpoints/Recurrent-TinyLlama-3T-r32"
export GSM="$PWD/data/gsm8k/main/test-00000-of-00001.parquet"
python -m benchmarks.run --backend sglang --model raven-tinyllama \
  --checkpoint "$MODEL" --data "$GSM" --limit 1 --repeat 1 --output native-quick.jsonl
python -m benchmarks.report --partial native-quick.jsonl
```

For the [paper settings](protocol.md), run the 40 sampled questions three times. Use a new output filename for each experiment. To change models, update both `--model` and `--checkpoint`.

```bash
python -m benchmarks.run --backend sglang --model raven-tinyllama \
  --checkpoint "$MODEL" --data "$GSM" --output native.jsonl
python -m benchmarks.report native.jsonl
```

## How timing works

- `adapter.py` constructs native requests. Full-depth AR uses the native decode graph. Proposal and block verification use EXTEND and the shared target weights.
- `graphs.py` captures and replays fixed-width EXTEND graphs, refreshing the metadata and recurrent inputs on each request. Look at `new_graphs` to identify capture during a measured request.
- The CLI stages one warmup per mode on a separate prompt. Timed calls include pool management, prefill, decoding and conversion of generated IDs to host values. Model loading and tokenization are excluded.
- The defaults use 40 prompts and 3 passes. The two methods alternate order between passes. The original appendix interleaved a larger panel of methods. Compare paired ratios within this backend.
