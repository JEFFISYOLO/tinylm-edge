# Distributed autoregressive inference of TinyML language models on ESP32-S3

Splits a small Transformer language model across two ESP32-S3 boards over ESP-NOW,
dividing both the layers and the rows of the output projection.

**Slides:** [Split_TinyML_Inference.pdf](slides/Split_TinyML_Inference.pdf)

## Main result

`stories15M` (int8, 15.2 million weight bytes), median of three runs:

| Setup | float32 KV cache | bfloat16 KV cache |
|---|---|---|
| One board (PSRAM + flash) | 1.92 tokens/s | 2.08 tokens/s |
| Two boards, 3+3 layers, 16000+16000 output rows | 3.88 tokens/s (2.02x) | 4.24 tokens/s (2.04x) |

Split and single-board outputs were identical for the same cache format.
A model that fits easily on one board (`stories260K`) ran **8-11% slower** when split.

### Known limitations

- One pair of boards, placed close together; distance and energy not measured.
- Few prompts; greedy decoding only.
- The C++ engine matches the NumPy reference on 95.9-96.8% of predicted tokens in
  long `stories15M` runs, **below the 99% mark** set in `python/compare.py`. The
  first difference traced was a rounding tie. See `results/repeat_python_check.txt`.
- A lost message costs up to the fixed 2 s resend timeout.
- A board failing during a story stops generation.

## Hardware

- 2 x ESP32-S3 N16R8 (16 MB flash, 8 MB octal PSRAM)
- 2 x USB data cables, connected to the ports labelled **USB**. No other wiring.

## Layout

| Path | Contents |
|---|---|
| `firmware/engine/lib/tinylm/` | Portable int8 inference engine |
| `firmware/split/` | Two-board pipeline, protocol and demo firmware |
| `firmware/engine/` | Single-board engine check |
| `firmware/membench/`, `firmware/linkbench/` | Memory and ESP-NOW benchmarks |
| `python/` | NumPy reference, model export, analysis and demo |
| `tests/` | PC tests |
| `results/` | Logs behind the reported numbers |
| `report/` | Paper source and literature notes |
| `slides/` | Presentation as PDF and standalone HTML |

## Setup

Needs Linux, Python 3 with `numpy` and `pyserial`, `g++`, `curl` and
[PlatformIO](https://platformio.org/). Run everything from the repository root.

```sh
python3 -m pip install numpy pyserial platformio   # use a virtual environment

mkdir -p downloads/hf && cd downloads/hf
H=https://huggingface.co/karpathy/tinyllamas/resolve/main
curl -LO $H/stories260K/stories260K.bin
curl -LO $H/stories260K/tok512.bin
curl -LO $H/stories15M.bin
curl -LO https://raw.githubusercontent.com/karpathy/llama2.c/master/tokenizer.bin
curl -LO https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
cd ../..
```

## PC tests

These also export the models to `build/`, which the firmware builds need.

```sh
tests/run_tests.sh stories260K tok512.bin
tests/run_tests.sh stories15M tokenizer.bin 200 2   # Python comparison reports FAIL, see above
python3 -I python/evaluate.py                       # perplexity: float32, int8, bf16 cache
```

## Two boards

Find the ports with `ls /dev/serial/by-id/`. Set `A` (coordinator) and `B` (worker).

```sh
A=/dev/serial/by-id/...
B=/dev/serial/by-id/...
ESPTOOL=~/.platformio/packages/tool-esptoolpy/esptool.py

# 1. write the model to both boards (about 90 s each)
python3 -I python/flash.py build/stories15M.tlm build/stories15M.len 0xEF0000
for P in $A $B; do
  python3 $ESPTOOL --chip esp32s3 --port $P write_flash \
    0x110000 build/stories15M.tlm 0xfff000 build/stories15M.len
done

# 2. firmware
cd firmware/split
MODEL=stories15M pio run -e worker -t upload --upload-port $B
MODEL=stories15M pio run -e coordinator -t upload --upload-port $A   # benchmark
cd ../..

# 3. record one full experiment (about an hour) and summarise it
python3 scripts/capture_serial.py $A results/my_run.log 10800
python3 -I python/analyze.py results/my_run.log
```

If `esptool.py` reports a missing module, run it with PlatformIO's Python.
Start recording right after the upload: only a block that begins with `===` is
saved to the output file (all lines go to `.raw`).

## Live demo

```sh
cd firmware/split && MODEL=stories15M pio run -e demo -t upload --upload-port $A && cd ../..
python3 -I python/demo.py $A
```

Type `/both`, then the start of a story, to compare one board with two.

## Benchmarks

```sh
cd firmware/membench && pio run -t upload --upload-port $A && cd ../..
python3 scripts/capture_serial.py $A results/membench.txt

cd firmware/linkbench
pio run -e echo -t upload --upload-port $B
pio run -e pinger -t upload --upload-port $A && cd ../..
python3 scripts/capture_serial.py $A results/linkbench.txt
```

## Result files

| File | Contents |
|---|---|
| `membench_simd_s3_*.txt` | Memory and SIMD rates |
| `linkbench_near.txt` | ESP-NOW latency and loss |
| `pc_float_int8_bf16.txt` | Perplexity |
| `split_s3_stories260K.log` | Small model splits |
| `split_s3_stories15M.log` | First large-model run, nine configurations |
| `repeat_s3_stories15M.log`, `repeat_summary.txt` | Three repeats |

Earlier runs used a prompt list in which two prompts produced the same sequence.

## Credits

Models and file format: [llama2.c](https://github.com/karpathy/llama2.c) by Andrej
Karpathy. Data: [TinyStories](https://arxiv.org/abs/2305.07759). Model files are
downloaded, not stored in this repository.
