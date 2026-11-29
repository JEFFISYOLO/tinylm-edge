# Literature review notes

Collected 2026-11-29 with web search and an automated page reader. **Read each paper
yourself before citing it.** "Not stated" means the pages read did not say.

## Closest work

| Work | Hardware / link | Model | How it is split | Reported result | How this project differs |
|---|---|---|---|---|---|
| CATS, Gräfe et al., arXiv:2605.15694 (preprint, 2026) | Up to 16 nRF52840; BLE physical layer, two-hop mesh | Transformers for time series / vision | Attention heads and feature columns | Latency against one central device 0.54x to 2.51x depending on case | Autoregressive language model; layer and output-row split; PSRAM/flash memory. **Paper only partly read** |
| Bochem et al., arXiv:2412.04372 (accepted DATE 2025 per comment) | 8 MCUs; chip-to-chip links | TinyLlama-42M, MobileBERT | Weights partitioned, kept on chip | 26.1x super-linear speed-up for TinyLlama on 8 chips against 1 | **Same memory mechanism as ours, shown earlier.** Ours: off-the-shelf boards over Wi-Fi radio |
| wladimiravila/esp32s3-distributed-ai (GitHub, not peer reviewed) | 3 ESP32-S3 N16R8; ESP-NOW | 56M stored parameters (1.5M core), per-layer embeddings, 4-bit | Roles per board | Perplexity 358 (4-bit); latency only estimated; tokens/s not stated | **Closest build.** Ours reports measured speed against one board and checks outputs match |
| Jenhani et al., arXiv:2507.16594 | 2 ESP32-S3; UDP, TCP, ESP-NOW, BLE | MobileNetV2 (v2 adds ResNet50) | One split point | ESP-NOW round trip about 3.6 s | Not a language model, not autoregressive |
| slvDev/esp32-ai (GitHub) | 1 ESP32-S3 | 28.9M parameters, mostly a table in flash, 4-bit | Memory tiers on one chip | 9.88 tokens/s | **Faster and larger than our setup on one board**, using a different architecture |
| DaveBben/esp32-llm (GitHub) | 1 ESP32-S3 (2 MB PSRAM) | stories260K | None | 19.13 tokens/s | Single board |
| Lu et al., arXiv:2605.09357 (WoWMoM 2026 per page) | Up to 8 MCUs | MobileNetV2 | Kernel and neuron level | Lower peak RAM per MCU | CNN, not autoregressive |
| EdgeShard, arXiv:2405.14371 | Edge devices and cloud | Llama 2 family | Layer shards by dynamic programming | Up to 50% lower latency, 2x throughput | Far larger devices |
| MDI-LLM, arXiv:2505.18164 | Low-power edge devices | LLMs | Pipeline parallel | Throughput rises with devices | Not microcontrollers as far as stated |

## Background

TinyStories (arXiv:2305.07759), llama2.c (GitHub), integer quantisation
(arXiv:1712.05877), MCUNet (arXiv:2007.10319), TensorFlow Lite Micro
(arXiv:2010.08678), Petals (arXiv:2209.01188), Transformer (arXiv:1706.03762),
RoPE (arXiv:2104.09864), GLU variants (arXiv:2002.05202), RMSNorm (arXiv:1910.07467).

## Gap statement

Do **not** claim to be first to split a Transformer, or a language model, across
microcontrollers. Defensible wording:

> Among the works reviewed, we found none reporting measured autoregressive
> throughput for a language model split over a wireless link between
> microcontrollers, compared with one microcontroller using both PSRAM and flash,
> together with a check that split and unsplit outputs are identical.

## Still to do

- Read CATS and Bochem et al. in full; they most affect the novelty claim.
- SwarmInfer (IEEE Xplore 11640856) could not be opened, so it is **not cited**.
  It was reported by search as splitting a CNN across ESP32-S3 boards over ESP-NOW.
- Search IEEE Xplore, ACM Digital Library and Google Scholar through your university.
- The rubric work is usually stronger with 15 to 20 cited sources.
- Check whether the GLU paper's SwiGLU naming needs the full text.
