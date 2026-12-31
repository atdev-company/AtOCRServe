# AtOCRServe

**Our own serving engine, built from scratch: not a vLLM plugin, not a fork, and vLLM is not even installed.** We wrote the GPU kernels, the scheduler and the HTTP server ourselves, for one OCR vision-language model, AtOCR, on one A100. With the original weights it is 2.56× as fast as tuned vLLM.

The model: [weights on Hugging Face](https://huggingface.co/atdev-company/AtOCR) · [INT8 weights](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors) · [code, benchmarks and fine-tuning on GitHub](https://github.com/atdev-company/AtOCR)

**Not on an A100? We optimize for any GPU.** Business inquiries: [atdev@atdev.co.kr](mailto:atdev@atdev.co.kr)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero-dark.png">
    <img src="docs/img/hero.png" width="100%" alt="1,403 pages in 63 seconds, tuned vLLM needs 203. Line chart of pages finished over time, further left is faster: the public AtOCR weights in fast mode finish after 63.3 seconds with INT8 and 69.3 seconds without, vLLM after 203.1 seconds.">
  </picture>
</p>

<sub>The chart: this repository with the public AtOCR weights in `fast` mode (INT8: one run, original weights: mean of two). vLLM ran an earlier checkpoint of the same model at full image size. Fast mode also shrinks images, which would help vLLM too, so the chart shows times. The like-for-like speedup is in the table: every column on the earlier checkpoint, at full image size.</sub>

| | vLLM 0.31, tuned | **Original weights** | **INT8** |
|---|---:|---:|---:|
| Time for 1,403 pages | 203.1 s | **79.5 s** | **70.7 s** |
| Throughput | 6.9 pages/s | **17.7 pages/s** | **19.8 pages/s** |
| Speedup | 1× | **2.56×** | **2.87×** |
| Half of the pages are back after | 128 s | **48 s** | **43 s** |
| olmOCR-Bench score | 78.62 | **78.74** | **78.69** |

The scores differ by less than chance: both 95% intervals include zero.

> **What this repository contains.** The table above was measured on an earlier checkpoint of the same model, like the vLLM line in the chart. With the public [AtOCR](https://huggingface.co/atdev-company/AtOCR) weights, this repository reads the same 1,403 pages in **69.3 s in `fast` mode** (20.2 pages/s, score 79.26) and **77.1 s in `original` mode** (18.2 pages/s, score 79.34), each the mean of two runs. With the [INT8 weights](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors) made for them, `fast` mode takes **63.3 s** (22.2 pages/s, score 79.25). vLLM scores 79.28 with the original weights.

## Highlights

- **The engine does it, not INT8.** vLLM gains nothing from the same INT8 weights: 246.4 s instead of 244.5 s, both timed in one session with the settings we used before its fastest setup was found. With the original weights our engine is already 2.56× as fast.
- **One client or eight, same speed.** One client with 512 requests in flight takes 79.5 s, eight clients with 64 each take 79.2 s.
- **A GPU that hardly waits.** Of those 79.5 seconds, it is idle for about one.
- **Another 2.6× on high-resolution scans** with [fast mode](#fast-mode-another-26-on-high-resolution-scans).
- **Takes real documents.** Pages up to A4 at about 290 dpi are read at full size, the model's own limit. Larger images, A4 at 600 dpi included, are scaled down the way vLLM does it. A bad request gets an error with the reason, and the server keeps running.

## Fast mode: another 2.6× on high-resolution scans

Fast mode adds three steps to the engine. The table compares the two modes of this repository, both with the public AtOCR weights.

1. **Cut the margins.** Blank borders are removed.
2. **Shrink oversized text.** Letters are reduced only as far as the model can still read them. Latin pages are told apart first: Korean and Chinese characters have more strokes and stay larger.
3. **Stop loops and read again.** When the model repeats itself without end, the page is stopped and read again at a slightly different size, at most twice.

| Workload | `original` | **`fast`** |
|---|---:|---:|
| 512 requests at 300 dpi (128 pages, four times) | 131.0 s | **50.7 s** |
| 869 Korean pages, KoOCR-Bench (our own set) | 82.9 s, score 0.828 | **67.0 s**, score 0.828 |
| 1,403 mostly English pages, olmOCR-Bench | 77.1 s, score 79.34 | **69.3 s**, score 79.26 |

The scores are level: on olmOCR-Bench the difference is well within chance (first pair of runs: -0.06, 95% interval -1.17 to +1.05). On the 128 pages at 300 dpi, `fast` scores 85.84 and `original` 86.63, with 93 and 97 failed checks.

## INT8 weights: a little faster still

The [INT8 weights](https://huggingface.co/atdev-company/AtOCR/blob/main/int8/atocr-int8.safetensors) (0.4 GB) are part of the model download. `INT8=1` switches them on, in both modes:

```bash
INT8=1 bash serve.sh fast
```

| `fast` mode, AtOCR | Original weights | **INT8** |
|---|---:|---:|
| Time for 1,403 pages | 69.3 s | **63.3 s** |
| olmOCR-Bench score (two runs each) | 79.26 | 79.25 |
| KoOCR-Bench score, 869 Korean pages | 0.828 | 0.828 |
| Score on 128 pages at 300 dpi | 85.84 | 87.23 |

No difference here is more than chance. In INT8 are the largest matrix products of the vision part, the text part and the decode step. The rest keeps the original weights, so both files are needed. The integers were calibrated on 64 training pages, none of them from a benchmark. The file is made for this engine: vLLM and Transformers do not read it.

## How it got fast

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/img/steps-dark.png">
    <img src="docs/img/steps.png" width="100%" alt="Time for the 1,403 pages, version by version: tuned vLLM 203.1 s, our earlier engine 158.4, rewritten from zero 122.2, new image kernels 97.6, small kernels merged 92.6, eight tokens per guess 86.2, new decoding kernels 81.9, final release 79.5.">
  </picture>
</p>

- **One process, one order of work.** Reading images and writing text share one process and one queue on the GPU.
- **Kernels written for this model.** Vision attention, both attention types of the language model and the final choice of each token are custom code. They compute what the original computes, within bf16 rounding and apart from an 8-bit attention cache (see [Limits](#limits)).
- **Eight tokens at a time.** A small draft model guesses eight tokens and the main model checks them in one pass. Only tokens the main model confirms are kept. On average a step moves a page 5.6 tokens ahead.
- **Endless repetition, checked in bulk.** Some pages make the model repeat the same text until it hits the limit. The engine checks long runs of such text in one pass.

## Run it

You need Linux, an A100 80 GB, Python 3.12, the CUDA toolkit (`nvcc`), `libdeflate` and the [AtOCR weights](https://huggingface.co/atdev-company/AtOCR) (1.7 GB, and 0.4 GB for INT8). They work as they are: no conversion, no retraining.

**1. Install**

```bash
sudo apt install libdeflate0                  # Debian, Ubuntu: reads PNG files
git clone https://github.com/atdev-company/AtOCRServe && cd AtOCRServe
python3.12 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
hf download atdev-company/AtOCR --local-dir models/ocr
```

**2. Start the server** and leave it running:

```bash
bash serve.sh fast                            # or: bash serve.sh original
INT8=1 bash serve.sh fast                     # or this one: INT8 weights, the fastest
```

**3. Read pages**, in a second terminal in the same folder:

```bash
. venv/bin/activate
until curl -sf http://127.0.0.1:8300/health; do sleep 5; done     # prints ok when ready
python read_pages.py page.png                 # prints the text of one page
python read_pages.py scans/ --out texts       # reads a folder of PNG and JPEG files, 512 requests in flight
```

The first start takes about 5 minutes, because it compiles five small kernels. Later starts take 10 to 45 seconds. The other kernels come compiled for the A100. Tested from an empty environment with CUDA 13.0 and g++ 13.3. The installation needs about 10 GB of disk.

| Mode | Pick it when |
|---|---|
| `original` | The image must be read untouched, or the pages are full of formulas. |
| `fast` | Everything else. Scans of mixed resolution gain the most. |
| `INT8=1` with either mode | You want the most speed. The scores are level. |

**Best settings.** `serve.sh` already uses the options of the timed runs, so there is nothing to tune on the server. For full speed:

- **Keep 320 to 512 requests in flight.** Both took the same time (79.2 and 79.3 s). Sending all 1,403 pages at once was slower (83.9 s).
- **Run one server per GPU** and leave the GPU to it. It takes about 47 GiB, about 53 GiB in fast mode.
- **Leave the 256 page slots as they are.** 192 to 384 slots and groups of 4 to 8 pages were no faster (79.8 to 80.8 s). `SLOTS=192` saves about 7 GiB and costs under a second.
- **In `original` mode, send pages about 1,800 pixels on the long side** (A4 at about 155 dpi). On 128 test pages, 300 dpi took longer and was not more accurate.

Port, GPU, slots and model folder are set in [`config.env`](config.env) or in the environment. After changing the port, give the client the new address: `python read_pages.py page.png --url http://127.0.0.1:PORT`.

### Call it from your own code

The endpoint is `POST /v1/chat/completions` in OpenAI format: one base64 image plus the text of [`prompt.txt`](prompt.txt). The model was trained on that prompt, so send it unchanged. For a JPEG write `image/jpeg` instead of `image/png`.

```python
import base64, json, urllib.request

image = base64.b64encode(open("page.png", "rb").read()).decode()
body = {"model": "m", "temperature": 0, "max_tokens": 4096, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
    {"type": "text", "text": open("prompt.txt").read()}]}]}
request = urllib.request.Request("http://127.0.0.1:8300/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(request))["choices"][0]["message"]["content"])
```

## How it was measured

- **Benchmark.** olmOCR-Bench, 1,403 pages, up to 4,096 tokens per page, greedy decoding, 512 requests in flight. The clock runs from the first request to the last answer and includes sending and decoding the images.
- **Our engine.** Timed on an otherwise empty GPU. Repeats on the same day took 79.3 to 79.8 s with the earlier checkpoint. With AtOCR, two runs each took 69.2 and 69.4 s in `fast` mode and 76.8 and 77.4 s in `original` mode, while other jobs used 4 to 11 CPU cores. The Korean and 300 dpi runs were done once. The INT8 time is one run on an empty GPU; its second run met another job on the GPU and counts for the score only.
- **vLLM 0.31.0.** We searched for its fastest setup: 1 to 3 processes, CUDA MPS, attention backend, prefix cache, API servers, batch size, requests in flight. Two processes with MPS, FlashInfer attention and no prefix cache won. Every speedup is against the single fastest of its 26 full runs over 15 configurations, 203.1 s.
- **Same text in every slot.** Moving running pages to other slots more than 200 times left all 64 test pages unchanged.
- **Words, not only scores.** A score can hide small losses. Every word that differs from the original-weights run was looked up in the text inside the PDFs (1,124 pages, 510,000 words), every Korean syllable in the labels (813 pages, 420,000 syllables).

## Limits

- **Original weights, 8-bit cache.** The weights are untouched, but the attention cache is stored in 8 bits. The score matches vLLM's. Counted word by word, vLLM gets 0.3 fewer words per 10,000 wrong.
- **INT8 can lose a little.** With AtOCR, `original` mode reads 0.2 more numbers per 10,000 words and 0.5 more Korean syllables per 10,000 wrong, while English words come out no worse. On the earlier checkpoint 1.00% more large formulas were wrong (0.37 to 1.69%). That count was not repeated.
- **Fast mode changes the image.** With AtOCR, 0.6 more Korean syllables per 10,000 are wrong and English words come out level, with the original weights and with INT8. Pages that loop are read up to three times, so their answers come late.
- **No vLLM factor for fast mode yet.** Its page preparation would also work in front of vLLM. The one run so far (185.3 s) shared the GPU with another job, so it gives no fair factor, and the speedups cover only the other two versions.
- **The CPU was shared.** Other jobs ran during the measurements, and vLLM leans on the CPU: the same setup took 253 s when the CPU was full. On an idle server it may beat 203.1 s.
- **One model, one GPU type.** Fixed prompt, one page per request, A100 80 GB. Another model or GPU needs new kernels, which [we can build for you](#your-gpu-your-model).
- **Text can vary between runs.** With many requests in flight, 33 to 50 of 128 pages came back with some difference when the same folder was read twice in `original` mode, mostly small ones such as chart labels or LaTeX style. In up to 4 of them the words differed clearly. One request at a time gave the same text on all 128 pages.
- **4,096 tokens per page.** Longer text is cut off. The answer then has `finish_reason` `length`, and `read_pages.py` names the page.
- **Operations.** An internal error ends the process, so run it under something that restarts it. There is no access control, and only one image plus one text per request is supported.
- **Local only.** The server listens on 127.0.0.1. Put a proxy in front of it to reach it from other machines.
- **Large pages.** On 128 pages at 300 dpi we found no difference from vLLM, but that test cannot show a loss below about 1.3 points.

## Repository

| Path | Contents |
|---|---|
| `serve.sh`, `config.env` | Start script and default settings |
| `read_pages.py`, `prompt.txt` | Client for a page or a folder, and the fixed prompt |
| `src/server/` | HTTP server, scheduler, page preparation |
| `src/kernels/` | GPU kernels by area, with sources and A100 builds |
| `src/` | Decoding engine and draft model |
| `models/drafter/` | Weights of the draft model |

## Your GPU, your model

This release is tuned for the A100 80 GB. We can build an engine like it for the GPU you run, whichever it is, and for your own model.

- **Another GPU:** kernels, memory layout and batch sizes tuned for your card
- **Your model:** the same work for your own OCR or vision-language model
- **Your documents:** AtOCR fine-tuned on your pages

**Write to [atdev@atdev.co.kr](mailto:atdev@atdev.co.kr)** with your GPU, your model and the number of pages per day.

## License

[Apache License 2.0](LICENSE). It covers this repository. The AtOCR weights are published separately, under the terms on [their page](https://huggingface.co/atdev-company/AtOCR).
