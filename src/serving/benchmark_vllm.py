import json
import time
from urllib.request import Request, urlopen
from concurrent.futures import ThreadPoolExecutor

URL = "http://127.0.0.1:8000/v1/chat/completions"

prompts = [
    "Explain LoRA in three sentences.",
    "Explain QLoRA in three sentences.",
    "Explain KV cache in three sentences.",
    "Explain continuous batching in three sentences."
]

# Send one inference request to vLLM
def infer(prompt):
    payload = {
        "model": "quantedge-qwen",
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {
            "enable_thinking": False
        }
    }

    request = Request(
        URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}
    )

    start = time.perf_counter()

    with urlopen(request, timeout=120) as response:
        result = json.load(response)

    return {
        "tokens": result["usage"]["completion_tokens"],
        "latency": time.perf_counter() - start
    }

# Compare sequential and concurrent requests
def benchmark(concurrent=False):
    start = time.perf_counter()

    if concurrent:
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(infer, prompts))
    else:
        results = [infer(p) for p in prompts]

    elapsed = time.perf_counter() - start
    tokens = sum(r["tokens"] for r in results)

    print(f"\nConcurrent: {concurrent}")
    print(f"Total requests: {len(results)}")
    print(f"Total tokens: {tokens}")
    print(f"Total time: {elapsed:.2f} seconds")
    print(f"Throughput: {tokens / elapsed:.2f} tokens/sec")
    print(f"Average latency: "
          f"{sum(r['latency'] for r in results)/len(results):.2f}s")

    return elapsed

# Warm up the model before measuring
print("Warming up model...", flush=True)
infer("Explain GPU inference briefly.")

print("Running sequential benchmark...", flush=True)
sequential = benchmark(False)

print("Running concurrent benchmark...", flush=True)
concurrent = benchmark(True)

print(f"\nBatch completion speedup: "
      f"{sequential / concurrent:.2f}x")
