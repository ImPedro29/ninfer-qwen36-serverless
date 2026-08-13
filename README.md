# NInfer Qwen3.6 35B-A3B Serverless

Vast.ai Serverless worker for the OpenAI-compatible
`POST /v1/chat/completions` route.

Runtime configuration:

- 1x NVIDIA RTX 5090 32 GB
- NInfer, compiled for `sm_120a`
- Qwen3.6-35B-A3B
- DFlash speculative decoding, 7 draft tokens
- optimized LM-head draft
- INT8 KV cache
- CUDA Graphs and prefix reuse enabled
- greedy decoding
- one active model request with FIFO queueing
- 262,144-token engine context

OpenAI-compatible access after the Vast Serverless worker is ready:

```python
import os
from openai import OpenAI

client = OpenAI(
    api_key=os.environ["VAST_API_KEY"],
    base_url="https://openai.vast.ai/ninfer-qwen36-35b-a3b-dflash7",
)

response = client.chat.completions.create(
    model="qwen3.6-35b-a3b",
    messages=[{"role": "user", "content": "Olá!"}],
    max_completion_tokens=1024,
)
print(response.choices[0].message.content)
```
