# Graph-Memory Harness for Local LLMs

A lightweight harness that reduces token usage in multi-turn LLM conversations by replacing the standard "replay full history every turn" pattern with a **graph-based memory store**. Each conversation turn is embedded and stored as a node in a graph; on each new query, only the most relevant nodes are retrieved and injected into the prompt — instead of resending the entire conversation history.

Tested with **Qwen1.5-1.8B-Chat** (4-bit quantized) on a free Google Colab T4 GPU.

## The problem

Most chat applications work like this:

```
Turn 1: send [turn 1]
Turn 2: send [turn 1, turn 2]
Turn 3: send [turn 1, turn 2, turn 3]
...
```

Token usage (and cost, and latency) grows **linearly** with conversation length, even when most of the history is irrelevant to the current question.

## The approach

Instead of a growing transcript, conversation turns are stored as nodes in a graph and embedded with a sentence-transformer model. On each new turn:

1. Embed the incoming query
2. Retrieve the top-k most relevant past turns via cosine similarity
3. Build a minimal prompt containing only that retrieved context
4. Send the minimal prompt to the model instead of the full history

```
User query → embed → retrieve top-k relevant nodes → build minimal prompt → generate
```

This keeps token usage roughly **flat** as the conversation grows, instead of climbing turn over turn.

## Results

Tested across 4 independent 10-turn conversations spanning different domains (personal chat, small business/hobbies, tech debugging, mixed distractor topics), each containing at least one long-distance recall question (referencing something mentioned several turns earlier).

| Conversation | Baseline tokens | Harness tokens | Savings |
|---|---|---|---|
| 1 (personal/pets) | 9,081 | 5,682 | 37.4% |
| 2 (bakery/hobbies) | 9,132 | 5,710 | 37.5% |
| 3 (tech debugging) | 9,116 | 5,674 | 37.8% |
| 4 (mixed distractors) | 8,543 | 5,412 | 36.6% |

**Average savings: ~37.3%** across all conversations, with the gap expected to widen further in longer conversations (50+ turns), since baseline cost keeps climbing linearly while the graph-based approach plateaus.

Recall accuracy was also checked qualitatively — e.g. asking "what's my cat's name again?" 7 turns after it was mentioned once — and the harness correctly retrieved and used the relevant memory node.

## Setup

```bash
pip install -r requirements.txt
```

Or in Google Colab:

```python
!pip install -q transformers accelerate bitsandbytes sentence-transformers networkx pandas matplotlib
```

Then run `harness.py` as a script, or paste it cell-by-cell into a Colab notebook (cell breaks are marked with comments in the file).

## Model

Default model is `Qwen/Qwen1.5-1.8B-Chat`, chosen for a fast download and to fit comfortably on a free-tier Colab T4 GPU (16GB VRAM) with 4-bit quantization. The harness itself is model-agnostic — swap `MODEL_NAME` for any Hugging Face causal LM, or replace the `generate()` function with an API call (OpenAI, Anthropic, etc.) to test the same retrieval logic against a hosted model instead of a local one.

## Known limitations

- Small model size (1.8B) sometimes produces verbose or slightly off-topic responses, independent of whether retrieval worked correctly — this is an instruction-following limitation of the base model, not the harness.
- `k` (number of retrieved memory nodes) is fixed per run; tuning it per-query (e.g. based on similarity score thresholds) could improve both accuracy and further reduce token usage.
- The embedding model (`all-MiniLM-L6-v2`) is small and fast, but a stronger embedding model could improve retrieval precision on more complex or ambiguous queries.
- No edges/relationships between graph nodes are currently used for retrieval (pure similarity-based lookup) — a true graph-traversal approach (e.g. following entity links) is a natural next step.

## Next steps

- Test on longer conversations (50+ turns) to see how far the savings curve compounds
- Test on a larger model (e.g. Qwen1.5-7B or 14B) to separate retrieval accuracy from small-model instruction-following limitations
- Add automatic pass/fail scoring for recall questions across test conversations
- Wire up an API-based `generate()` (OpenAI/Anthropic) to test cost savings on hosted models

## License

MIT
