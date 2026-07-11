"""
Graph-Memory Harness for Local LLMs
------------------------------------
Reduces token usage in multi-turn conversations by replacing the
"replay full history every turn" pattern with a lightweight graph-based
memory store: each turn is embedded and stored as a node, and only the
most relevant nodes are retrieved and injected into the prompt for
future turns.

Tested with Qwen1.5-1.8B-Chat (4-bit quantized) on a free Colab T4 GPU.
Model-agnostic in principle -- swap MODEL_NAME for any HF causal LM,
or swap generate() for an API call (OpenAI, Anthropic, etc.) to test
the same harness against hosted models.

Run this as a script, or paste cell-by-cell into a Colab notebook
(cell breaks are marked below).
"""

# ============================================================
# CELL 1: Install dependencies (Colab only -- skip if running locally with a venv)
# ============================================================
# !pip install -q transformers accelerate bitsandbytes sentence-transformers networkx pandas matplotlib

# ============================================================
# CELL 2: Load model + tokenizer
# ============================================================
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_NAME = "Qwen/Qwen1.5-1.8B-Chat"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
)


def generate(prompt, max_new_tokens=150):
    """Send a single prompt to the model and return the generated text."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def count_tokens(text):
    return len(tokenizer.encode(text))


print("Model loaded.")

# ============================================================
# CELL 3: Graph-based memory harness
# ============================================================
import networkx as nx
import numpy as np
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")
memory_graph = nx.DiGraph()
_node_counter = 0


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def add_memory(text):
    global _node_counter
    node_id = f"n{_node_counter}"
    _node_counter += 1
    memory_graph.add_node(node_id, text=text, emb=embedder.encode(text))
    return node_id


def retrieve_context(query, k=3):
    if len(memory_graph.nodes) == 0:
        return []
    q_emb = embedder.encode(query)
    scored = [(nid, cosine(q_emb, d["emb"])) for nid, d in memory_graph.nodes(data=True)]
    top = sorted(scored, key=lambda x: -x[1])[:k]
    return [memory_graph.nodes[n]["text"] for n, _ in top]


def build_prompt(query, k=3):
    ctx = retrieve_context(query, k=k)
    if not ctx:
        return query
    context_block = "\n".join(f"- {c}" for c in ctx)
    return f"Relevant context:\n{context_block}\n\nUser question: {query}"


# ============================================================
# CELL 4: Baseline vs harness runners
# ============================================================
import time
import pandas as pd


def run_baseline(turns):
    """Standard approach: replay full conversation history every turn."""
    history = ""
    results = []
    for turn in turns:
        prompt = history + f"User: {turn}"
        input_tokens = count_tokens(prompt)
        t0 = time.time()
        response = generate(prompt)
        latency = time.time() - t0
        output_tokens = count_tokens(response)
        history += f"User: {turn}\nAssistant: {response}\n"
        results.append(dict(
            turn=turn, response=response,
            input_tokens=input_tokens, output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens, latency=latency,
        ))
    return pd.DataFrame(results)


def run_harness(turns, k=3):
    """Graph-memory approach: retrieve only relevant context per turn."""
    global memory_graph, _node_counter
    memory_graph = nx.DiGraph()  # reset memory for a fair per-conversation comparison
    _node_counter = 0
    results = []
    for turn in turns:
        prompt = build_prompt(turn, k=k)
        input_tokens = count_tokens(prompt)
        t0 = time.time()
        response = generate(prompt)
        latency = time.time() - t0
        output_tokens = count_tokens(response)
        add_memory(f"User: {turn}\nAssistant: {response}")
        results.append(dict(
            turn=turn, response=response,
            input_tokens=input_tokens, output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens, latency=latency,
        ))
    return pd.DataFrame(results)


# ============================================================
# CELL 5: Test conversations (mix of recent + long-distance recall)
# ============================================================
test_conversations = [
    # Conversation 1: personal facts + recall
    [
        "My name is Alex and I work as a data engineer in Berlin.",
        "I mainly use Python and Spark at my job.",
        "What's a good way to optimize a slow Spark join?",
        "I also have a cat named Miso.",
        "What breed considerations matter for indoor cats?",
        "Can you remind me what programming languages I use at work?",
        "I'm planning a trip to Japan next spring.",
        "What's the best time to see cherry blossoms there?",
        "What's my cat's name again?",
        "Given my job, what tools should I learn next for big data?",
    ],
    # Conversation 2: bakery/hobbies
    [
        "I'm Priya, and I run a small bakery in Toronto.",
        "My specialty is sourdough bread and cinnamon rolls.",
        "What's a good starter hydration ratio for sourdough?",
        "I also play badminton on weekends with friends.",
        "What are good badminton drills for improving footwork?",
        "What's the name of my bakery specialty again?",
        "I'm thinking of expanding to a second location next year.",
        "What should I consider before opening a second bakery location?",
        "What sport do I play on weekends?",
        "Any tips for managing two bakery locations at once?",
    ],
    # Conversation 3: tech support, longer-distance recall
    [
        "I'm debugging a React app that crashes on load.",
        "The error mentions 'Cannot read properties of undefined'.",
        "I'm using React 18 with Redux Toolkit.",
        "My teammate's name is Sam, he's reviewing my PR.",
        "What's a common cause of that undefined error in React?",
        "I also have a deployment on Vercel that's failing.",
        "The build fails with an out-of-memory error.",
        "How do I increase memory limits for a Vercel build?",
        "Who's reviewing my PR again?",
        "What's the best way to prevent that undefined error going forward?",
    ],
    # Conversation 4: mixed short/long turns, distractor topics
    [
        "Quick question: what's the capital of Australia?",
        "My favorite color is teal, by the way.",
        "I'm reading a book about ancient Rome right now.",
        "What year did the Roman Empire fall in the west?",
        "I have a meeting with a client named Farah tomorrow.",
        "What's a good way to prepare for a client meeting?",
        "What's my favorite color again?",
        "I'm also learning to play the guitar.",
        "What's a good beginner guitar chord progression?",
        "Who am I meeting with tomorrow?",
    ],
]

# ============================================================
# CELL 6: Run baseline + harness across all test conversations
# ============================================================
all_results = []

for i, turns in enumerate(test_conversations):
    print(f"\n--- Running conversation {i + 1}/{len(test_conversations)} ---")

    baseline_df = run_baseline(turns)
    harness_df = run_harness(turns)

    baseline_total = baseline_df["total_tokens"].sum()
    harness_total = harness_df["total_tokens"].sum()
    savings_pct = 100 * (1 - harness_total / baseline_total)

    all_results.append({
        "conversation_id": i + 1,
        "num_turns": len(turns),
        "baseline_total_tokens": baseline_total,
        "harness_total_tokens": harness_total,
        "savings_pct": savings_pct,
        "baseline_avg_latency": baseline_df["latency"].mean(),
        "harness_avg_latency": harness_df["latency"].mean(),
        "harness_responses": harness_df["response"].tolist(),
    })

    print(f"Baseline: {baseline_total} tokens | Harness: {harness_total} tokens | Savings: {savings_pct:.1f}%")

# ============================================================
# CELL 7: Aggregate summary
# ============================================================
summary_df = pd.DataFrame(all_results)
print("\n=== SUMMARY ACROSS ALL CONVERSATIONS ===")
print(summary_df[["conversation_id", "num_turns", "baseline_total_tokens",
                   "harness_total_tokens", "savings_pct"]])

print(f"\nAverage token savings: {summary_df['savings_pct'].mean():.1f}%")
print(f"Min savings: {summary_df['savings_pct'].min():.1f}%")
print(f"Max savings: {summary_df['savings_pct'].max():.1f}%")

# ============================================================
# CELL 8: Plot savings across conversations
# ============================================================
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 5))
plt.bar(summary_df["conversation_id"], summary_df["savings_pct"], color="steelblue")
plt.axhline(summary_df["savings_pct"].mean(), color="red", linestyle="--",
            label=f"Average: {summary_df['savings_pct'].mean():.1f}%")
plt.xlabel("Conversation #")
plt.ylabel("Token savings (%)")
plt.title("Token Savings: Harness vs Baseline (across multiple conversations)")
plt.legend()
plt.grid(True, alpha=0.3, axis="y")
plt.show()
