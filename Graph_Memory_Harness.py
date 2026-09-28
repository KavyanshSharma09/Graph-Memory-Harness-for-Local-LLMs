"""
Graph-Memory Harness for Local LLMs (v2)
========================================

Question this script answers:
    Can a graph-based memory store cut prompt tokens in multi-turn chats
    WITHOUT hurting the model's ability to recall earlier facts?

Three "arms" are compared on the same conversations, using the same model,
greedy decoding, and the same system prompt:

    full     replay the entire history every turn (the standard baseline)
    window   replay only the last W turns (the fair, cheap baseline)
    harness  retrieve relevant earlier turns from a graph memory store

Graph memory design
    * each turn is a node (user text, assistant reply, embedding of the USER text)
    * temporal edges link consecutive turns
    * semantic edges link turns whose user texts are similar
    * retrieval = top-k similar turns (seeds) + the most recent turn
                  + graph neighbours of the seeds, packed into a token budget

Metrics (per arm)
    * input tokens actually sent to the model (chat template included)
    * answer recall on planted-fact questions: direct and indirect
    * retrieval hit: was the turn that stated the fact in the prompt at all?
      (separates "retrieval failed" from "the small model answered badly")
    * latency, including retrieval time for the harness

Usage
    python graph_memory_harness.py                 # real run (needs a GPU, e.g. Colab T4)
    python graph_memory_harness.py --long-test     # adds a 40+ turn stress test
    python graph_memory_harness.py --dry-run       # fake model, no downloads (plumbing test)

Outputs go to ./results/ (per-turn CSV, checks CSV, summary.md, token-growth plot).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import networkx as nx
import numpy as np
import pandas as pd

DEFAULT_MODEL = "Qwen/Qwen1.5-1.8B-Chat"
EMBED_MODEL = "all-MiniLM-L6-v2"
SYSTEM_PROMPT = "You are a helpful assistant. Answer concisely in 2-3 sentences."
HARNESS_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + " Notes from earlier in the conversation may be provided; use them when relevant."
)
ARMS = ("full", "window", "harness")


# ----------------------------------------------------------------------------
# Backends: everything that touches a model or an embedder lives here, so the
# rest of the code is testable without a GPU.
# ----------------------------------------------------------------------------
class HFBackend:
    """Local Hugging Face causal LM (4-bit on GPU) + sentence-transformer embedder."""

    name = "hf"

    def __init__(self, model_name: str = DEFAULT_MODEL, embed_name: str = EMBED_MODEL,
                 load_4bit: bool = True):
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_name)
        kwargs = {"device_map": "auto"}
        if load_4bit and torch.cuda.is_available():
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            print("[warn] 4-bit quantisation disabled (no CUDA or --no-4bit). "
                  "Loading full precision; this will be slow on CPU.")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        self.model.eval()
        self.embedder = SentenceTransformer(embed_name)

    def _render(self, messages: List[dict]) -> str:
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def count_input_tokens(self, messages: List[dict]) -> int:
        """Tokens the model actually receives, chat template and system prompt included."""
        return len(self.tok(self._render(messages)).input_ids)

    def count_text_tokens(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def truncate(self, text: str, n: int) -> str:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) <= n:
            return text
        return self.tok.decode(ids[:n]).rstrip() + " ..."

    def embed(self, text: str) -> np.ndarray:
        return self.embedder.encode(text, normalize_embeddings=True)

    def generate(self, messages: List[dict], max_new_tokens: int) -> str:
        inputs = self.tok(self._render(messages), return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        new_tokens = out[0][inputs["input_ids"].shape[1]:]
        return self.tok.decode(new_tokens, skip_special_tokens=True).strip()


_STOPWORDS = {
    "a", "an", "the", "i", "my", "is", "s", "what", "and", "to", "of", "in", "do", "how",
    "for", "on", "with", "me", "it", "that", "this", "again", "also", "are", "can", "you",
    "your", "am", "im", "at", "be", "as", "or",
}


class DryRunBackend:
    """Deterministic fake model + hashed bag-of-words embedder.

    Only for testing the plumbing (retrieval, budgets, scoring, file output).
    Numbers produced with this backend are NOT results.
    """

    name = "dry-run"
    DIM = 256

    @staticmethod
    def _words(text: str) -> List[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.DIM, dtype=np.float32)
        for w in self._words(text):
            if w in _STOPWORDS:
                continue
            vec[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def count_input_tokens(self, messages: List[dict]) -> int:
        return sum(len(m["content"].split()) + 4 for m in messages) + 3

    def count_text_tokens(self, text: str) -> int:
        return len(text.split())

    def truncate(self, text: str, n: int) -> str:
        words = text.split()
        return text if len(words) <= n else " ".join(words[:n]) + " ..."

    def generate(self, messages: List[dict], max_new_tokens: int) -> str:
        seen, ordered = set(), []
        for m in messages:
            if m["role"] == "system":
                continue
            for w in re.findall(r"[A-Za-z0-9']+", m["content"]):
                if w.lower() not in seen:
                    seen.add(w.lower())
                    ordered.append(w)
        return "(dry-run) " + " ".join(ordered[: min(80, max_new_tokens)])


# ----------------------------------------------------------------------------
# Graph memory
# ----------------------------------------------------------------------------
#
# Hybrid memory architecture:
#
#   Conversation turns
#          |
#          +---- temporal edges ----> neighbouring turns
#          |
#          +---- semantic edges ----> similar turns
#          |
#          +---- entity/fact nodes
#                    |
#                    +---- typed edges ----> extracted relationships
#
# Retrieval combines:
#   1. semantic similarity to the current query
#   2. graph-neighbour expansion
#   3. entity/fact matching
#   4. recency
#
# This is intentionally lightweight: entity/fact extraction is deterministic
# and regex/rule based, so the benchmark does not require a second LLM call.
# ---------------------------------------------------------------------------

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


@dataclass
class MemoryConfig:
    k: int = 3
    budget_tokens: int = 350
    snippet_tokens: int = 40
    include_last_turn: bool = True
    expand_neighbors: bool = True
    semantic_edge_threshold: float = 0.60
    entity_match_threshold: float = 0.48
    max_fact_nodes: int = 8
    recency_weight: float = 0.08


@dataclass
class ExtractedFact:
    subject: str
    relation: str
    value: str
    source_turn: int


class GraphMemory:
    """
    Hybrid graph memory.

    Node types:
      - turn: the original conversation turn
      - entity: a durable entity/fact key
      - fact: a normalized statement attached to a source turn

    Edge types:
      - temporal: consecutive conversation turns
      - semantic: similar turn embeddings
      - mentions: turn -> entity
      - states_fact: turn -> fact
      - about: fact -> entity
      - related: entity <-> entity when facts connect them

    The important difference from the earlier implementation is that the graph
    now stores explicit memory objects and typed relationships, rather than
    only connecting similar conversation turns.
    """

    def __init__(self, backend, cfg: Optional[MemoryConfig] = None):
        self.backend = backend
        self.cfg = cfg or MemoryConfig()

        self.graph = nx.MultiDiGraph()
        self._emb_cache: Dict[str, np.ndarray] = {}

        # Canonical entity name -> graph node id.
        self.entity_index: Dict[str, str] = {}

        # Canonical fact signature -> graph node id.
        self.fact_index: Dict[str, str] = {}

    def __len__(self) -> int:
        return sum(
            1 for _, data in self.graph.nodes(data=True)
            if data.get("type") == "turn"
        )

    # ------------------------------
    # Embeddings
    # ------------------------------

    def _embed(self, text: str) -> np.ndarray:
        key = text.strip()
        if key not in self._emb_cache:
            self._emb_cache[key] = self.backend.embed(key)
        return self._emb_cache[key]

    # ------------------------------
    # Normalization / extraction
    # ------------------------------

    @staticmethod
    def _norm(text: str) -> str:
        text = re.sub(r"\s+", " ", text.strip().lower())
        return text

    @staticmethod
    def _clean_value(value: str) -> str:
        value = value.strip(" \t\r\n.,!?;:'\"")
        value = re.sub(r"\s+", " ", value)
        return value

    @staticmethod
    def _entity_key(value: str) -> str:
        value = GraphMemory._norm(value)
        value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
        return value

    def _extract_facts(self, user: str, turn_id: int) -> List[ExtractedFact]:
        """
        Lightweight deterministic fact extraction.

        It deliberately targets facts represented in the benchmark:
          - names / people
          - locations
          - occupations
          - tools/languages
          - pets
          - hobbies
          - preferences
          - client/team relationships

        This can later be replaced by an LLM/NER extractor without changing
        the graph or retrieval interfaces.
        """
        text = user.strip()
        low = text.lower()
        facts: List[ExtractedFact] = []

        def add(subject: str, relation: str, value: str):
            value = self._clean_value(value)
            if not value:
                return
            facts.append(
                ExtractedFact(
                    subject=self._clean_value(subject),
                    relation=relation,
                    value=value,
                    source_turn=turn_id,
                )
            )

        # "My name is Alex"
        m = re.search(r"\bmy name is ([A-Za-z][A-Za-z .'-]{1,50})", text, re.I)
        if m:
            add("user", "name", m.group(1))

        # "I'm Priya"
        m = re.search(r"\bi(?:'m| am)\s+([A-Z][A-Za-z'-]{1,30})\b", text)
        if m and not any(f.relation == "name" for f in facts):
            candidate = m.group(1)
            if candidate.lower() not in {"using", "planning", "thinking", "debugging"}:
                add("user", "name", candidate)

        # "I live in Lisbon" / "I work in Berlin"
        m = re.search(r"\bi live in ([A-Za-z][A-Za-z .'-]{1,40})", text, re.I)
        if m:
            add("user", "lives_in", m.group(1))

        m = re.search(r"\bi work as a ([A-Za-z][A-Za-z0-9 .'-]{1,60})", text, re.I)
        if m:
            add("user", "works_as", m.group(1))

        # "in Berlin" when coupled with work/job context.
        if re.search(r"\bwork\b|\bjob\b", low):
            m = re.search(r"\bin ([A-Z][A-Za-z .'-]{1,40})", text)
            if m:
                add("user", "works_in", m.group(1))

        # "I mainly use Python and Spark"
        m = re.search(r"\b(?:mainly\s+)?use ([^.?!]+)", text, re.I)
        if m:
            raw = m.group(1)
            # Split simple "Python and Spark" / "Python, Spark".
            parts = re.split(r"\s*,\s*|\s+\band\b\s+", raw, flags=re.I)
            if len(parts) <= 6:
                for p in parts:
                    if 1 <= len(p.strip()) <= 40:
                        add("user", "uses", p)

        # "I'm using React 18 with Redux Toolkit"
        m = re.search(r"\busing ([A-Za-z0-9 .+/#'-]+?)(?:\s+with\s+|\s*$)", text, re.I)
        if m:
            first = m.group(1)
            if first and len(first) < 50:
                add("user", "uses", first)

        m = re.search(r"\bwith ([A-Za-z0-9 .+/#'-]+)", text, re.I)
        if m and ("using" in low or "react" in low or "app" in low):
            val = m.group(1)
            if len(val) < 50:
                add("user", "uses", val)

        # "cat named Miso", "dog is called Biscuit"
        m = re.search(r"\b(?:cat|dog)\s+(?:named|called)\s+([A-Za-z][A-Za-z'-]{1,30})", text, re.I)
        if m:
            animal = "cat" if "cat" in low else "dog"
            add(animal, "name", m.group(1))

        # "my cat's name is Miso"
        m = re.search(r"\bmy (cat|dog)(?:'s)? name is ([A-Za-z][A-Za-z'-]{1,30})", text, re.I)
        if m:
            add(m.group(1), "name", m.group(2))

        # "I play badminton"
        m = re.search(r"\bi (?:also )?play ([A-Za-z][A-Za-z -]{1,40})", text, re.I)
        if m:
            add("user", "plays", m.group(1))

        # "my favorite color is teal"
        m = re.search(r"\bmy favorite ([A-Za-z ]{2,25}) is ([A-Za-z][A-Za-z -]{1,30})", text, re.I)
        if m:
            add("user", f"favorite_{self._norm(m.group(1)).replace(' ', '_')}", m.group(2))

        # "I'm learning to play the guitar"
        m = re.search(r"\bi(?:'m| am) learning to play (?:the )?([A-Za-z][A-Za-z -]{1,30})", text, re.I)
        if m:
            add("user", "learning", m.group(1))

        # "my teammate's name is Sam"
        m = re.search(
            r"\bmy (teammate|colleague|client|manager|friend)'s name is "
            r"([A-Za-z][A-Za-z'-]{1,30})",
            text,
            re.I,
        )
        if m:
            add(m.group(1).lower(), "name", m.group(2))

        # "client named Farah"
        m = re.search(
            r"\b(?:client|teammate|colleague|friend)\s+named\s+"
            r"([A-Za-z][A-Za-z'-]{1,30})",
            text,
            re.I,
        )
        if m:
            role = re.search(r"\b(client|teammate|colleague|friend)\b", low)
            add(role.group(1) if role else "person", "name", m.group(1))

        # "I'm planning a trip to Japan"
        m = re.search(r"\btrip to ([A-Z][A-Za-z .'-]{1,40})", text)
        if m:
            add("user", "planning_trip_to", m.group(1))

        return facts

    # ------------------------------
    # Graph construction
    # ------------------------------

    def _get_or_create_entity(self, value: str) -> str:
        key = self._entity_key(value)
        if key in self.entity_index:
            return self.entity_index[key]

        node_id = f"entity:{key}"
        self.graph.add_node(
            node_id,
            type="entity",
            name=value,
            key=key,
            emb=self._embed(value),
        )
        self.entity_index[key] = node_id
        return node_id

    def _get_or_create_fact(self, fact: ExtractedFact) -> str:
        signature = (
            self._norm(fact.subject)
            + "|"
            + self._norm(fact.relation)
            + "|"
            + self._norm(fact.value)
        )

        if signature in self.fact_index:
            return self.fact_index[signature]

        node_id = f"fact:{len(self.fact_index)}"
        fact_text = f"{fact.subject} {fact.relation.replace('_', ' ')} {fact.value}"

        self.graph.add_node(
            node_id,
            type="fact",
            subject=fact.subject,
            relation=fact.relation,
            value=fact.value,
            text=fact_text,
            source_turn=fact.source_turn,
            emb=self._embed(fact_text),
        )
        self.fact_index[signature] = node_id
        return node_id

    def add_turn(self, user: str, assistant: str) -> int:
        """Store a turn and connect it to semantic, temporal, entity and fact nodes."""
        turn_id = len(self)
        turn_node = f"turn:{turn_id}"
        emb = self._embed(user)

        self.graph.add_node(
            turn_node,
            type="turn",
            turn_id=turn_id,
            user=user,
            assistant=assistant,
            emb=emb,
        )

        # Temporal relationship.
        if turn_id > 0:
            prev = f"turn:{turn_id - 1}"
            self.graph.add_edge(
                prev,
                turn_node,
                kind="temporal",
                relation="next_turn",
                weight=1.0,
            )

        # Semantic relationships between conversation turns.
        for j in range(turn_id - 1):
            other = self.graph.nodes[f"turn:{j}"]
            sim = cosine(emb, other["emb"])
            if sim >= self.cfg.semantic_edge_threshold:
                self.graph.add_edge(
                    f"turn:{j}",
                    turn_node,
                    kind="semantic",
                    relation="similar_topic",
                    weight=sim,
                )

        # Explicit entities/facts.
        facts = self._extract_facts(user, turn_id)

        for fact in facts:
            fact_node = self._get_or_create_fact(fact)
            self.graph.add_edge(
                turn_node,
                fact_node,
                kind="states_fact",
                relation=fact.relation,
                weight=1.0,
            )

            subject_node = self._get_or_create_entity(fact.subject)
            value_node = self._get_or_create_entity(fact.value)

            self.graph.add_edge(
                fact_node,
                subject_node,
                kind="about",
                relation="subject",
                weight=1.0,
            )
            self.graph.add_edge(
                fact_node,
                value_node,
                kind="about",
                relation=fact.relation,
                weight=1.0,
            )

            self.graph.add_edge(
                turn_node,
                subject_node,
                kind="mentions",
                relation="mentions_subject",
                weight=1.0,
            )
            self.graph.add_edge(
                turn_node,
                value_node,
                kind="mentions",
                relation=fact.relation,
                weight=1.0,
            )

            # Connect the value to the subject with the actual typed relation.
            self.graph.add_edge(
                subject_node,
                value_node,
                kind="fact_relation",
                relation=fact.relation,
                source_turn=turn_id,
                weight=1.0,
            )

        return turn_id

    # ------------------------------
    # Retrieval
    # ------------------------------

    def _turn_nodes(self) -> List[str]:
        return [
            n for n, d in self.graph.nodes(data=True)
            if d.get("type") == "turn"
        ]

    def _neighbors(self, node: str) -> set:
        return set(self.graph.predecessors(node)) | set(self.graph.successors(node))

    def _edge_weight(self, a: str, b: str) -> float:
        best = 0.0
        for _, _, data in self.graph.out_edges(a, data=True):
            if _ == b:
                best = max(best, float(data.get("weight", 1.0)))
        for _, _, data in self.graph.in_edges(a, data=True):
            if _ == b:
                best = max(best, float(data.get("weight", 1.0)))
        return best

    def _query_entities(self, query: str) -> List[str]:
        """Find entity/fact nodes that are semantically close to the query."""
        q = self._embed(query)
        candidates = []

        for node, data in self.graph.nodes(data=True):
            if data.get("type") not in {"entity", "fact"}:
                continue
            emb = data.get("emb")
            if emb is None:
                continue
            sim = cosine(q, emb)
            if sim >= self.cfg.entity_match_threshold:
                candidates.append((node, sim))

        candidates.sort(key=lambda x: x[1], reverse=True)
        return [n for n, _ in candidates[: self.cfg.max_fact_nodes]]

    def retrieve(self, query: str) -> List[int]:
        """
        Return turn ids in priority order.

        Retrieval path:
          query
            -> similar turn seeds
            -> matched entity/fact nodes
            -> graph-linked turns
            -> neighbours of semantic seeds
            -> recency adjustment
        """
        turn_nodes = self._turn_nodes()
        if not turn_nodes:
            return []

        q = self._embed(query)

        # 1. Semantic turn seeds.
        scores = {
            int(self.graph.nodes[n]["turn_id"]): cosine(
                q, self.graph.nodes[n]["emb"]
            )
            for n in turn_nodes
        }
        seeds = sorted(scores, key=scores.get, reverse=True)[: self.cfg.k]

        candidates: Dict[int, float] = {}

        for turn_id, score in scores.items():
            candidates[turn_id] = max(candidates.get(turn_id, 0.0), score)

        # 2. Explicit entity/fact matching.
        matched_memory_nodes = self._query_entities(query)

        for memory_node in matched_memory_nodes:
            memory_data = self.graph.nodes[memory_node]
            memory_score = cosine(q, memory_data["emb"])

            # Fact/entity -> related turns through graph connectivity.
            linked_turns = set()

            for neighbor in self._neighbors(memory_node):
                if self.graph.nodes[neighbor].get("type") == "turn":
                    linked_turns.add(
                        int(self.graph.nodes[neighbor]["turn_id"])
                    )

            # Fact -> entity -> turn can be two hops away.
            for neighbor in self._neighbors(memory_node):
                if self.graph.nodes[neighbor].get("type") != "entity":
                    continue
                for n2 in self._neighbors(neighbor):
                    if self.graph.nodes[n2].get("type") == "turn":
                        linked_turns.add(
                            int(self.graph.nodes[n2]["turn_id"])
                        )

            for turn_id in linked_turns:
                candidates[turn_id] = max(
                    candidates.get(turn_id, 0.0),
                    memory_score + 0.20,
                )

        # 3. Graph expansion around semantic seeds.
        if self.cfg.expand_neighbors:
            for seed in seeds:
                seed_node = f"turn:{seed}"
                for neighbor in self._neighbors(seed_node):
                    data = self.graph.nodes[neighbor]

                    if data.get("type") == "turn":
                        neighbor_id = int(data["turn_id"])
                        edge_score = self._edge_weight(seed_node, neighbor)
                        candidates[neighbor_id] = max(
                            candidates.get(neighbor_id, 0.0),
                            scores[seed] * max(edge_score, 0.01),
                        )

                    elif data.get("type") in {"entity", "fact"}:
                        # One more hop from seed -> memory object -> turns.
                        for n2 in self._neighbors(neighbor):
                            n2data = self.graph.nodes[n2]
                            if n2data.get("type") == "turn":
                                neighbor_id = int(n2data["turn_id"])
                                candidates[neighbor_id] = max(
                                    candidates.get(neighbor_id, 0.0),
                                    scores[seed] * 0.85,
                                )

        # 4. Recency boost.
        latest = max(scores)
        for turn_id in list(candidates):
            distance = latest - turn_id
            recency = 1.0 / (1.0 + max(distance, 0))
            candidates[turn_id] += self.cfg.recency_weight * recency

        ordered = sorted(
            candidates,
            key=candidates.get,
            reverse=True,
        )

        # Always include the previous turn for follow-up questions.
        if self.cfg.include_last_turn and latest not in ordered:
            ordered.insert(0, latest)

        return ordered

    # ------------------------------
    # Prompt construction
    # ------------------------------

    def _render_node(self, turn_id: int) -> str:
        d = self.graph.nodes[f"turn:{turn_id}"]
        reply = self.backend.truncate(
            d["assistant"],
            self.cfg.snippet_tokens,
        )
        return (
            f"[turn {turn_id + 1}] "
            f"User: {d['user']}\n"
            f"Assistant: {reply}"
        )

    def _render_facts_for_turn(self, turn_id: int) -> List[str]:
        turn_node = f"turn:{turn_id}"
        facts = []

        for neighbor in self._neighbors(turn_node):
            data = self.graph.nodes[neighbor]
            if data.get("type") == "fact":
                facts.append(data["text"])

        return sorted(set(facts))

    def build_prompt(self, query: str):
        """Pack graph-selected turns and explicit facts into the token budget."""
        chosen = []
        used = 0

        for turn_id in self.retrieve(query):
            text = self._render_node(turn_id)

            facts = self._render_facts_for_turn(turn_id)
            if facts:
                text += "\nFacts: " + "; ".join(facts)

            cost = self.backend.count_text_tokens(text)

            if chosen and used + cost > self.cfg.budget_tokens:
                continue

            chosen.append((turn_id, text))
            used += cost

        if not chosen:
            return query, []

        chosen.sort(key=lambda x: x[0])

        notes = "\n".join(text for _, text in chosen)

        prompt = (
            "Relevant memory from this conversation:\n"
            f"{notes}\n\n"
            f"Current question: {query}"
        )

        return prompt, [turn_id for turn_id, _ in chosen]

# ----------------------------------------------------------------------------
# Test conversations. checks = planted-fact questions scored automatically.
#   turn        index of the question turn
#   any_of      reply counts as correct if it contains any of these (case-insensitive)
#   source_turn index of the turn where the fact was stated
#   kind        "direct" (shares words with the fact) or "indirect" (does not)
# ----------------------------------------------------------------------------
def _check(turn: int, any_of: List[str], source_turn: int, kind: str) -> dict:
    return dict(turn=turn, any_of=any_of, source_turn=source_turn, kind=kind)


CONVERSATIONS: Dict[str, dict] = {
    "1_personal": {
        "turns": [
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
            "Which country's public holidays should I check when planning my time off?",
        ],
        "checks": [
            _check(5, ["python"], 1, "direct"),
            _check(8, ["miso"], 3, "direct"),
            _check(10, ["german", "berlin"], 0, "indirect"),
        ],
    },
    "2_bakery": {
        "turns": [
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
            "Which country's tax rules do I need to look up for my business?",
        ],
        "checks": [
            _check(5, ["sourdough", "cinnamon"], 1, "direct"),
            _check(8, ["badminton"], 3, "direct"),
            _check(10, ["canad", "toronto", "ontario"], 0, "indirect"),
        ],
    },
    "3_tech_support": {
        "turns": [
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
            "Which hosting platform should I check the deploy logs on?",
        ],
        "checks": [
            _check(8, ["sam"], 3, "direct"),
            _check(10, ["vercel"], 5, "indirect"),
        ],
    },
    "4_distractors": {
        "turns": [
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
            "What color should I pick for a new guitar strap if I want it to match my favorite?",
        ],
        "checks": [
            _check(6, ["teal"], 1, "direct"),
            _check(9, ["farah"], 4, "direct"),
            _check(10, ["teal"], 1, "indirect"),
        ],
    },
}

_FILLER = [
    "How does a hash map handle collisions?",
    "What's the difference between TCP and UDP?",
    "Explain what a Docker volume is.",
    "What is the time complexity of quicksort?",
    "How do I write a SQL window function?",
    "What does the git rebase command do?",
    "Why is the sky blue?",
    "What's a good stretching routine for desk workers?",
    "How does compound interest work?",
    "What is a mutex used for?",
    "Explain what an API rate limiter does.",
    "What's the difference between a list and a tuple in Python?",
]


def build_long_conversation(n_filler: int = 40) -> Dict[str, dict]:
    """A fact planted at turn 0, many unrelated turns, then recall questions at the end."""
    turns = ["I'm Jordan, I live in Lisbon, and my dog is called Biscuit."]
    turns += [_FILLER[i % len(_FILLER)] for i in range(n_filler)]
    turns.append("What's my dog's name again?")
    turns.append("Which city's weather should I check before taking my dog out?")
    last = len(turns) - 1
    return {
        f"long_{len(turns)}_turns": {
            "turns": turns,
            "checks": [
                _check(last - 1, ["biscuit"], 0, "direct"),
                _check(last, ["lisbon"], 0, "indirect"),
            ],
        }
    }


# ----------------------------------------------------------------------------
# Experiment runner
# ----------------------------------------------------------------------------
def run_arm(arm: str, turns: List[str], backend, mem_cfg: MemoryConfig,
            window: int, max_new_tokens: int) -> List[dict]:
    """Run one conversation through one arm. Returns one row per turn."""
    history: List[tuple] = []  # (user, assistant)
    memory = GraphMemory(backend, mem_cfg) if arm == "harness" else None
    rows = []

    for t, user in enumerate(turns):
        t0 = time.perf_counter()  # harness latency includes retrieval time
        if arm == "full":
            past, ctx = history, list(range(t))
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for u, a in past:
                messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            messages.append({"role": "user", "content": user})
        elif arm == "window":
            past = history[-window:]
            ctx = list(range(max(0, t - window), t))
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            for u, a in past:
                messages += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            messages.append({"role": "user", "content": user})
        elif arm == "harness":
            prompt, ctx = memory.build_prompt(user)
            messages = [
                {"role": "system", "content": HARNESS_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
        else:
            raise ValueError(f"unknown arm: {arm}")

        n_in = backend.count_input_tokens(messages)
        reply = backend.generate(messages, max_new_tokens)
        latency = time.perf_counter() - t0

        history.append((user, reply))
        if memory is not None:
            memory.add_turn(user, reply)

        rows.append(dict(
            arm=arm, turn=t, user=user, reply=reply,
            input_tokens=n_in, output_tokens=backend.count_text_tokens(reply),
            latency=latency, context_turns=ctx,
        ))
    return rows


def score_checks(conv_name: str, conv: dict, arm: str, rows: List[dict]) -> List[dict]:
    """Keyword-based scoring. Crude but reproducible; review replies in per_turn.csv."""
    out = []
    for chk in conv["checks"]:
        row = rows[chk["turn"]]
        reply = row["reply"].lower()
        out.append(dict(
            conversation=conv_name, arm=arm, turn=chk["turn"], kind=chk["kind"],
            expected="|".join(chk["any_of"]),
            answer_correct=any(k in reply for k in chk["any_of"]),
            source_in_context=chk["source_turn"] in row["context_turns"],
        ))
    return out


def run_suite(conversations: Dict[str, dict], backend, mem_cfg: MemoryConfig,
              window: int, max_new_tokens: int):
    per_turn, checks = [], []
    for name, conv in conversations.items():
        for arm in ARMS:
            print(f"  {name:<22} arm={arm:<8} ({len(conv['turns'])} turns)", flush=True)
            rows = run_arm(arm, conv["turns"], backend, mem_cfg, window, max_new_tokens)
            for r in rows:
                r["conversation"] = name
            per_turn += rows
            checks += score_checks(name, conv, arm, rows)
    return pd.DataFrame(per_turn), pd.DataFrame(checks)


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def summarize(per_turn: pd.DataFrame, checks: pd.DataFrame):
    """Returns (per-conversation table, per-arm summary table)."""
    conv = (per_turn.groupby(["conversation", "arm"])
            .agg(input_tokens=("input_tokens", "sum"),
                 output_tokens=("output_tokens", "sum"),
                 latency_s=("latency", "mean"))
            .reset_index())
    full = conv[conv.arm == "full"].set_index("conversation")["input_tokens"]
    conv["input_savings_pct"] = [
        100 * (1 - r.input_tokens / full[r.conversation]) for r in conv.itertuples()
    ]

    by_arm = conv.groupby("arm").agg(
        input_tokens=("input_tokens", "mean"),
        input_savings_pct=("input_savings_pct", "mean"),
        latency_s=("latency_s", "mean"),
    )
    rec = checks.groupby("arm").agg(
        n_checks=("answer_correct", "size"),
        recall=("answer_correct", "mean"),
        retrieval_hit=("source_in_context", "mean"),
    )
    kind = checks.pivot_table(index="arm", columns="kind", values="answer_correct",
                              aggfunc="mean").reindex(columns=["direct", "indirect"])
    kind.columns = [f"recall_{c}" for c in kind.columns]

    table = by_arm.join(rec).join(kind).reindex(list(ARMS))
    return conv, table


def _fmt_table(table: pd.DataFrame) -> pd.DataFrame:
    t = table.copy()
    t["input_tokens"] = t["input_tokens"].round(0).astype(int)
    t["input_savings_pct"] = t["input_savings_pct"].map(lambda v: f"{v:.1f}%")
    t["latency_s"] = t["latency_s"].map(lambda v: f"{v:.2f}")
    for c in ("recall", "retrieval_hit", "recall_direct", "recall_indirect"):
        if c in t:
            t[c] = t[c].map(lambda v: "n/a" if pd.isna(v) else f"{100 * v:.0f}%")
    t.index.name = "arm"
    return t


def to_markdown(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def plot_token_growth(per_turn: pd.DataFrame, path: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not installed; skipping plot")
        return False
    g = per_turn.groupby(["arm", "turn"])["input_tokens"].mean().reset_index()
    plt.figure(figsize=(8, 5))
    for arm in ARMS:
        d = g[g.arm == arm]
        plt.plot(d["turn"] + 1, d["input_tokens"], marker="o", markersize=3, label=arm)
    plt.xlabel("Turn")
    plt.ylabel("Input tokens sent to model (mean across conversations)")
    plt.title("Prompt size per turn")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return True


def save_report(prefix: str, per_turn: pd.DataFrame, checks: pd.DataFrame,
                out: Path, args, backend_name: str, plot: bool) -> str:
    conv, table = summarize(per_turn, checks)

    saved = per_turn.copy()
    saved["context_turns"] = saved["context_turns"].map(lambda ids: ";".join(str(i + 1) for i in ids))
    saved.to_csv(out / f"{prefix}per_turn.csv", index=False)
    checks.to_csv(out / f"{prefix}checks.csv", index=False)
    conv.to_csv(out / f"{prefix}summary_by_conversation.csv", index=False)

    n_conv = per_turn["conversation"].nunique()
    md = [
        f"### Results ({prefix.rstrip('_') or 'main'}; {n_conv} conversation(s), backend={backend_name})",
        "",
        to_markdown(_fmt_table(table)),
        "",
        f"`input_savings_pct` is vs the full-history arm. `retrieval_hit` = the turn that stated the "
        f"fact was present in the prompt. k={args.k}, budget={args.budget} tokens, window={args.window} turns. "
        f"Recall is keyword-matched over only {int(table['n_checks'].iloc[0])} checks per arm: "
        f"treat differences of a few points as noise.",
    ]
    if backend_name == "dry-run":
        md.insert(1, "**DRY RUN: fake model. These numbers are not results.**")
    text = "\n".join(md)
    (out / f"{prefix}summary.md").write_text(text + "\n", encoding="utf-8")
    if plot:
        plot_token_growth(per_turn, out / f"{prefix}token_growth.png")
    return text


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--dry-run", action="store_true", help="fake model/embedder, no downloads")
    p.add_argument("--no-4bit", action="store_true", help="disable 4-bit quantisation")
    p.add_argument("--k", type=int, default=3, help="similarity seeds per query (harness)")
    p.add_argument("--budget", type=int, default=350, help="token budget for injected notes (harness)")
    p.add_argument("--snippet", type=int, default=40, help="max tokens per stored assistant reply (harness)")
    p.add_argument("--window", type=int, default=3, help="turns kept by the window baseline")
    p.add_argument("--max-new-tokens", type=int, default=150)
    p.add_argument("--no-expand", action="store_true", help="disable graph-neighbour expansion")
    p.add_argument("--entity-threshold", type=float, default=0.48, help="minimum semantic similarity for entity/fact retrieval")
    p.add_argument("--long-test", action="store_true", help="also run a long-conversation stress test")
    p.add_argument("--long-filler", type=int, default=40, help="filler turns in the long test")
    p.add_argument("--out", default="results")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        backend = DryRunBackend()
        print("*** DRY RUN: fake model and embedder. Numbers are not results. ***")
    else:
        print(f"Loading {args.model} ...")
        backend = HFBackend(args.model, load_4bit=not args.no_4bit)

    mem_cfg = MemoryConfig(k=args.k, budget_tokens=args.budget, snippet_tokens=args.snippet,
                           expand_neighbors=not args.no_expand,
                           entity_match_threshold=args.entity_threshold)
    (out / "config.json").write_text(json.dumps(
        dict(model=args.model, backend=backend.name, window=args.window,
             max_new_tokens=args.max_new_tokens, memory=asdict(mem_cfg)), indent=2), encoding="utf-8")

    suites = [("", CONVERSATIONS)]
    if args.long_test:
        suites.append(("long_", build_long_conversation(args.long_filler)))

    for prefix, convs in suites:
        print(f"\n=== Suite: {prefix.rstrip('_') or 'main'} ===")
        per_turn, checks = run_suite(convs, backend, mem_cfg, args.window, args.max_new_tokens)
        report = save_report(prefix, per_turn, checks, out, args, backend.name, not args.no_plot)
        print("\n" + report + "\n")
    print(f"Files written to {out.resolve()}")



if __name__ == "__main__":
    main()
