# 📓 Learning Log

Dated session entries, newest first.

<!-- Entry format:
## YYYY-MM-DD
**Learned:** …
**Confused by:** …
**Next:** …
-->

## 2027-01-02
**Learned:**
- Started the LevelUp Labs AI System Design Bootcamp: [Lecture 1 — AI Concepts Every AI Engineer Should Know](levelup-labs/week-1/L1.md) — 70 years of AI in five eras, all through one airline support example; training vs inference, features and weights, prompt vs context, and agent = model + harness.

**Confused by:** —

**Next:** Take the Lecture 1 quiz; then Lecture 2 on LLMs (tokens, Transformer, context windows).

## 2027-01-02
**Learned:**
- [CME295 Lecture 1, tokenization](standford/stanfordcme295transformers&llms%7Cautumn2026%7Clecture1-transformers/01-transformers.md) — my own pros and cons for word, character and subword level; out-of-vocabulary; model complexity grows with sequence length; how BPE handles words it has never seen.
- Special tokens: dedicated tokens for things that aren't ordinary text; `[UNK]` stands for any out-of-vocabulary piece (`tedi bear` → `[UNK]` `bear`).
- `[BOS]` starts generation, `[EOS]` ends it, `[PAD]` fills short sentences so a batch forms an even grid. Names are not universal.

**Confused by:**
- "does not leverage root of word (bear - bears (but please check if its right example)" → yes, it is the lecturer's own example.
- "model complexity is function (fn) of sequence lenght" → more tokens means more computation; see section 2.
- "explaing padding properly as its confusing" → it only makes sense for several sentences processed together; see section 2.

**Next:** Word representation: one-hot and Word2vec.

## 2026-12-30
**Learned:**
- [BPE in simple terms](standford/stanfordcme295transformers&llms%7Cautumn2026%7Clecture1-transformers/01-transformers.md) — start from letters, find the most frequent pair in the training data ("an idea, an amazing course" → `an`), add it as a new token, repeat until the desired vocabulary size.

**Confused by:** —

**Next:** Continue Lecture 1 with special tokens and word representation.

## 2026-12-28
**Learned:**
- [CME295 Lecture 1](standford/stanfordcme295transformers&llms%7Cautumn2026%7Clecture1-transformers/01-transformers.md) — the different ways of tokenizing text: word, subword, character; a worked BPE example; WordPiece, Unigram and byte-level.

**Confused by:** —

**Next:** Continue Lecture 1 with word representation (one-hot, Word2vec).

## 2026-12-27
**Learned:**
- [CME295 Lecture 1](standford/stanfordcme295transformers&llms%7Cautumn2026%7Clecture1-transformers/01-transformers.md) — corpus and training corpus: the text a tokenizer and a model learn from, and how it shapes what the model is good at.

**Confused by:**
- "training corpus and corpus in general but in context of AI" → see the background section.

**Next:** Continue Lecture 1 from tokenization into word representation.

## 2026-12-26
**Learned:**
- Started the Stanford CME295 video course: [Lecture 1 — Transformers](standford/stanfordcme295transformers&llms%7Cautumn2026%7Clecture1-transformers/01-transformers.md) — tokenization → Word2vec → RNN/LSTM → self-attention → the full encoder-decoder Transformer, with diagrams and a worked translation example. Checked against the video transcript: added BPE steps, matrix shapes, the clock intuition for positions, and the in-class Q&A.
- Basics behind it, same note: what a model, its parameters and a vocabulary are; how a token becomes a vector, and how the vocabulary changes sequence length.

**Confused by:**
- "it also mentioned Model dont understand text. But didnt explained or introduced what is Model?" → answered in the note's background section.
- "how does a vocabulary looks like - is it a dataset or table or what" → a fixed token ↔ ID list; see section 2 of the note.
- "how does a model looks like for someone curious and heard model houndred of times" → files on disk, mostly one big file of numbers; see the background section.
- "out of vocabulary? what does it mean, how it impacts etc" → text with no matching token; see section 2.

**Next:** Finish watching Lecture 1 and add my own questions; then Lecture 2.

## 2026-11-12
**Learned:**
- [Decoding](chapter-01/llms/06-decoding.md) — the algorithm around the model that turns per-token probabilities into text. Deterministic (greedy, beam search, contrastive search) vs stochastic (temperature, top-k, top-p, min-p, typical); repetition penalties, logit bias, stop sequences; constrained decoding for guaranteed-valid JSON/tool calls; best-of-N & self-consistency; speculative decoding for speed.

**Confused by:** —

**Next:** Try each decoding method on a small model with Hugging Face `generate`; test structured outputs for an agent's tool calls; compare self-consistency vs a single reasoning-model call.

## 2026-11-07
**Learned:**
- [Parameters, hyperparameters & sampling](chapter-01/llms/04-parameters.md) — weights & biases are the learned numbers that *are* the model; hyperparameters are set by humans for training; temperature / top-k / top-p only change how the next token is picked at inference.
- [Fine-tuning & PEFT](chapter-01/llms/07-fine-tuning-peft.md) — full fine-tuning vs PEFT, adapter layers, LoRA (`W + B·A`), QLoRA, and a full PEFT example: base model + JSONL dataset in → small adapter file out.
- [Knowledge distillation](chapter-01/llms/08-distillation.md) — a small student model trained to imitate a big teacher; cheaper, faster, runs locally. Anyone can do it (teacher-generated data + LoRA); useful for agents (distilled tool-calling, routing, sub-agents).

**Confused by:**
- "How parameters come in the picture of AI users or agents, or is it only useful for model training?"
- "Can [distillation] be used by normal person? … or is it just for specific use case like model child model training, or can it be used on agent development?"

**Next:** Run a small LoRA fine-tune on Colab; try distilling a small model for one narrow task; compare it against few-shot prompting on the same task; explore RAG.

## 2026-11-05
**Learned:**
- [Inference — the basics](chapter-01/llms/05-inference.md) — training vs inference, prefill & decode, KV cache, sampling (temperature, top-p), TTFT & tokens/sec, per-token cost, API vs self-hosted vs local, quantization.
- [In-context learning](chapter-01/prompting/01-in-context-learning.md) — learning from examples in the prompt without changing weights, zero/one/few-shot, ICL vs fine-tuning, few-shot best practices.

**Confused by:** —

**Next:** Try local inference with Ollama; compare zero-shot vs few-shot on the same task; chain-of-thought prompting.

## 2026-11-04
**Learned:**
- Set up this learning journal — notes by topic, a session log, and an auto-maintained index.
- [Tokenization best practices](chapter-01/llms/01-tokenization.md) — vocabulary size trade-offs, special tokens, fertility, number splitting, code tokenization.
- [Transformers — the basics](chapter-01/llms/03-transformers.md) — what a transformer is, its role in LLMs, self-attention (Q/K/V), encoder vs decoder variants.
- [Embeddings — the basics](chapter-01/llms/02-embeddings.md) — vectors of meaning, cosine similarity, static vs contextual, token vs text embeddings, role in RAG.

**Confused by:** —

**Next:** Compare tokenizer fertility on real text; go deeper on attention; explore RAG and vector databases.
