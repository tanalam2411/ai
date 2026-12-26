# CME295 Lecture 1 — Transformers

> **Date:** 2026-12-26 · **Updated:** 2026-12-26 · **Source:** Stanford CME295 (Afshine & Shervine Amidi), Autumn 2026, Lecture 1 — [video](https://www.youtube.com/watch?v=114i2Kz-LZA) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture1.pdf)

**The lecture in one line:** computers need text as numbers, and each method here fixes a weakness of the one before it, ending at the Transformer.

```mermaid
flowchart LR
    A["One-hot<br/>no meaning"] --> B["Word2vec<br/>meaning, but no context or order"]
    B --> C["RNN / LSTM<br/>order, but slow and forgetful"]
    C --> D["Attention, 2014<br/>direct links to the input"]
    D --> E["Transformer, 2017<br/>attention replaces recurrence"]
```

## Watch Guide

Timestamps are approximate (from a third-party summary of the video).

| Time | Topic | Section |
|---|---|---|
| 0:00 | Course intro and logistics | – |
| 16:00 | From RNNs to the agentic era | [1](#1-how-we-got-here) |
| 20:00 | Tokenization, special tokens | [2](#2-tokenization) |
| 37:30 | One-hot, Word2vec | [3](#3-word-representation) |
| 46:00 | Context, RNNs, vanishing gradients | [4](#4-rnns-and-lstms) |
| 56:30 | Self-attention, Q / K / V | [5](#5-self-attention) |
| 1:12:00 | Encoder and decoder | [6](#6-transformer-architecture) |
| 1:22:00 | Masking, multi-head, other tricks | [7](#7-the-tricks-that-make-it-work) |
| near the end | End-to-end translation example | [8](#8-end-to-end-example) |

## Key Concepts
- **Token** — the unit of text a model reads (word, subword or character).
- **Embedding** — a learned vector that represents a token.
- **Hidden state** — an RNN's running summary of what it has read so far.
- **Self-attention** — each token builds its new vector as a weighted average over all tokens.
- **Query / Key / Value** — what I'm looking for / what I can be matched on / what I pass on.
- **Encoder** — computes meaningful, context-aware embeddings of the input.
- **Decoder** — generates the output one token at a time.
- **Causal mask** — stops a token from seeing future tokens.

## Explanation

### 1. How we got here

```mermaid
timeline
    2010s : Task-specific NLP models : sentiment, translation, entity recognition
    2017 : Attention Is All You Need : the Transformer
    2022 : ChatGPT : conversational era
    Now : Claude Code, Cursor, Codex, Antigravity : agentic era
```

Common NLP task shapes:

| Shape | Output | Example |
|---|---|---|
| Classification | one label | sentiment |
| Multi-classification | many labels | named entity recognition |
| Generation | new text | translation |

### 2. Tokenization

Running example: *"A cute teddy bear is reading."*

| Level | Split | 🙂 | 😢 |
|---|---|---|---|
| **Word** | `teddy` `bear` `reading` | simple, interpretable | out-of-vocabulary (OOV) risk, large vocabulary, ignores word roots |
| **Subword** | `ted` `##dy` `read` `##ing` | reuses roots, learned from data | extra work, depends on the training corpus |
| **Character** | `t` `e` `d` `d` `y` | handles typos and casing, small vocabulary | long sequences so slow, units carry little meaning |

**The trade-off:** smaller units give a smaller vocabulary but longer sequences. Subword is the middle ground, and it is what most LLMs use (e.g. BPE).

**Special tokens** (names vary by model):

| Token | Meaning |
|---|---|
| `[UNK]` | unknown, not in the vocabulary |
| `[BOS]` / `[EOS]` | beginning / end of sequence |
| `[PAD]` | filler so sequences in a batch have equal length |

```text
[BOS] What a cute teddy bear ! [EOS] [PAD] [PAD] [PAD]
```

### 3. Word representation

**One-hot:** a vector of size V with a single 1. Any two different words are orthogonal, so their similarity is always 0: "cat" is no closer to "dog" than to "car".

**Word2vec (2013):** train a small network on a *proxy task*, then keep its hidden layer as the embeddings. We don't care about the predictions themselves.

```mermaid
flowchart LR
    I["Input: one-hot<br/>size V<br/>1, 0, 0, 0, 0, 0"] --> H["Hidden: embedding<br/>size d<br/>0.2, 0.9"]
    H --> O["Output: probabilities<br/>size V<br/>0.2, 0.4, 0.1, ..."]
    O -. "compare with the true word, update weights" .-> H
```

Two proxy tasks:

```mermaid
flowchart LR
    subgraph CBOW["CBOW: context predicts the word"]
        direction LR
        a1["cute"] --> t1["teddy"]
        a2["bear"] --> t1
    end
    subgraph SG["Skip-gram: word predicts its context"]
        direction LR
        t2["teddy"] --> b1["cute"]
        t2 --> b2["bear"]
    end
```

**What is still missing**
- **Context:** "bank" gets one vector, whether it's a river bank or a money bank.
- **Order:** "dog chased cat" and "cat chased dog" look the same if you average the vectors.

### 4. RNNs and LSTMs

An RNN reads one token at a time and passes a **hidden state** forward, so order now matters.

```mermaid
flowchart LR
    h0(["a0"]) --> R1["RNN"] -- "a1" --> R2["RNN"] -- "a2" --> R3["RNN"] -- "a3" --> R4["RNN"]
    x1["A"] --> R1
    x2["cute"] --> R2
    x3["teddy bear"] --> R3
    x4["is"] --> R4
    R1 --> y1["cute"]
    R2 --> y2["teddy bear"]
    R3 --> y3["is"]
    R4 --> y4["reading"]
```

**Two problems**
1. **Vanishing gradients:** the training signal is multiplied at every step back in time. With factors below 1 it fades: `0.9^50 ≈ 0.005`. Early words barely influence learning.
2. **Slow:** step 4 has to wait for step 3, so a sequence can't be processed in parallel.

**LSTM (1997)** adds a cell state `c` with gates that decide what to forget, update and output. It remembers longer, but is still sequential.

| Method | Pros | Cons |
|---|---|---|
| Word2vec | simple, intuitive embeddings | no order, not context-aware |
| RNN / LSTM | order matters, best results at the time | vanishing gradients, slow |

**Attention (2014)** began as an add-on for translation. Older seq2seq models squeezed the whole sentence into one vector and forgot parts of it. Attention lets the decoder look straight back at the relevant input words:

```mermaid
flowchart BT
    A["A"] -.-> L["next word: lit"]
    B["cute"] -.-> L
    C["teddy bear"] -.-> L
    D["is"] --> L
    E["reading"] ==> L
```

### 5. Self-attention

The Transformer's step: drop the recurrence and let tokens attend to each other directly.

**Analogy:** a library search. Your *query* is compared with each book's *key* (its label), and you take away a blend of the *values* (contents), mostly from the best matches.

```mermaid
flowchart TB
    Q["Query of 'teddy bear'"] --> S["1. Dot product with every key"]
    K["Keys of all tokens"] --> S
    S --> D["2. Divide by √d_k"]
    D --> F["3. Softmax: weights that sum to 1"]
    F --> W["4. Weighted average of values"]
    V["Values of all tokens"] --> W
    W --> N["New context-aware vector for 'teddy bear'"]
```

All tokens at once, as matrices:

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

| Piece | Why |
|---|---|
| `Q`, `K`, `V` | the input multiplied by learned matrices `W_Q`, `W_K`, `W_V` |
| `QKᵀ` | every query against every key: an n × n score table |
| `√d_k` | stops large scores from pushing softmax into a region with tiny gradients |
| softmax | turns each row into weights that sum to 1 |

**Tiny worked example**, one query and three keys, `d_k = 4`:

```text
scores q·k       [1,    2,    4   ]
÷ √4 = 2         [0.5,  1,    2   ]
softmax          [0.14, 0.23, 0.63]
output           0.14·v1 + 0.23·v2 + 0.63·v3
```

**Why it wins:** any two tokens are one step apart (no fading over distance), and it is matrix multiplication, which GPUs do in parallel. The price is an n × n table, so cost grows quadratically with length.

### 6. Transformer architecture

Built for translation: the encoder reads English, the decoder writes French.

```mermaid
flowchart BT
    subgraph ENC["ENCODER, N layers: compute meaningful embeddings"]
        direction BT
        E1["Multi-head self-attention"] --> E2["Add & Norm"] --> E3["Feed-forward"] --> E4["Add & Norm"]
    end
    subgraph DEC["DECODER, N layers: generate next token"]
        direction BT
        D1["Masked multi-head self-attention"] --> D2["Add & Norm"] --> D3["Cross-attention"] --> D4["Add & Norm"] --> D5["Feed-forward"] --> D6["Add & Norm"]
    end
    IN["Input embedding + position"] --> E1
    OUT["Output embedding + position, starts at BOS"] --> D1
    E4 -- "Keys and Values" --> D3
    D6 --> LIN["Linear"] --> SM["Softmax over V words"]
```

**Three kinds of attention, same formula:**

| Where | Q from | K, V from | Can see |
|---|---|---|---|
| Encoder self-attention | input | input | the whole input |
| Decoder masked self-attention | output so far | output so far | past tokens and itself |
| Cross-attention | decoder | **encoder** | the whole input |

**Positional encoding:** attention by itself ignores order, so position information is added to each embedding. It can be learned or hardcoded. With the hardcoded sine/cosine version, nearby positions get similar vectors.

**Feed-forward network:** processes each token separately after attention has mixed them. Attention = tokens *talk*; feed-forward = each token *thinks*.

**Parameters to recognise** (values from the original paper):

| Symbol | Meaning | Paper |
|---|---|---|
| `V` | vocabulary size | ~37k |
| `d_model` | embedding size | 512 |
| `N` | stacked layers | 6 |
| `h` | attention heads | 8 |
| `d_k`, `d_v` | key / value size per head | 64 |
| `d_FF` | feed-forward hidden size | 2048 |

### 7. The tricks that make it work

| Trick | Idea | Benefit |
|---|---|---|
| **Multi-head attention** | run several attentions in parallel, concatenate, project with `W_O` | each head can learn a different relation, like filters in a CNN |
| **Masking** | hide future tokens | training can process all positions at once without cheating |
| **Residual connection** | output = input + layer(input) | gradients flow through deep stacks |
| **Layer norm** | keep activations on a consistent scale | faster, more stable training |
| **Dropout** | randomly switch off units in training | better generalization |
| **Label smoothing** | soften the "100% correct" target | less overconfidence, better accuracy and BLEU |

**Multi-head attention**

```mermaid
flowchart LR
    X["Embeddings"] --> H1["Head 1<br/>own W_Q, W_K, W_V"]
    X --> H2["Head 2"]
    X --> H3["Head h"]
    H1 --> C["Concatenate"]
    H2 --> C
    H3 --> C
    C --> O["Multiply by W_O"]
```

**Causal mask** (✅ can see, ❌ hidden). ❌ scores are set to −∞ so softmax gives them weight 0:

| | `[BOS]` | Un | ours | mignon |
|---|---|---|---|---|
| **`[BOS]`** | ✅ | ❌ | ❌ | ❌ |
| **Un** | ✅ | ✅ | ❌ | ❌ |
| **ours** | ✅ | ✅ | ✅ | ❌ |
| **mignon** | ✅ | ✅ | ✅ | ✅ |

**Label smoothing**, where $u(k)$ is a uniform distribution over the words:

$$
q'(k|x) = (1-\epsilon)\,\delta_{k,y} + \epsilon\,u(k)
$$

With 5 words and ε = 0.1, the target `[0, 1, 0, 0, 0]` becomes `[0.02, 0.92, 0.02, 0.02, 0.02]`.

### 8. End-to-end example

*"A cute teddy bear is reading."* → *"Un ours en peluche mignon lit."*

**Encoder, runs once:**

```mermaid
flowchart LR
    A["Tokenize<br/>add BOS, EOS"] --> B["Embedding<br/>+ position"] --> C["Self-attention<br/>× h heads"] --> D["Feed-forward"] --> E["Context-aware<br/>embeddings"]
    D -. "repeat for N layers" .-> C
```

**Decoder, runs once per output token:**

```mermaid
sequenceDiagram
    participant E as Encoder output
    participant D as Decoder
    participant S as Softmax
    D->>D: read [BOS]
    E->>D: keys and values
    D->>S: vector for the next position
    S-->>D: highest probability is "Un"
    D->>D: read [BOS] Un
    E->>D: same keys and values
    D->>S: vector for the next position
    S-->>D: "ours en peluche"
    Note over D,S: repeat until [EOS]
```

## Check Yourself

<details><summary>Why is one-hot encoding not enough?</summary>
All different words are orthogonal, so the vectors say nothing about similarity.
</details>

<details><summary>Which two RNN problems does self-attention address?</summary>
Long-range dependencies (any two tokens connect directly) and slow sequential computation (it runs in parallel).
</details>

<details><summary>Why divide by √d_k?</summary>
Dot products grow with dimension. Large scores make softmax almost one-hot, where gradients are tiny.
</details>

<details><summary>In cross-attention, where do Q, K and V come from?</summary>
Q from the decoder; K and V from the encoder output.
</details>

<details><summary>Why does the Transformer need positional encoding when an RNN doesn't?</summary>
An RNN reads in order. Attention sees all tokens at once with no built-in notion of order.
</details>

## Further Reading
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) — the Transformer
- [Bahdanau et al.](https://arxiv.org/abs/1409.0473) (2014) — the origin of attention
- [Word2vec](https://arxiv.org/abs/1301.3781) (2013) · [Subword units / BPE](https://arxiv.org/abs/1508.07909) (2015)
- [VIP Cheatsheet](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models) — the course's own summary

## Related
- [Tokenization — Best Practices](../../chapter-01/llms/01-tokenization.md)
- [Embeddings — The Basics](../../chapter-01/llms/02-embeddings.md)
- [Transformers — The Basics](../../chapter-01/llms/03-transformers.md)
- [Decoding](../../chapter-01/llms/06-decoding.md) — how the next token is picked from the softmax output
