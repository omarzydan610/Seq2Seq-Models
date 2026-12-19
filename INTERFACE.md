# Lab 3: Interface for the models

`lab3.ipynb` already has the data, batching, training loop, checkpoints, beam search, BLEU and the live demo.
Your model only needs to follow the interface below to work with all of it.

---

## 0. Work split

### Person 1: Data, training and evaluation (done, in `lab3.ipynb`)
- Data loading, BPE tokenization and max-length handling, plus padded batches.
- A training loop that works for both models, with a loss that ignores padding.
- Saving and loading checkpoints, including resuming training.
- Beam search decoding that works for both models.
- BLEU on the test set and the final comparison table.
- Live demo for the discussion.

### Person 2: Transformer model (implemented in section 11 of `lab3.ipynb`)
- Embedding layer: token embeddings plus learned positional embeddings.
- Vectorized multi-head attention with padding masks and a causal mask. It covers encoder self-attention, decoder causal self-attention and cross-attention. `nn.MultiheadAttention` and `F.scaled_dot_product_attention` are not allowed.
- Encoder layer and decoder layer, built from feed-forward, residual connections and LayerNorm.
- The full model in one class, with the output projection tied to the decoder embeddings.
- Attention modules save their weights so they can be plotted (see rule 6).
- Hyperparameter experiments for the Transformer and its section of the report.

### Person 3: LSTM model + attention visualization
- Bidirectional LSTM encoder.
- Linear projections that set the decoder's initial hidden and cell states.
- Additive (Bahdanau) attention with padding mask.
- Decoder step and output layer. The output layer combines the hidden state, the context vector and the previous token's embedding.
- Hyperparameter experiments for the LSTM and its section of the report.
- Attention heatmaps for both models.

### Timeline (due 15/12)
- **9–10/12:** Agree on this interface. Data pipeline ready.
- **10–12/12:** Persons 2 and 3 build their models. First training run with the baseline hyperparameters.
- **13–14/12:** Experiments, BLEU evaluation, attention plots, report.
- **14/12:** Walkthrough session. Each person explains their code to the other two, because the live discussion can ask anyone about any part.

---

## 1. Data setup

The data is already in the repo, so there's nothing to download:

```
Lab3/
├── lab3.ipynb
└── data/
    ├── parallel_en_fr_corpus/   (train / validation / test, columns: text_fr, text_en)
    ├── tokenizer_fr/
    └── tokenizer_en/
```

On Colab, clone the repo, or change `DATA_PATH`, `FR_TOKENIZER_PATH` and `EN_TOKENIZER_PATH` in the Settings cell.

What the data looks like:
- **Size:** 8,701 train, 485 validation and 486 test sentence pairs.
- **Vocab:** 3,200 tokens for each language. Special ids are the same in both: `<s>` = 1, `</s>` = 2, `<pad>` = 3.
- **Text is already cleaned:** lowercase, no accents, no apostrophes, only `a-z` and `. ! ?` split by spaces, e.g. `il n est plus ce qu il etait .`
  `translate()` cleans typed input the same way with `clean_french()`.
- **Decoding:** the tokenizers mark each word start with `▁` and have no decoder. Use `ids_to_english(ids)` to get text, **not** `en_tok.decode` (it leaves the `▁` in).

## 2. Variables you can use

Run the notebook up to section 9, then these exist:

| Name | Meaning |
|---|---|
| `SRC_VOCAB` | French vocab size (encoder embedding size) |
| `TGT_VOCAB` | English vocab size (decoder embedding and output size) |
| `SRC_PAD` | `<pad>` id in French. Use it for the encoder padding mask. |
| `TGT_PAD` | `<pad>` id in English |
| `TGT_BOS`, `TGT_EOS` | `<s>` and `</s>` ids in English |
| `MAX_LEN` | 32. Size of the positional embedding table. |
| `device` | `"cuda"`, `"mps"` or `"cpu"` |

Every sentence is `<s> tokens </s>`, at most `MAX_LEN` tokens, and padded with `<pad>` at the end.

## 3. Shapes

| Tensor | Shape | Notes |
|---|---|---|
| `src` | `(B, n)` | French ids, `n ≤ MAX_LEN`, padded with `SRC_PAD` |
| `tgt_in` | `(B, t)` | English ids starting with `<s>`, `t ≤ MAX_LEN - 1`, may contain `TGT_PAD` |
| logits | `(B, t, TGT_VOCAB)` | raw scores, **no softmax** |

## 4. The three methods your model must have

```python
class MyModel(nn.Module):
    def encode(self, src):
        # src: (B, n)
        # returns `memory`: anything the decoder needs (tensor, tuple, ...)
        ...

    def decode(self, tgt_in, memory, src):
        # tgt_in: (B, t), memory from encode(src), src: (B, n) (to build the padding mask)
        # returns logits: (B, t, TGT_VOCAB)
        ...

    def forward(self, src, tgt_in):
        memory = self.encode(src)
        return self.decode(tgt_in, memory, src)
```

How the notebook calls them:
- **Training:** `logits = model(src, tgt_in)`. Loss is computed against `tgt[:, 1:]` and ignores `TGT_PAD`.
- **Beam search:** calls `memory = model.encode(src)` once (with `src` repeated `beam_size` times), then calls `model.decode(beams, memory, src)` at every step with the **whole prefix** so far. It only uses `logits[:, -1, :]`.

## 5. Rules

1. **`decode` must be causal.** The output at position `i` can only depend on `tgt_in[:, :i+1]`.
   - Transformer: causal mask in decoder self-attention.
   - LSTM: this is automatic. Run the LSTM over the whole `tgt_in` starting from the initial state built from `memory`. Don't keep hidden states between calls.
2. **Ignore padding.** Build the mask from `src == SRC_PAD`.
   - In attention, set the scores of padded positions to a large negative value before the softmax.
   - **LSTM encoder:** the final hidden states must not include the padding. Otherwise the same sentence gives a different translation depending on how much padding it had in its batch: during training it's padded, during beam search it isn't. Use `nn.utils.rnn.pack_padded_sequence` with the real lengths, `(src != SRC_PAD).sum(dim=1)`, before the Bi-LSTM. We saw this bug with `DummyModel`, which ignores padding on purpose to stay short.
3. **Return raw logits.** `CrossEntropyLoss` and beam search apply the softmax themselves.
4. **Don't change `memory` inside `decode`.** Beam search reuses the same `memory` at every step.
5. **Batch size can be anything.** `B` is 32 in training and `beam_size` in beam search.
6. **Save attention weights for the plots.** Inside `decode`, store the encoder–decoder attention as `self.attention_weights`:
   - Transformer: cross-attention of the last decoder layer, `(B, heads, t, n)`
   - LSTM: additive attention, `(B, t, n)`

   Person 3 reads it like this:
   ```python
   model(src, tgt_in)
   weights = model.attention_weights
   ```

## 6. Using the notebook

```python
model = MyModel(...)

# train: saves checkpoints/<name>_last.pt every epoch and checkpoints/<name>_best.pt for the best validation loss
history = train(model, "transformer", epochs=10, lr=1e-3)
plot_history(history, "Transformer")

# continue training after a disconnect
history = train(model, "transformer", epochs=10, lr=1e-3, resume=True)

# load the best weights
load_checkpoint("checkpoints/transformer_best.pt", model)

# evaluate
print(translate(model, "Je suis étudiant.", beam_size=5))
print(compute_bleu(model, "test", beam_size=5))                     # full test set
print(compute_bleu(model, "validation", beam_size=5, max_sentences=200))  # quick check

# live demo for the discussion
live_demo(model)
```

**Hyperparameter experiments:** give every run its own name so the checkpoints don't overwrite each other, e.g. `train(model, "transformer_h64", ...)`. Record the best validation loss and the BLEU of each run for the report.

`DummyModel` in section 10 is a small working example of this interface.

## 7. Reproducing the Transformer results

Run sections 1–9 for the shared functions, then section 11. The dummy model in section 10 is optional. Section 11 checks causality, padding, shared weights and reuse of encoder outputs before training.

Section 11.4 runs all three configurations. It resumes each run from its last checkpoint if available. Completed runs skip training and recompute validation BLEU with the best weights.

| Run | Change from the baseline |
|---|---|
| `transformer` | Baseline with hidden size 32, feed-forward size 128 and four heads |
| `transformer_h64` | Increase hidden size to 64 |
| `transformer_heads2` | Reduce the head count to two |

Section 11.5 selects the model with the highest validation BLEU and computes test BLEU. Section 12.5 plots its attention. Section 14 starts an interactive translation prompt. Enter an empty line to finish, or skip that section for unattended runs.

Git ignores checkpoints. To skip training on Colab, upload both `_best.pt` and `_last.pt` files for each run to `checkpoints/` before running section 11.4.
