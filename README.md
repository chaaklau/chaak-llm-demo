# LLMs in 15 Minutes

A static browser slide deck for a LIN3076 English Studies taster class, adapted from the ESDC core course Computational Linguistics. It explains LLMs as statistical next-token generators, then keeps a small interactive transformer demo for illustrating training.

The first dataset is a small artificial English-like toy corpus. The training code reads tokens, sentence templates, generation starts, and evaluation rules from JSON, so another teaching corpus can be added without editing model code. The small transformer is not presented as an LLM; it is a classroom-scale model for revealing the next-token training idea.

## Preview Locally

```bash
python3 -m http.server
```

Then open <http://localhost:8000>.

The slide deck has no build step and is ready for GitHub Pages from the repository root. Use the on-screen arrows, keyboard arrows, or the slide index to move through the 15 main slides. Four optional demo slides remain after the main deck and can be opened from the slide index.

Training is intentionally manual: use `Add 1 step` or `Add 5 steps` on the training slide. One step means the model sees all training examples once, computes next-token errors, and updates its learned parameters once. The following transformer slide uses a withheld `Jayden, let's` start and captures five generations each at steps 5, 10, and 20.

Speaker reference notes are in `SCRIPT.md`.

## Tiny Transformer Shape

The default model has 940 trainable parameters:

- token embeddings: `20 x 8 = 160`
- position embeddings: `8 x 8 = 64`
- one causal self-attention head, Q/K/V/O: `4 x 8 x 8 = 256`
- feed-forward layer: `8 x 16 + 16 + 16 x 8 + 8 = 280`
- output softmax: `8 x 20 + 20 = 180`

Adam keeps extra optimizer state during training, but that is not counted as model parameters.

## Dataset Packs

Datasets are listed in `data/index.json`. Each pack supplies:

- `tokens`
- optional fixed `coreSentences`, always included before weighted sampling
- weighted sentence `templates`
- `sentenceCount`
- `maxSentenceTokens`
- generation prompts and sampling settings
- data-driven evaluation rules for corpus patterns

Add another JSON file beside `data/mini-english-toy.json`, then add it to `data/index.json`.

## Checks

```bash
npm test
```

The smoke tests validate the dataset, confirm it generates 60 short sentences, check the front-token/Jayden pattern, verify that `Jayden, let's` is withheld from training, verify that the bigram model gives identical predictions for starts with the same final token, and confirm generation outputs are evaluable.

## References

- Vaswani et al. (2017), [Attention Is All You Need](https://doi.org/10.48550/arxiv.1706.03762)
- Yuening Jia, [The Transformer model architecture](https://commons.wikimedia.org/wiki/File:The-Transformer-model-architecture.png), CC BY-SA 3.0 / Wikimedia Commons
- [TensorFlow.js](https://github.com/tensorflow/tfjs)
- Alf van Beem, [Zand close-up.JPG](https://commons.wikimedia.org/wiki/File:Zand_close-up.JPG), CC0 / Wikimedia Commons
- R. Williams, the Hubble Deep Field Team, and NASA, [Hubble Deep Field Image](https://science.nasa.gov/asset/hubble/hubble-deep-field-image-at-full-resolution/)
