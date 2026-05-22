# Speaker Script: LLMs in 15 Minutes

Private reference notes for a slow, 15-minute taster talk. Use these as speaking cues, not subtitles. The timed talk uses the 15 main slides. The live training and transformer generation slides are in the main deck but can be skipped quickly; the comparison generation and attention slides are optional backup.

## 1. Opening: What This Is

- Today I am taking one idea from `LIN3076 Computational Linguistics`, a core course for the ESDC programme.
- The promise is simple: I will show what large language models are in 15 minutes.
- Not how to build ChatGPT.
- Not all the mathematics.
- Just the mechanism that makes them feel powerful, and also makes them risky.
- The central message: LLMs are dangerously useful because they are fluent, flexible, and persuasive, while many users remain unaware of how the machine is producing language.
- Small note: GPT Codex 5.5 was used in preparing the interactive page, so the class is also an example of using AI as a production assistant.

## 2. Why Now

- University students are increasingly worried about AI: some about cheating, some about being replaced, many quietly using it every day.
- That fear is a good reason to learn, not a reason to look away.
- Arts and humanities students especially need this vocabulary.
- The better question is: which parts of our work look like predictable text generation, and which parts require judgment, evidence, responsibility, and taste?

## 3. Goal and ILOs

- By the end, students should be able to say three things.
- First, LLMs are statistical language models: they learn patterns from data and use those patterns to predict language.
- Second, a naive n-gram model and a transformer are different ways to calculate next-token probabilities.
- Third, the generative core has limits: it can memorise, infer, and hallucinate.
- This matters because product interfaces hide the generative core behind friendly chat boxes and guardrails.

## 4. LLMs as Next-Token Generators

- Imagine writing an essay word by word, always choosing the most likely next word.
- That sounds too simple, but it is the basic shape of language generation.
- A language model is trained to rank possible next tokens.
- The model repeatedly asks: given everything so far, what token should come next?

## 5. Why That Works at All

- Humans already feel this in ordinary language.
- If I say "to whom it may", many of us expect "concern".
- If I say "This is something we can rely", many of us expect "on".
- We know this because we have seen the phrase before, or seen similar patterns many times.
- A statistical model formalises this intuition.
- The wonder begins when the training data is not one phrase, but billions of texts.

## 6. The Mini Corpus

- Before the models, show the tiny language.
- There are only 20 tokens and 60 short training sentences.
- Only three tokens can begin a sentence: `Jayden,`, `Sis,`, and `Hey,`.
- This makes the corpus inspectable.
- The `Jayden,` start is patterned differently from the other starts, but it now appears only around 18 times in the generated corpus.
- I added a few repeated patterns such as "Jayden, good boy drink water" so low-frequency tokens like good, boy, and more still matter in the tiny dataset.
- This slide lets students see that the models are not learning from hidden knowledge; they are learning from these sentences.

## 7. The Naive Version: N-grams

- A bigram model asks: after this one token, what usually follows?
- In the slide, show every training sentence that contains `let's`, underline it, then highlight the next word.
- The tree has only one lookup row: from `let's` to the next observed word.
- This is why the bigram can say what usually follows `let's`, but cannot use the earlier `Jayden,` start.
- Once the last token is fixed, the lookup table gives the same answer no matter what came earlier.
- This is like repeatedly clicking the first suggestion on a mobile keyboard: locally fluent, but shallow.

## 8. Why N-grams Fail

- Sometimes the important clue is far away.
- Contrast `Jayden, let's drink more water` with `Jayden, don't drink alcohol`.
- In both cases, `Jayden,` is separated from the important drink word.
- A model needs a way to keep the first word active while later words are being predicted.
- N-grams struggle because they only see a short window.
- But the goal is still the same: calculate which next-word candidate works best.
- The question becomes: can we design a better calculation?

## 9. Machine Learning as Error Correction

- In neural language models, words are represented as numbers called embeddings.
- At the beginning, these values are basically random.
- The model guesses the next token, compares it with the actual next token, and adjusts its numbers so the next similar guess is a little better.
- This is not the model writing a grammar book. It is matrix operations moving many connected numbers.

## 10. Transformer and Attention

- The transformer adds a powerful mechanism: attention. Origin: Vaswani et al. (2017), "Attention Is All You Need."
- Our demo is decoder-only, tiny, and implemented with TensorFlow.js in the browser.
- Informally, each token asks other tokens: "How relevant are you to me right now?"
- A word can look back across a sentence and use information at a distance, unlike a bigram.
- Attention gives a useful clue about information flow, though it is not a perfect window into what the model "thinks".
- The key point: a transformer is still a next-token predictor, but with a richer way to use context.

## 11. Live Training Glimpse

- The mini language has 20 tokens and 60 short sentences.
- `Jayden,` is linked with healthier patterns: drink water, study with friends, don't drink juice. The other front tokens can drink either.
- A bigram cannot use the front token once the latest word is `drink`. The transformer can, so it has a chance to learn that `Jayden,` shifts the probabilities.
- Click `Add 5 steps` to show weights moving, or use the next slide to train to steps 5, 10, and 20.
- The loss graph shows prediction error falling with each step: lower means the model's guesses are getting closer to the actual next tokens.
- The parameter heatmap shows where values have shifted from their random start: colour changes mark the model adjusting its internal weights.
- Step 20 is a teaching stop: enough pattern, not a serious optimum.

## 12. Transformer Generation from a Withheld Start

- Now use a start not in the training corpus: `Jayden, let's`.
- The model has seen `Jayden,` patterns and `let's` patterns with other front tokens, but never this exact combination.
- Click through steps 5, 10, and 20; each column shows five deterministic top continuations.
- At early steps the output may be messy; by later steps it may follow the corpus pattern well enough to look like inference.
- The model learns the language and can generate something new, but there is no way to know from generation alone whether it is true that Jayden can drink juice.
- Ask: is the sentence supported by the corpus, a reasonable inference, or a hallucination risk?

## 13. Scale

- The classroom model has 940 trainable parameters.
- That is useful because we can inspect it.
- Frontier systems may involve billions or hundreds of billions of parameters, and exact commercial counts are often not public.
- The scale difference feels less like a bigger box and more like a grain of sand compared with a galaxy.
- That metaphor is not literal physics.
- It is a way to feel the order-of-magnitude jump.
- Tiny correlations can be represented across vast numbers of learned weights.
- But size does not remove the next-token training objective.

## 14. Guardrails

- Large systems do not look like raw next-token generators because many engineering layers are added.
- System prompts tell the model how to behave.
- Retrieval can load outside information into the context.
- Safety filters can block, rewrite, or refuse outputs.
- Tool use can let the system call other software.
- These layers can improve the product a lot.
- But they are wrappers around the generator.
- They steer behaviour; they do not turn fluency into truth.
- So the user still has to ask: where is the evidence?

## 15. Closing: Skills for the Next 40 Years

- Evidence: ask what supports a fluent answer.
- Judgment: decide when prediction is not enough.
- Design: shape tasks, prompts, data, and checks.
- Responsibility: know when a person must stay accountable.
- Computational Linguistics gives English Studies students a vocabulary for all four.
- Final question: when a fluent model speaks, what supports what it says?

## Optional Demo Notes

- Use only if time remains, or record as an appendix.
- The live example is intentionally tiny and is not an LLM.
- It has 20 tokens, 60 short sentences, and 940 trainable parameters.
- The old embedding heatmap only showed one layer because embeddings are visually compact and easy to label. The revised chart is a parameter-block heatmap: token embeddings, position embeddings, attention matrices, feed-forward weights, and output softmax.
- Click `Add 5 steps`, not a large number.
- One step means the model sees the whole tiny corpus once, calculates errors, and updates the learned parameters once.
- Many steps on this tiny corpus are overfitting: the model quickly memorises the corpus rather than learning a broad language.
- The point is to see parameters move and loss fall, not to produce a good model.
- Generated sentences can still be used to discuss memorisation, inference, and hallucination, but this is optional for the taster.
