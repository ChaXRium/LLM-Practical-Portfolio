# Lab 03 - Developing a Tiny Transformer Language Model

## Laboratory Session
Lab 03: Building, training and testing a small Transformer on the TinyStories dataset.

## Objective
To understand how a language model works by building one. I wrote the Transformer parts myself in PyTorch (embeddings, masked multi-head attention, feed-forward layers, residual connections, layer normalisation), trained it to predict the next token, measured loss and perplexity, generated stories and tested different model settings.

Code: [Notebook/Lab03_Tiny_Transformer.ipynb](Notebook/Lab03_Tiny_Transformer.ipynb)

**Hardware note:** I ran this on a Windows laptop with **no GPU (CPU only)**. The notebook detected this and automatically used its smaller settings: 3,000 training stories and 500 validation stories, a context length of 128 tokens, an embedding size of 128 and 60 training steps per epoch. The model has 1.33 million parameters, and the main training run of 8 epochs took about 3.5 minutes (209 s). A GPU would allow a larger model and more data, so the Results here are weaker than a full run.

## Tasks and Implementation

### 1. Load and explore the dataset
Loaded `roneneldan/TinyStories` from Hugging Face: 2,119,719 training stories and 21,990 validation stories. I looked at several stories and, using a sample of the first 5,000, measured their length: on average 835 characters and 162 words per story (median 776 characters, 150 words; the longest has 4,123 characters). The stories use very simple words and sentences, with names such as Lily and Tim.

![Setup](Results/01-setup-gpu.png)
![Stories](Results/02-dataset-stories.png)
![Story lengths](Results/03-length-chart.png)

### 2. Preprocess the text
Used a subset of the stories and trained a small byte-level BPE tokenizer with a vocabulary of 4,096 tokens. The test sentence "Once upon a time, a little girl named Lily found a shiny red ball." (66 characters) became 16 tokens. The `Ġ` symbol in the tokens marks a space before the word.

![Tokenizer](Results/04-tokenizer.png)

### 3. Prepare the training data
All stories were joined into one stream of tokens (663,078 training tokens and 102,851 validation tokens). The input is a window of tokens and the target is the same window shifted by one token, so every position learns to predict the next token.

![Training pairs](Results/05-training-pairs.png)

### 4-5. Build the Transformer and initialise it
Token and positional embeddings, masked multi-head self-attention (the mask stops a token from seeing later tokens), feed-forward layers, residual connections and layer normalisation. The loss is cross-entropy and the optimiser is AdamW. Before training, the loss was 8.318, which equals ln(4096). This is what random guessing over 4,096 tokens gives, so it is a good sign that the model was set up correctly.

![Architecture code](Results/06-model-architecture 1.png)
![Architecture result](Results/06-model-architecture2.png)
![Model initialised](Results/07-model-initialised.png)

### 6-7. Train and monitor
Each step does a forward pass, computes the cross-entropy loss, runs backpropagation and updates the weights. Training and validation loss were recorded every epoch.

![Training log](Results/08-training-log.png)
![Loss curves](Results/09-loss-curves.png)

### 8. Evaluate
Validation loss and perplexity.

![Evaluation](Results/10-evaluation-perplexity.png)

### 9. Generate stories
Prompts such as "Once upon a time", and the same prompt with three temperatures.

![Generated stories](Results/11-generated-stories.png)
![Temperature](Results/12-temperature.png)

### 10. Change the model settings
Changed the number of layers, the number of heads and the number of epochs one at a time. These runs were shorter than the main run (36 steps per epoch), so they should only be compared with each other.

![Experiments](Results/13-experiments-table.png)
![Experiment chart](Results/14-experiment-chart.png)
![Experiment chart](Results/14-experiment-chart 1.png)

### 11. Save the model
Saved the weights and configuration in one file (5.6 MB) and the tokenizer in another, then loaded the model again to check it generates the same text.

![Model saved](Results/15-model-saved.png)

The optional Gradio chat window was not done.

### How to run
```
pip install torch datasets tokenizers matplotlib pandas
jupyter notebook Notebook/Lab03_Tiny_Transformer.ipynb
```

## Results and Evidence

Main model (4 layers, 4 heads, 8 epochs):

| Parameters | Train loss | Validation loss | Perplexity |
|---|---|---|---|
| 1.33 M | 3.823 | 3.765 | 43.17 |

Loss during training:

| Epoch | Train loss | Validation loss | Perplexity |
|---|---|---|---|
| 1 | 7.435 | 6.151 | 468.95 |
| 2 | 5.387 | 4.651 | 104.67 |
| 4 | 4.240 | 4.045 | 57.12 |
| 6 | 4.012 | 3.835 | 46.31 |
| 8 | 3.914 | 3.795 | 44.45 |

Experiments (6 epochs each, one change at a time):

| Experiment | Layers | Heads | Epochs | Parameters (M) | Val loss | Perplexity |
|---|---|---|---|---|---|---|
| baseline | 4 | 4 | 6 | 1.33 | 4.268 | 71.37 |
| 1 layer | 1 | 4 | 6 | 0.74 | 4.314 | 74.71 |
| 2 layers | 2 | 4 | 6 | 0.94 | 4.254 | 70.35 |
| 6 layers | 6 | 4 | 6 | 1.73 | 4.281 | 72.28 |
| 1 head | 4 | 1 | 6 | 1.33 | 4.231 | 68.79 |
| 8 heads | 4 | 8 | 6 | 1.33 | 4.254 | 70.39 |
| short training | 4 | 4 | 2 | 1.33 | 5.763 | 318.38 |

## Observations
**Training.** The loss started at 8.318 (random guessing) and the validation perplexity fell from 469 after the first epoch to 44 after the eighth. The loss was still going down slowly at the end, so the model had not finished learning. In total it saw about 2 million tokens (480 steps x 32 sequences x 128 tokens), which is only around three passes over the 663,000 training tokens.

The validation loss (3.765) was slightly lower than the training loss (3.823), so there was no sign of overfitting. This is plausible because the model was still improving and was trained with dropout, but I did not test it further.

**Experiments.** The only setting with a large effect was training length: 2 epochs gave a perplexity of 318, but 6 epochs gave 71. The differences between 1, 2, 4 and 6 layers and between 1, 4 and 8 heads were small (perplexity 68.8 to 74.7). The best result was the model with 1 head (68.79), and the 1-layer model was the weakest. Each setting was run once, so I cannot tell whether these small differences are real or just random variation. I think the model was too short on training for the extra layers or heads to matter, but I did not test this.

**Generated text.** The stories look like TinyStories on the surface: they start "Once upon a time" or "One day", use names like Lily, Tim, Ben and Mom, and use very simple words. But the sentences do not make sense and the stories have no plot. The temperature changed the style as expected: at 0.3 the text repeats itself ("She was so happy. She was very happy."), at 0.8 it is mixed up but readable in places, and at 1.3 it is close to random words. Some outputs contain odd characters such as "â€". I think they come from curly quotation marks in the dataset being split into byte-level tokens, but I did not investigate.

**Mechanisms that improve performance** (from how the model is built; I did not run experiments that remove them):
- The causal mask in self-attention lets training match left-to-right generation.
- Multiple heads let the model look at several relations at once.
- Residual connections and layer normalisation keep training stable in deeper networks.
- Positional embeddings add word order, which attention alone ignores.
- Tying the input and output embeddings reduces the number of parameters.
- Dropout, weight decay and gradient clipping help against overfitting and unstable updates, and the warm-up and cosine learning rate make training smoother.

**Challenges.** There was no GPU, so I used the small CPU settings. Hugging Face showed warnings about unauthenticated requests and about symlinks on Windows when downloading the dataset; they did not stop anything.

**Limits.** A 1.33M-parameter model trained for 3.5 minutes on 3,000 stories cannot write coherent stories. More data, a larger model and a GPU would be needed.

## Learning Outcomes
- How each part of a Transformer works and why the causal mask is needed.
- How next-token prediction, cross-entropy loss and perplexity are connected, and that a loss of ln(vocabulary size) is the starting point for random guessing.
- How to train a model: batches, optimiser, learning rate schedule, validation.
- That training length mattered much more than the number of layers or heads in my runs.
- How temperature changes generated text.
- How to save and reload a model.

## References
- Vaswani, A. et al. (2017) 'Attention is all you need', *NeurIPS*.
- Radford, A. et al. (2019) *Language models are unsupervised multitask learners*. OpenAI.
- Eldan, R. and Li, Y. (2023) 'TinyStories: how small can language models be and still speak coherent English?', *arXiv:2305.07759*.
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
