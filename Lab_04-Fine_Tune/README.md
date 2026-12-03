# Lab 04 - Fine-Tuning an LLM using LoRA / QLoRA

## Laboratory Session
Lab 04: Fine-tuning a small instruction-tuned model with LoRA.

## Objective
To teach a small pre-trained model facts about one topic without retraining the whole model. I fine-tuned a model with LoRA (PEFT) and TRL's `SFTTrainer` on question-and-answer pairs about a made-up computer shop, and compared the original model with the fine-tuned one on the same questions, including questions that were not in the training data.

Code: [notebooks/Lab04_LoRA_FineTuning.ipynb](notebooks/Lab04_LoRA_FineTuning.ipynb)
Dataset: [data/bytebay_qa.jsonl](data/bytebay_qa.jsonl) (42 pairs), test questions: [data/eval_questions.json](data/eval_questions.json)

**Hardware note:** (write what you used. With a GPU the notebook uses Qwen2.5-0.5B-Instruct; without one it uses SmolLM2-360M-Instruct. Say whether you used LoRA or QLoRA and why.)

The shop (ByteBay Computers) is made up, so the original model cannot know its facts.

## Tasks and Implementation

### 1. Install the libraries
![Libraries](screenshots/01-libraries.png)

### 2. Check the GPU
**What GPU did I have?** (answer)

**Why is a GPU useful for fine-tuning?** (answer in your own words)

![GPU check](screenshots/02-gpu-check.png)

### 3. Choose the model
![Model loaded](screenshots/03-model-loaded.png)

### 4. Create the dataset
42 question-and-answer pairs about opening hours, warranty, returns, repairs, delivery, discounts and products, plus 3 examples that teach the model to say when it does not know.

![Dataset](screenshots/04-dataset.png)

### 5. Configure LoRA
Rank 16, alpha 32, dropout 0.05, on the attention and feed-forward layers.

![Trainable parameters](screenshots/05-lora-trainable-params.png)

### 6. Train with SFTTrainer
![Training](screenshots/06-training.png)
![Loss](screenshots/07-loss-plot.png)

### 7. Compare the original and fine-tuned model
Same questions, same settings (no randomness). The questions include ones from the training data, new ones, and ones outside the shop's topic.

![Answers](screenshots/08-answers-base-vs-tuned.png)
![Scores](screenshots/09-score-chart.png)

### 8. Save the adapter
![Saved](screenshots/10-adapter-saved.png)

### How to run
Run the notebook in Google Colab (GPU) or locally. Remove the `#` before `!pip install` in the first code cell.

## Results and Evidence
| Question type | Original model score | Fine-tuned model score |
|---|---|---|
| In training data | | |
| New questions | | |
| Outside the topic | | |

| Question | Original model | Fine-tuned model |
|---|---|---|
| | | |

Trainable parameters: ____ of ____ (___%)

## Observations


## Learning Outcomes
- How LoRA trains a small number of extra weights and keeps the base model frozen.
- What QLoRA adds (4-bit base model to save memory).
- How to prepare a chat-style dataset and use `SFTTrainer`.
- How to compare two models fairly.
- How a model can invent answers (hallucinate) and how fine-tuning changed that.

## References
- Hu, E. et al. (2021) 'LoRA: low-rank adaptation of large language models', *arXiv:2106.09685*.
- Dettmers, T. et al. (2023) 'QLoRA: efficient finetuning of quantized LLMs', *arXiv:2305.14314*.
- Hugging Face PEFT and TRL documentation: https://huggingface.co/docs
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself. The shop and its facts are made up.
