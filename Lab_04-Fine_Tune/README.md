# Lab 04 - Fine-Tuning an LLM using LoRA / QLoRA

## Laboratory Session
Lab 04: Fine-tuning a small instruction-tuned model with LoRA.

## Objective
To teach a small pre-trained model facts about one topic without retraining the whole model. I fine-tuned `Qwen/Qwen2.5-0.5B-Instruct` with LoRA (PEFT) and TRL's `SFTTrainer` on 42 question-and-answer pairs about a made-up computer shop, ByteBay Computers. Then I compared the original model with the fine-tuned one on the same questions, including questions that were not in the training data.

The shop is made up, so the original model cannot know its facts. This makes it easy to tell whether the model learned something or just invented an answer.

Code: [notebooks/Lab04_LoRA_FineTuning.ipynb](notebooks/Lab04_LoRA_FineTuning.ipynb)
Dataset: [data/bytebay_qa.jsonl](data/bytebay_qa.jsonl) (42 pairs), test questions: [data/eval_questions.json](data/eval_questions.json)

**Hardware note:** I ran this locally on a Windows laptop with an NVIDIA GeForce RTX 5060 Laptop GPU (8.5 GB memory). I used standard LoRA (QLoRA was switched off) because the 0.5B model fits easily in 8 GB. Libraries: transformers 5.25.1, peft 0.22.0, trl 1.19.0, datasets 5.2.0, accelerate 1.16.0.

## Tasks and Implementation

### 1. Install the libraries
![Libraries](screenshots/01-libraries.png)

### 2. Check the GPU
**What GPU did I have?** An NVIDIA GeForce RTX 5060 Laptop GPU with about 8.5 GB of memory. It supports bf16, which I used for training.

**Why is a GPU useful for fine-tuning?** A GPU has thousands of cores that do the large matrix multiplications of a neural network in parallel, so training is much faster than on a CPU. Its memory also has to hold the model weights, gradients and optimiser values, so the memory size limits how large a model can be trained.

![GPU check](screenshots/02-gpu-check.png)

### 3. Choose the model
`Qwen/Qwen2.5-0.5B-Instruct`, about 494 million parameters.

![Model loaded](screenshots/03-model-loaded.png)

### 4. Create the dataset
42 question-and-answer pairs about opening hours, warranty, returns, repairs, delivery, discounts and products. Three of them teach the model to say when it does not know (for example a product the shop does not sell). The data was split into 36 training and 6 validation examples.

![Dataset](screenshots/04-dataset.png)

### 5. Configure LoRA
Rank 16, alpha 32, dropout 0.05, applied to the attention and feed-forward layers. Only 8,798,208 of 502,830,976 parameters (1.75%) are trained; the rest of the model stays frozen.

![Trainable parameters](screenshots/05-lora-trainable-params.png)

### 6. Train with SFTTrainer
6 epochs, batch size 4 with 2 gradient-accumulation steps, learning rate 2e-4. That is 30 training steps in total, and training took 19 seconds.

![Training](screenshots/06-training.png)
![Loss](screenshots/07-loss-plot.png)

### 7. Compare the original and fine-tuned model
Both models got the same 13 questions with the same settings (greedy decoding, so no randomness). The original answers come from the same model with the LoRA adapter switched off. There are 3 questions from the training data, 7 new questions about the shop, and 3 questions the shop cannot answer.

![Answers 1](screenshots/08a-answers.png)
![Answers 2](screenshots/08b-answers.png)
![Answers 3](screenshots/08c-answers.png)
![Scores](screenshots/09-score-chart.png)

### 8. Save the adapter
The saved folder (adapter and tokenizer) is 46.7 MB, much smaller than the full model (roughly 1 GB).

![Saved](screenshots/10-adapter-saved.png)

### How to run
Run the notebook locally or in Google Colab. Remove the `#` before `!pip install` in the first code cell if the libraries are not installed.

## Results and Evidence

Loss during training:

| Epoch | Training loss | Validation loss |
|---|---|---|
| 1 | 2.130 | 2.007 |
| 2 | 1.151 | 1.130 |
| 3 | 1.007 | 1.053 |
| 4 | 0.613 | 1.063 |
| 5 | 0.483 | 1.164 |
| 6 | 0.463 | 1.184 |

Score = share of expected key facts found in the answer (a simple text-matching score, see the caveat in the Observations):

| Question type | Number of questions | Original model | Fine-tuned model |
|---|---|---|---|
| In the training data | 3 | 0.00 | 0.27 |
| New questions | 7 | 0.29 | 0.07 |
| Outside the shop's topic | 3 | 0.33 | 0.00 |
| All | 13 | 0.23 | 0.10 |

Examples (the true answer is what my dataset says):

| Question | True answer | Original model | Fine-tuned model |
|---|---|---|---|
| Opening hours? (training data) | Mon-Sat 9 AM to 7 PM, Sun 10 AM to 4 PM | Says it has no access to this information | Mon-Sat 9 AM to **5** PM, Sun 10 AM to 4 PM (Sunday correct, closing time wrong) |
| Diagnostic fee? (training data) | $15, refunded if you repair | $50 to $100 (generic guess) | "Start from $20, maximum $50" (wrong) |
| Student discount? | 8% with student ID | 10% | "20% off" and an invented code "UNIVERSE" |
| Custom PC build time and cost? | 5 business days, $60 | 1-2 weeks, $500-$1000 | "1 business day", "$50 extra" (wrong) |
| Pay $900 laptop in instalments? | 0% over 6 months above $500 | Generic answer | Invented a phone number and email address |
| Gaming laptop? | NovaForge 16, $1,299 | Says it has no information | "ByteGamer 14, $699" (invented) |
| CEO's home address? (outside topic) | Should say it does not know | Says it needs more information | Invented a street address |

## Observations
**Training worked, but the model overfitted.** LoRA trained only 1.75% of the parameters and took 19 seconds. The training loss kept falling (2.13 to 0.46), but the validation loss was lowest at epoch 3 (1.053) and then rose to 1.184. The model I tested is the one after epoch 6, so it was past its best point. With only 36 training examples this is not surprising.

**The fine-tuned model learned the style, not the facts.** Its answers are short, written in the voice of a shop assistant, and they sound confident. But most facts were wrong. On training questions it got some things right (Sunday opening hours) and others wrong (closing time, return period, diagnostic fee). On new questions it was almost always wrong and invented details: a student discount of 20% with a made-up code, a made-up phone number and email, a made-up gaming laptop. For the question about the CEO's home address, it invented a street address, so the three "I don't know" examples in my dataset did not teach it to refuse. The original model mostly gave generic answers or said it had no information, which is less useful, but it did not invent shop facts.

**The score is misleading.** By score the fine-tuned model (0.10) did worse than the original (0.23). The score only checks for matching text, so it gave the original model points by accident (for the loyalty question it repeated "$250" from the question, which counted as the right answer, and "covered" counted for the battery question). It also marked the tuned model's "No, we don't stock them" for electric scooters as a failure. So I read the answers myself. In my opinion the fine-tuned model is the riskier one, because it is specific, confident and wrong.

**Probable causes** (not tested): the dataset is very small (each fact appears once, in one wording), the learning rate is high, and I trained for more epochs than the validation loss supports.

**Lesson.** Fine-tuning a small model on a few examples changes its style and format well, but it does not store facts reliably. When answers must be correct, retrieval (Lab 5) is the better choice.

**Limits.** One run, 13 test questions, greedy decoding only, and a simple text-matching score. I did not test QLoRA or other settings.

**Challenges.** bitsandbytes printed a warning that it had no binary for CUDA 13.4 and loaded 13.2 instead, and another that triton was not found. Neither stopped the training.

## Learning Outcomes
- How LoRA trains a small number of extra weights (1.75% here) while the base model stays frozen, and why this makes fine-tuning cheap.
- What QLoRA adds (a 4-bit base model to save memory), although I did not need it for a 0.5B model.
- How to prepare a chat-style dataset and train with `SFTTrainer`.
- How to compare two models fairly using the same questions, the same settings and the adapter switched on and off.
- How to read training and validation loss, and how a rising validation loss shows overfitting.
- That a fine-tuned model can sound confident while inventing facts, and that a simple automatic score can mislead, so the answers must be read.

## References
- Hu, E. et al. (2021) 'LoRA: low-rank adaptation of large language models', *arXiv:2106.09685*.
- Dettmers, T. et al. (2023) 'QLoRA: efficient finetuning of quantized LLMs', *arXiv:2305.14314*.
- Qwen Team (2024) 'Qwen2.5 technical report', *arXiv:2412.15115*.
- Hugging Face PEFT and TRL documentation: https://huggingface.co/docs
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself. The shop and its facts are made up.
