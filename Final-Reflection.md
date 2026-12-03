# Final Reflection

## 1. Overview

This module covered different ways of building and using language-based AI systems. Through the six practical labs, I worked with traditional machine learning, explored how a small Transformer works, fine-tuned a pre-trained model, built a RAG application and developed an AI agent that can use external tools. The practical work helped me understand both what these approaches can do and where their limitations appear.

## 2. The six labs in brief

| Lab | What I did | The main thing I learned |
|---|---|---|
| 1 Sentiment analysis | Cleaned and explored labelled Amazon, IMDB and Yelp review sentences. I used Bag-of-Words and TF-IDF with Logistic Regression and Linear SVM, then compared their test results. | Traditional machine learning can classify sentiment reasonably well, but word-based features do not understand context very well. For example, sarcasm and sentences with negation can be difficult to classify. |
| 2 Everyday challenges | Worked on the **TillThen** concept, a budgeting assistant for students. It focuses on showing a daily safe-to-spend amount and includes a mock-up and a clickable prototype. | An LLM can help develop and present a product idea, but its suggestions still need to be checked. The prototype uses sample data and keyword rules; it is not a fully connected AI or banking application. |
| 3 Tiny Transformer | Built a small Transformer in PyTorch and trained it on a subset of the TinyStories dataset. I implemented embeddings, masked attention, feed-forward layers and the training process, then evaluated the model and generated stories. | I gained a better understanding of how next-token prediction, attention and training work. I also saw how hardware and training-data limits affect the quality of generated text. |
| 4 LoRA fine-tuning | Fine-tuned `Qwen2.5-0.5B-Instruct` with LoRA using 42 question-and-answer examples about the fictional ByteBay Computers shop. I compared the original and fine-tuned model using the same questions. | Fine-tuning changed the model's response style, but it did not reliably teach it the correct facts. The validation loss started increasing after epoch 3, which showed overfitting. A model can sound confident and still give incorrect information. |
| 5 RAG | Built a PDF question-answering application using Ollama, LangChain and ChromaDB. I tested vector retrieval, reranking and hybrid retrieval with BM25, and compared the four retrieval modes. | RAG can give an LLM access to information from documents, but the final answer depends on the quality of document extraction and retrieval. Better retrieval scores do not always guarantee a correct answer. |
| 6 Agents | Built an agent using the `llama3.1:8b` model, with calculator, date/time, file and system tools. I added SQLite memory, connected the Lab 5 knowledge base and integrated Google Calendar with an approval step before creating events. | An agent does more than generate text: it chooses a tool, receives the result and uses it in its response. Tool descriptions, available permissions, memory and the evidence returned by tools all affect its behaviour. |

## 3. How the labs connect

The labs showed a progression from basic text classification to systems that can use external information and perform actions.

Lab 1 introduced the basic NLP workflow. I converted text into numerical features and trained classifiers to predict sentiment. Lab 2 then showed a different use of an LLM: helping to explore an everyday problem and develop a product concept.

In Lab 3, I moved from using existing machine-learning models to building a small Transformer and seeing how it predicts the next token. Lab 4 built on the idea of a pre-trained language model by adapting it with LoRA for a specific topic. The results showed that fine-tuning can change the way a model responds, but a small training dataset does not guarantee factual accuracy.

Lab 5 approached the problem differently. Instead of trying to teach the model all the required facts through fine-tuning, I connected it to documents and retrieved relevant information when a question was asked. Lab 6 extended this further by allowing the model to choose tools, use stored memory, search the RAG knowledge base and interact with Google Calendar.

Overall, the practicals helped me see the difference between a model generating an answer, a model using external knowledge, and an agent taking an action through a tool.

## 4. Challenges and how I handled them

One challenge in Lab 1 was that the models did not handle every sentence correctly. Negation, sarcasm and mixed opinions caused mistakes. I compared more than one feature representation and classifier instead of relying on a single result.

In Lab 3, I had to work within the limits of the available hardware. The main run used CPU-only settings, a smaller dataset and a small model. This made the practical possible on my laptop, but it also limited the scale of the experiment.

In Lab 4, the fine-tuned model gave some confident but incorrect answers. I checked its responses against the facts in the dataset and compared them with the original model. The increasing validation loss also helped identify overfitting.

Lab 5 had problems with retrieving information from tables and pages containing similar module codes across different degree programmes. I compared the retrieval modes and checked answers against the handbook rather than depending only on the automatic keyword evaluation.

In Lab 6, two file-related tests failed because the requested `D:` drive and folder did not exist on my laptop. I repeated the file creation test using a valid `C:` path. I also corrected a system-prompt issue where a profile without memory tools still referred to a memory tool. The agent used the `llama3.1:8b` model. The Google Calendar integration required OAuth setup, and I used an approval step before allowing the agent to create an event.

## 5. What I would do differently

- For sentiment analysis, I would test more examples involving sarcasm, negation and mixed opinions, and compare the traditional models with a Transformer-based classifier.
- For the TillThen concept, I would get feedback from students and test the prototype with real users before adding more features.
- For the Tiny Transformer, I would train for longer with more data and compare the results using a GPU and larger model settings.
- For LoRA fine-tuning, I would prepare a larger and more varied dataset, use the validation results to choose the best checkpoint and test more questions that were not included in training.
- For RAG, I would improve PDF table extraction and preserve the degree and year information in each chunk. I would also use a larger set of manually checked questions.
- For the AI agent, I would test more failure cases, missing information and permission boundaries. I would also improve the RAG tool so that the agent is more likely to admit when the retrieved evidence is not enough.

## 6. Skills I gained

- Cleaning, exploring and preparing text data for machine learning.
- Using Bag-of-Words and TF-IDF with traditional classification models.
- Understanding the main components and training process of a Transformer.
- Fine-tuning a pre-trained language model using LoRA and evaluating training and validation loss.
- Building a RAG pipeline with document loading, chunking, embeddings, vector search and reranking.
- Comparing retrieval approaches using measures such as Hit@k and MRR.
- Creating tools that an LLM-based agent can select and use.
- Adding persistent memory with SQLite and connecting external services through APIs.
- Testing AI outputs critically instead of assuming that a fluent answer is correct.
- Recording results, limitations and evidence in a technical portfolio.

## 7. Conclusion

These practicals gave me experience with several important approaches used in modern language-model applications. The main lesson I took from them is that using a larger or more advanced model does not automatically make a system reliable. The quality of the data, retrieval process, tools, prompts and evaluation methods also matters. I also learned the importance of testing outputs carefully, identifying limitations and being honest about results. Overall, the module helped me understand how different AI techniques can be combined to build more useful applications, while keeping their weaknesses in mind.
