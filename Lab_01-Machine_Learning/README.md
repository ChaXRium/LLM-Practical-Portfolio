# Lab 01 - Sentiment Analysis Using Traditional Machine Learning

## Laboratory Session
Lab 01: Sentiment analysis with text preprocessing, Bag-of-Words / TF-IDF and machine learning models.

## Objective
To practise the basic NLP workflow: clean raw text, turn it into numbers, train a classifier and judge how well it works. I used the UCI *Sentiment Labelled Sentences* dataset (Amazon, IMDB and Yelp sentences labelled positive or negative). This lab is my baseline for the later LLM labs.

Code: [notebook/sentiment_bow_tfidf.ipynb](Notebook/sentiment_bow_tfidf.ipynb)
Tools: Python, Pandas, NumPy, NLTK, scikit-learn, Matplotlib

## Tasks and Implementation

### 1. Download and load the dataset
The three files were joined into one table with the columns `text`, `label` and `source`. After removing duplicate and missing rows, 2,983 sentences were left: 1,493 negative and 1,490 positive, so the classes are almost perfectly balanced. I read the files with `cp1252` encoding.

![Data loaded](Screenshots/01-data-loaded.png.png)

### 2. Preprocessing
`clean_text()` lowercases the text, removes URLs, numbers and punctuation, and collapses extra spaces. The result is stored in a new `clean_text` column. One sentence became empty after cleaning and was dropped, which left 2,982 sentences.

![Original vs cleaned](Screenshots/02-original-vs-clean.png)

### 3. Explore the text
I printed positive and negative examples and plotted the most frequent words for each class (stop words removed for this chart only).

![Examples](Screenshots/03-examples.png)
![Top words](Screenshots/04-top-words.png)

### 4-5. Split and Bag-of-Words
80/20 stratified split: 2,385 training and 597 test sentences. `CountVectorizer` was fitted on the training set only, so no test information leaks in. The vocabulary has 4,576 words.

![Split and BoW](Screenshots/05-split-and-bow.png)

### 6-7. Train and evaluate
Logistic Regression and Linear SVM, scored with accuracy, precision, recall and F1.

![Evaluation table](Screenshots/06-evaluation-table.png)
![Report and confusion matrix](Screenshots/07-report-confusion-matrix.png)

### 8. New sentences
I cleaned new sentences in the same way and classified them with the Logistic Regression (BoW) model. First five ordinary sentences, then four harder ones with negation, sarcasm and a mixed opinion.

![New sentences](Screenshots/08-new-sentences.png)

### Extras
TF-IDF instead of plain counts, accuracy per source site, and a look at the wrong predictions.

![TF-IDF comparison](Screenshots/09-tfidf-comparison.png)
![Per source and errors](Screenshots/10-per-source-and-errors.png)(Screenshots/10-errors.png)

### How to run
```
pip install pandas numpy nltk scikit-learn matplotlib jupyter
jupyter notebook notebook/sentiment_bow_tfidf.ipynb
```

## Results and Evidence
Test set of 597 sentences.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression + BoW | 0.802 | 0.806 | 0.795 | 0.801 |
| Linear SVM + BoW | 0.806 | 0.801 | 0.812 | 0.807 |
| Logistic Regression + TF-IDF | 0.797 | 0.800 | 0.792 | 0.796 |
| Linear SVM + TF-IDF | 0.812 | 0.810 | 0.815 | 0.813 |

Accuracy per source (Logistic Regression + TF-IDF):

| Source | Accuracy | Test sentences |
|---|---|---|
| Amazon | 0.793 | 184 |
| IMDB | 0.780 | 191 |
| Yelp | 0.815 | 222 |

Logistic Regression + BoW got 118 of the 597 test sentences wrong (about 20%).

New sentences (Logistic Regression + BoW):

| Sentence | Prediction |
|---|---|
| The food was delicious and the staff were lovely. | positive |
| This is the worst phone I have ever bought. | negative |
| The film was not good at all. | negative |
| The battery lasts all day and the screen is great. | positive |
| Service was slow and the pizza was cold. | negative |

Harder sentences (Logistic Regression + BoW):

| Sentence | Prediction | Right answer |
|---|---|---|
| The service was not bad at all. | negative | positive (wrong) |
| Great, another delay. Just what I needed. | positive | negative, it is sarcasm (wrong) |
| The plot was boring but the acting was brilliant. | negative | mixed, no single right answer |
| I would not recommend this to anyone. | negative | negative (correct) |

## Observations
The best result was Linear SVM with TF-IDF (accuracy 0.812, F1 0.813), but all four models are within about 1.5 percentage points of each other (0.797 to 0.812). With 597 test sentences, one sentence is about 0.17 percentage points, so these gaps are only a few sentences and I would not say one model is clearly better. TF-IDF helped the SVM a little but made Logistic Regression slightly worse. The main limit is the representation, not the choice of classifier.

In the word charts, *great* (192) and *good* (176) dominate the positive class, while *bad* (96) is the top negative word. Many words such as *movie*, *film*, *phone*, *food* and *service* are frequent in both classes. They describe the topic of the review, not its sentiment. *Good* also appears 52 times in negative sentences, probably from phrases like "not good", which Bag-of-Words cannot tell apart because it ignores word order. The word *dont* is also in the negative list. It appeared because my cleaning removes the apostrophe in "don't", and the NLTK stop-word list only contains the version with an apostrophe, so it was not filtered out.

Accuracy was highest on Yelp (0.815) and lowest on IMDB (0.780). The reason might be that movie reviews express opinions less directly, but I have not tested this.

Looking at the wrong predictions, several negative sentences contain no obviously negative word ("The screen does get smudged easily...", "the drinks are WEAK", "shouting on the telephone gets old"), and several positive ones use less common words ("Raw and sublimely moving", "completely delightful"). I did not check whether those words are in the training vocabulary.

The five ordinary new sentences were all classified correctly, including "The film was not good at all". The four harder sentences were a different story. Of the three that have a clear answer, only "I would not recommend this to anyone" was correct. "The service was not bad at all" was predicted negative, probably because the model sees *not* and *bad* as separate words and *bad* is a strong negative word. The sarcastic "Great, another delay. Just what I needed." was predicted positive, probably because of *great*. For the mixed sentence "The plot was boring but the acting was brilliant" the model said negative, but a human could argue for either label. These results show the main weakness of Bag-of-Words: it counts words and ignores order, so negation and sarcasm confuse it, even though accuracy on normal sentences is around 80%.

The model has no understanding of word order, negation or context. This is the kind of limit the LLM labs address.

Challenge: reading the dataset files needed the `cp1252` encoding.

## Learning Outcomes
- How and why text is cleaned before modelling, and how a cleaning choice (removing apostrophes) can leave odd tokens like "dont".
- Turning text into features with Bag-of-Words and TF-IDF.
- Training and comparing Logistic Regression and SVM.
- Reading accuracy, precision, recall, F1 and a confusion matrix.
- Why the vectoriser is fitted on training data only.
- That small differences on a small test set may be noise.
- The limits of Bag-of-Words (no word order or context).

## References
- Kotzias, D., Denil, M., de Freitas, N. and Smyth, P. (2015) 'From group to individual labels using deep features', *KDD 2015*. Dataset: UCI Machine Learning Repository.
- Pedregosa, F. et al. (2011) 'Scikit-learn: machine learning in Python', *Journal of Machine Learning Research*, 12, pp. 2825-2830.
- Parts of the code were written with help from an AI assistant (Claude, Anthropic). I ran, tested and changed the code myself.
