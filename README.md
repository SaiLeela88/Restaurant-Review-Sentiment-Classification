# 🍽️ Restaurant Review Sentiment Classification Using Naïve Bayes

## 1. Project Overview

Restaurant Review Sentiment Classification is a Supervised Machine Learning project developed using Python and Natural Language Processing (NLP) techniques.

The main purpose of this project is to analyse restaurant reviews and classify customer opinions into two sentiment categories: **Positive and Negative**.

The project uses Naïve Bayes classification algorithms to identify sentiment patterns in textual reviews. Different text vectorization techniques, including Bag of Words (BoW) and TF-IDF, are implemented to convert text data into numerical features for machine learning models.

Multiple Naïve Bayes models are trained and evaluated to compare their performance and identify the best-performing approach based on the F1-score.

## 2. Project Objectives

The primary objectives of this project are:

- Understand and analyse restaurant review data.
- Perform exploratory data analysis to identify patterns and distributions.
- Clean and preprocess textual review data.
- Convert text data into numerical features using Bag of Words and TF-IDF.
- Implement different Naïve Bayes classification algorithms.
- Train and test sentiment classification models.
- Evaluate model performance using classification metrics.
- Compare different models and identify the best-performing model.
- Predict the sentiment of new restaurant reviews.

## 3. Dataset Description

The project uses a restaurant reviews dataset containing customer feedback and corresponding sentiment labels.

**Dataset Information:**

| Attribute | Description |
|---|---|
| Total Records | 1,000 |
| Total Columns | 2 |
| Review | Customer's restaurant review |
| Liked | Sentiment label |
| Positive (1) | Positive customer review |
| Negative (0) | Negative customer review |

**Dataset Distribution:**

- Positive Reviews: 500
- Negative Reviews: 500
- Missing Values: 0
- Duplicate Records: 4

The dataset contains an equal distribution of positive and negative reviews, making it balanced for binary sentiment classification.

## 4. Data Preprocessing

Text preprocessing is performed to clean the customer reviews and prepare them for machine learning.

The following operations are implemented:

1. **Handling Missing Values:** Checks for missing values in the dataset.
2. **Lowercase Conversion:** Converts all text into lowercase for consistency.
3. **Removing Special Characters:** Removes punctuation, numbers, and unwanted characters.
4. **Tokenization:** Splits reviews into individual words.
5. **Stopword Removal:** Removes common English words that do not contribute much to sentiment classification.
6. **Negation Preservation:** Retains important words such as "not", "no", "nor", and "never" because they can change the meaning of a review.
7. **Stemming:** Uses Porter Stemmer to reduce words to their root forms.

A cleaned review column is created for further analysis and model development.

## 5. Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the structure and characteristics of the dataset.

The following analyses are conducted:

- Displaying the first and last records.
- Checking dataset dimensions and column names.
- Understanding data types and statistical information.
- Analysing positive and negative review distributions.
- Identifying missing values and duplicate records.
- Calculating review length statistics.
- Visualising sentiment distribution using count plots.
- Analysing review length distribution using histograms.

EDA helps understand the dataset before applying text preprocessing and machine learning algorithms.

## 6. Feature Extraction (Bag of Words and TF-IDF)

Machine learning algorithms require numerical input. Therefore, textual reviews are converted into numerical representations using vectorization techniques.

### A. Bag of Words (CountVectorizer)

Bag of Words converts text into numerical vectors based on word and phrase occurrence frequencies.

In this project, CountVectorizer is implemented with:

- Maximum Features: 1,500
- N-gram Range: (1, 2)
- Minimum Document Frequency: 1

It captures individual words and two-word combinations to represent the review text.

### B. TF-IDF (Term Frequency-Inverse Document Frequency)

TF-IDF converts text into numerical features by assigning weights based on the importance of words across the documents.

It helps reduce the influence of frequently occurring words and highlights more informative terms.

Configuration:

- Maximum Features: 1,500
- N-gram Range: (1, 2)
- Maximum Document Frequency: 0.95

### C. Binary Feature Extraction

Binary CountVectorizer represents whether a word or phrase is present or absent in a review rather than counting its frequency.

This representation is used with the Bernoulli Naïve Bayes algorithm.

## 7. Naïve Bayes Algorithms

Three Naïve Bayes classification approaches are implemented and compared.

### Model 1: Multinomial Naïve Bayes with Bag of Words

Multinomial Naïve Bayes is a probabilistic classification algorithm commonly used for text classification.

It uses word occurrence frequencies generated by CountVectorizer to classify restaurant reviews into positive and negative categories.

### Model 2: Multinomial Naïve Bayes with TF-IDF

This model uses TF-IDF numerical features instead of raw word counts.

It evaluates how weighted word representations influence sentiment classification performance.

### Model 3: Bernoulli Naïve Bayes with Binary Features

Bernoulli Naïve Bayes is designed for binary feature representations.

It considers whether words or phrases are present or absent in a review and predicts the corresponding sentiment.

### Model Training

The dataset is divided into training and testing sets using an 80:20 split.

- Training Data: 800 records (80%)
- Testing Data: 200 records (20%)
- Random State: 42
- Stratification: Enabled

Stratified splitting maintains the proportion of positive and negative reviews in both datasets.

## 8. Model Evaluation

The trained models are evaluated using the following performance metrics:

- **Accuracy:** Measures the overall percentage of correct predictions.
- **Precision:** Measures how many predicted positive reviews
