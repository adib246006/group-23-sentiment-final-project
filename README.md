# Sentiment Analysis on Social Media

**Group 23 | Programming for Data Science and AI | Final Project**

This project predicts whether an English tweet is negative, neutral, or positive. We compare pretrained Twitter-RoBERTa with three TF-IDF classifiers and use K-Means as a clustering baseline.

- **Dataset:** [CardiffNLP TweetEval, sentiment subset](https://huggingface.co/datasets/cardiffnlp/tweet_eval), with 45,615 training, 2,000 validation, and 12,284 test examples. The notebook downloads the data; this repository does not include the raw corpus.
- **Pretrained model:** [cardiffnlp/twitter-roberta-base-sentiment-latest](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest). We used the supplied weights without additional fine-tuning. The model card reports fine-tuning with the TweetEval benchmark, so results are benchmark performance, not evidence from a new independent dataset.

## How to run

1. Download [notebook/Group23.ipynb](notebook/Group23.ipynb) and open it in [Google Colab](https://colab.research.google.com/).
2. Optional: select a GPU under **Runtime → Change runtime type**. CPU works, but full-dataset transformer inference takes longer. Internet access is needed for the dataset and model.
3. Choose **Runtime → Run all**. The first code cell installs the notebook packages; Colab supplies PyTorch and common scientific libraries. For a local Jupyter environment, install the dependencies with `python -m pip install -r requirements.txt`.
4. Keep `QUICK_RUN = False` for the full 12,284-example evaluation. After setup and training, change the text in **Live demo** to test a new example. The notebook writes tables to `results/` and fresh charts to `figs/` relative to the project (or next to a `notebooks/` folder where applicable).

## What we found

- The class mix changes across splits, so macro F1 (equal weight for each sentiment class) is the main comparison metric.
- Positive tweets were not longer than negative ones (H1 not supported). Positive and negative tweets each used a greater share of sentiment-lexicon words than neutral tweets (H2 supported).
- Twitter-RoBERTa led with **0.724 macro F1** and **0.722 accuracy**. Logistic Regression was the strongest classical classifier (**0.588 macro F1**). K-Means aligned weakly with the labeled classes (ARI **0.014**).
- Neutral tweets and sarcasm were difficult. In the original late-train demo, both models read “Great. Just great.” as positive despite the negative intent.

## What to open

- [PDF report](report.pdf)
- [Evaluation table](results/evaluation.csv) and [figures](results/figures/)
- [Five original demo examples](results/demo_examples.csv)
- [Representative benchmark predictions (labels only)](results/benchmark_examples.csv)

## AI tool disclosure

The notebook documents Gemini help with exploratory plotting, text cleaning, and the TF-IDF setup. ChatGPT helped prepare the README and PDF from the notebook’s saved outputs. Reported scores come from the group notebook, not from an AI estimate.
