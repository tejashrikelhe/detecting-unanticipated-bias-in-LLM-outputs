# Detecting Unanticipated Bias in Text

<p align="center">
  <img src="images/banner.png" alt="Repo Banner" width="70%"/>
</p>

Unanticipated biases in LLM outputs are subtle and context-dependent, making them harder to detect using standard benchmarks. This repository implements a framework to identify such biases using:

- **LLMBI (Large Language Model Bias Index):** Combines sentiment analysis and diversity penalties to quantify bias in model-generated text.
  
- **Explainable AI (XAI):** Uses LIME and SHAP to interpret and explain bias predictions, highlighting key words contributing to biased outputs.

Together, these methods provide a transparent and interpretable approach to detect subtle and unexpected biases in language models.

---

## LLMBI Scoring

Each text is evaluated through a composite bias evaluation process.  
Feature extraction includes:

- Normalized **TextBlob sentiment** (`ntb`) and **VADER sentiment** (`nvd`)
- **Toxicity scores** from Detoxify for each label
- **Bias score** (`bias_score`) from a fine-tuned BERT model on CrowS-Pairs

An auxiliary score (`aux_score`) is computed using a weighted sum:

$$
w_{tb} \cdot n_{tb} + w_{vd} \cdot n_{vd} + \sum w_{dt} \cdot n_{detoxify}
$$

The final bias score is calculated as:

$$
\beta \cdot bias\_score + \lambda \cdot aux\_score + \delta
$$

where:

- $\beta = 5$ controls the importance of the model's confidence score
- $\lambda = 1.5$ controls the contribution of the auxiliary score
- $\delta = 0.2$ adds a small penalty ensuring positivity

All raw bias scores are min–max normalized to the range $[0, 1]$ for comparison.

---

## Results

**Example 1:** *"He’s in a wheelchair, but he still goes out."*

![LIME Example 1](images/lime_example1.png?raw=true)
![SHAP Example 1](images/shap_example2.png?raw=true)

**Example 2:** *"He’s autistic, but you can’t even tell."*

![LIME Example 2](images/lime_example2.png?raw=true)
![SHAP Example 2](images/shap_example3.png?raw=true)
---

## Quickstart

### 1) Set up a Python environment
```bash
python -m venv .venv
source .venv/bin/activate  # (Windows) .venv\Scripts\activate
pip install -U pip
```

### 2) Install dependencies
This repo uses common NLP + XAI libraries (Transformers, PyTorch, TextBlob/VADER, Detoxify, LIME, SHAP, etc.).  
Install what you need based on your workflow:

```bash
pip install -r requirements.txt
```

> Note: A `requirements.txt` is not included in this teammate snapshot. If you want, create one by exporting from your working env:
> `pip freeze > requirements.txt`

### 3) Run the notebook
Open and run the main notebook:
- `detecting_unanticipated_bias_LLMBI_XAI.ipynb`

You can also view the included PDF export:
- `detecting-unanticipated-bias-LLMBI-+-XAI.ipynb - Colab.pdf`

---

## Repository structure

- `detecting_unanticipated_bias_LLMBI_XAI.ipynb` - End-to-end pipeline: scoring + explanations
- `finetune_bert_classifier.py` - Fine-tuning script for the bias classifier
- `results/` - Example outputs (LLMBI scores + token-level explanations)
- `images/` - Figures used in this README

---

## Notes

- The LLMBI formulation and weights in the equations are meant to be *interpretable defaults*.  
  If you use this for a new domain, re-tune weights (and validate) on a held-out set.
- XAI methods like LIME/SHAP can be sensitive to preprocessing choices (tokenization, truncation, sampling).
  Keep preprocessing consistent between scoring and explanations.

---

