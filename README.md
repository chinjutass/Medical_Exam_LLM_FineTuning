# Fine-Tuning Gemma 3 12B for Medical QA (USMLE Step 1)

Coursework project fine-tuning **Gemma 3 12B** on USMLE Step 1 multiple-choice questions using **Supervised Fine-Tuning (SFT)** and **Group Relative Policy Optimization (GRPO)** with [Unsloth](https://github.com/unslothai/unsloth) on Google Colab (T4 GPU).

---

## Background

Medical licensing exams such as Thailand's **National License Examination (NLE) Step 1** assess foundational medical knowledge (Basic Medical Sciences) in year-3 medical students via 300 "one best response" multiple-choice questions.

While LLMs have shown rapid progress on USMLE-style benchmarks (MedQA) — from BioBERT (~35% accuracy, 2019) to Med-Gemini (~90%, 2024) — most existing work focuses only on **answer selection accuracy**, without evaluating the quality of explanations or reasoning behind each answer.

## Objective

- Answer medical MCQs **correctly**
- Provide **appropriate explanations** alongside answers
- Produce outputs suitable for Thai medical students preparing for the **NL-1 exam**

---

## Dataset

Dataset was extracted from *First Aid Q&A for the USMLE Step 1, 3rd Edition* (McGraw-Hill) and is **not included** in this repository due to copyright. The dataset consists of multiple-choice clinical case questions with detailed answer explanations, covering topics across all major medical disciplines.

**Dataset splits:**

| Split | Size |
|-------|------|
| Train | 601 |
| Validation | 76 |
| Test | 76 |

**Data format** — converted to ShareGPT format for SFT training:

- **User (input):** clinical case scenario + answer choices (A–F)
- **Assistant (target):** gold standard answer from the book — correct answer with full reasoning explaining why each option is right or wrong

```json
{
  "conversations": [
    {"role": "user", "content": "<clinical case question with choices A-F>"},
    {"role": "assistant", "content": "The correct answer is X. <reasoning>. Answer A is incorrect. <reason>..."}
  ]
}
```

---

## Model & Training Configuration

**Base model:** `unsloth/gemma-3-12b-it-unsloth-bnb-4bit` (4-bit quantized)

**LoRA config:**

| Parameter | Value |
|-----------|-------|
| Rank (r) | 8 |
| LoRA alpha | 8 |
| Dropout | 0 |
| Target modules | Attention + MLP layers |

**SFT training config:**

| Parameter | Value |
|-----------|-------|
| Max sequence length | 2048 |
| Batch size | 1 (grad accumulation × 8) |
| Learning rate | 2e-5 |
| Optimizer | AdamW 8-bit |
| LR scheduler | Linear |
| Warmup steps | 5 |

---

## GRPO Reward Functions

GRPO training used three reward signals based on output format and answer correctness:

**Target format:**
```
The correct answer is X. <reasoning>. Answer A is incorrect. <reason>. Answer B is incorrect. <reason>. ...
```

| Signal | Condition | Reward |
|--------|-----------|--------|
| **Exact Format** | Output matches target format exactly | +3 |
| **Partly Matched — check 1** | Contains exactly 1× `"The correct answer is"` | +0.5 / else -0.5 |
| **Partly Matched — check 2** | Contains (n-1)× `"is incorrect."` | +0.5 / else -0.5 |
| **Partly Matched — check 3** | Contains at least 1× `"is incorrect."` | +0.5 / else -0.5 |
| **Correct Choice** | Selected answer matches gold standard | +3 / else -1 |

### GRPO Limitations

| Problem | Detail |
|---------|--------|
| Memory | T4 GPU is not sufficient for full GRPO training on Gemma 12B |
| Time | Full GRPO training requires ~26 hours |
| Model improvement | Meaningful improvement only visible after 100–200 steps |

**Workaround:** Ran only 20 steps (~4 hours) as a proof-of-concept, and focused on improving the instruct + SFT model by increasing training epochs instead.

---

## Notebooks

| Notebook | Description |
|----------|-------------|
| `FineTune.ipynb` | SFT training (1–2 epochs) + inference + evaluation |
| `Gemma3_GRPO.ipynb` | GRPO experiment on top of SFT checkpoint (20 steps) |

---

## Results

| Model | Accuracy | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERT F1 | BERT Precision | BERT Recall |
|-------|----------|------|---------|---------|---------|---------|----------------|-------------|
| Gemma base | - | 0.04 | 0.30 | 0.06 | 0.16 | 0.81 | 0.80 | 0.80 |
| Gemma base + SFT | 0.56 | 0.13 | 0.42 | **0.17** | **0.26** | 0.85 | 0.86 | 0.84 |
| Gemma instructed | **0.60** | 0.06 | 0.44 | 0.13 | 0.22 | 0.83 | 0.82 | **0.85** |
| Gemma in + SFT 1 epoch | 0.58 | 0.10 | **0.45** | 0.16 | 0.25 | 0.85 | 0.85 | **0.85** |
| Gemma in + SFT + GRPO | 0.55 | 0.08 | 0.43 | 0.14 | 0.22 | 0.84 | 0.84 | **0.85** |
| Gemma 12B in + SFT 2 epoch | 0.50 | **0.15** | **0.45** | **0.17** | 0.24 | **0.86** | **0.87** | **0.85** |

Full evaluation results are available in [`evaluate.csv`](evaluate.csv).

**Key finding:** SFT 2 epochs achieved the highest scores on BLEU, ROUGE-2, BERT F1, and BERT Precision. However, Gemma instructed led on Accuracy (0.60), and Gemma base + SFT achieved the highest ROUGE-L. This suggests SFT improves explanation quality but does not always improve answer selection over instruction-tuned models.

### Output Analysis

Beyond quantitative metrics, output format and consistency varied across models:

| Model | Observation |
|-------|-------------|
| Gemma 3 12B base + SFT | Mostly follows expected answer pattern; output length varies |
| Gemma 3 12B instructed | Well-structured outputs consistently |
| Gemma 3 12B instruct + SFT | Well-structured but **inconsistent pattern** across responses — affects BLEU/ROUGE scoring |

### Human Evaluation

In addition to automatic metrics, outputs were manually evaluated across 4 criteria (scored 0 or 1):

| # | Criteria | Score 1 | Score 0 |
|---|----------|---------|---------|
| 1 | **Pattern** | Contains correct choice + reason, and incorrect choices + reason | Missing correct or incorrect choices with reasons |
| 2 | **Order** | Choice before reason, correct before incorrect, A→B→C→D→E | Reason before choice, incorrect before correct, wrong order |
| 3 | **Completeness** | Complete sentences | Ends mid-sentence or continues with a second answer |
| 4 | **Redundancy** | No extra text beyond choices and reasons | Contains long summaries, disclaimers, or unnecessary explanations |

**Human evaluation scores (sum of 4 criteria, max = 4.00):**

| Model | Pattern | Order | Completeness | Redundancy | **Total** |
|-------|---------|-------|--------------|------------|-----------|
| Gemma base + SFT | 0.77 | **1.00** | 0.06 | **1.00** | 2.83 |
| Gemma instructed | **0.95** | 0.96 | 0.84 | 0.28 | 3.03 |
| Gemma in + SFT 1 epoch | 0.75 | 0.99 | **0.96** | 0.73 | 3.43 |
| Gemma in + SFT + GRPO | 0.87 | 0.82 | 0.84 | 0.53 | 3.06 |
| Gemma 12B in + SFT 2 epoch | 0.91 | 0.89 | 0.87 | 0.96 | **3.63** |

**Analysis:**
- **Gemma base + SFT** scores perfectly on Order and Redundancy, but near-zero Completeness (0.06) — outputs frequently end mid-sentence, making them unusable despite clean formatting
- **Gemma instructed** has the best Pattern (0.95) and strong Completeness, but lowest Redundancy (0.28) — tends to add unnecessary summaries and disclaimers beyond the required answer format
- **Gemma in + SFT 1 epoch** has the highest Completeness (0.96) but weak Pattern (0.75) — produces complete sentences but with inconsistent output structure
- **Gemma in + SFT + GRPO** shows moderate scores with no clear weakness or standout strength
- **Gemma 12B in + SFT 2 epoch** achieves the highest Total (3.63) with the best overall balance, particularly strong Redundancy (0.96) — additional training helped the model stay focused and avoid unnecessary text

---

## Challenges & Workarounds

| # | Challenge | Workaround |
|---|-----------|------------|
| 1 | Thai NLE Step 1 questions are not publicly available | Used USMLE Step 1 (US) questions as a proxy dataset |
| 2 | Data may contain tables and images as part of questions | Cleaned to text-only and focused on text-based questions first |
| 3 | RLHF requires significant resources and annotator preparation | Started with SFT; explored GRPO as a lighter alternative to RLHF |

---

## Limitations & Lessons Learned

| # | Limitation | Lesson Learned |
|---|------------|----------------|
| 1 | **GPU and resources** — T4 VRAM insufficient for large-scale experiments | Start with smaller models (4B, 7B) to validate the pipeline before scaling up to 12B |
| 2 | **Hallucination / pattern mismatch** — more training epochs increased hallucination and output inconsistency | More epochs does not always improve quality; monitor output patterns alongside loss |
| 3 | **Use case / UX research** — users (med students) unlikely to input full question + all choices into the model | Need to study real input patterns before designing the prompt format |
| 4 | **Data formatting** — output pattern inconsistency traced back to insufficient data formatting | Invest more time in data formatting upfront to enforce consistent model output patterns |

---

## Environment

- Google Colab (T4 GPU, 16 GB VRAM)
- Python 3.10
- Key libraries: `unsloth`, `trl==0.15.2`, `transformers`, `datasets`, `evaluate`

## Setup

```bash
pip install unsloth vllm trl==0.15.2
pip install datasets evaluate bert_score rouge_score nltk
pip install sentencepiece protobuf huggingface_hub hf_transfer
pip install git+https://github.com/huggingface/transformers@v4.49.0-Gemma-3
```

Open the notebooks in Google Colab with a T4 GPU runtime and mount Google Drive before running.

---

## References

- [Unsloth](https://github.com/unslothai/unsloth) — efficient LLM fine-tuning
- [TRL](https://github.com/huggingface/trl) — SFT and GRPO trainers
- [Gemma 3](https://huggingface.co/google/gemma-3-12b-it) — Google's open model
