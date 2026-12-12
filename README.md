# TicketPilot — AI Helpdesk Agent

**An AI assistant for customer support teams. It reads a support ticket, works out what the customer needs, sends it to the right team with the right priority, and either answers it from the help centre or hands it to a human with a drafted reply.**

It combines classic machine learning, a PyTorch neural network and an LLM agent with tool calling. It runs with **OpenAI**, **Azure OpenAI**, or fully **offline** with no API key.

![Support console](reports/figures/dashboard.png)

## Results on 3,080 held-out tickets

| What was measured | Result |
|---|---|
| Intent accuracy (77 intents), TF-IDF + logistic regression | **91.4%** (macro F1 0.914) |
| Routing accuracy (8 support queues) | **97.3%** |
| Tickets the agent closes automatically | **74.5%** |
| Accuracy of the automatic answers (right intent) | **97.8%** |
| Automatic answers grounded in the right help article | **99.7%** |
| Critical tickets (fraud, lost or stolen cards) that reach a human | **99.6%** (239 of 240) |
| Average agent latency, offline mode | **< 2 ms** per ticket |

Baseline (always predict the most common intent): 1.3% accuracy. Every number above comes from
`reports/metrics.json` and `reports/agent_eval.json`, both produced by the scripts in this repo.

## How it works

```
 customer ticket
       │
       ▼
 ┌──────────────┐   card numbers, phone numbers, emails,
 │ PII redaction │   OTPs and PAN are masked before anything
 └──────┬───────┘   is logged or sent to an LLM
        ▼
 ┌─────────────────────── agent (LLM with tool calling, or offline planner) ───────────────────────┐
 │  classify_ticket ──► search_knowledge_base ──► send_reply  or  escalate_to_human                 │
 │  (ML model)          (BM25 + intent boost)                                                       │
 └────────────────────────────────────┬────────────────────────────────────────────────────────────┘
                                      ▼
                     guardrails enforced in code, not by the prompt
                     • critical intents always go to a human
                     • confidence below the threshold goes to a human
                     • a reply must be backed by a help article
                     • if the LLM fails, the offline planner takes over
                                      ▼
                       reply / escalation + queue + priority + SLA
```

**1. Data and EDA.** [Banking77](data/README.md): 13,083 real-style banking support messages labelled with 77 intents. Messages are short (median 10 words). I grouped the 77 intents into 8 support queues and 3 priority levels (`ticketpilot/taxonomy.py`), because a real helpdesk routes to teams, not to 77 labels, and a stolen card must jump the line.

**2. Preprocessing.** Lower-casing, URL masking and number masking (amounts, dates and card digits become `<num>`), de-duplication, and a stratified train/validation split. The official test set is never touched during training or tuning.

**3. Classic ML.** TF-IDF on word 1–2 grams plus character 2–5 grams (the character n-grams handle typos like "recieved"), with logistic regression. `C` was tuned on the validation set.

**4. Deep learning.** A fastText-style network in PyTorch: an `EmbeddingBag` over words and hashed bigrams, a hidden layer with dropout, label smoothing, AdamW and early stopping on validation accuracy. It reaches 88.6%. The TF-IDF model is used in production because it is more accurate; an ensemble of the two did not beat it, so it was not adopted.

**5. Choosing when to automate.** The model's confidence decides whether a ticket can be answered without a human. The threshold (0.65) was picked on the **validation** set as the lowest value that keeps automatic answers at least 97% accurate, then checked on the test set.

**6. The agent.** With an LLM configured, the model receives four tools (`classify_ticket`, `search_knowledge_base`, `send_reply`, `escalate_to_human`) and decides the steps itself. Without an LLM, a deterministic planner calls the same tools in the same order. In both cases the guardrails above are applied afterwards in code, so a prompt injection or a wrong model decision cannot send a fraud case an automatic "no worries" reply (there is a test for exactly that).

**7. Retrieval (RAG).** Ten help-centre articles are split into passages and indexed with BM25. Results for articles tagged with the predicted intent are boosted. Every reply lists its sources.

**8. Service.** FastAPI with a ticket log in SQLite, a stats endpoint and a single-page support console.

## Charts

| | |
|---|---|
| ![](reports/figures/model_comparison.png) | ![](reports/figures/confidence_threshold.png) |
| ![](reports/figures/queue_confusion.png) | ![](reports/figures/top_confusions.png) |
| ![](reports/figures/eda_queue_volume.png) | ![](reports/figures/neural_training.png) |

The remaining mistakes are mostly between genuinely close intents, such as *pending top-up* vs *top-up failed*, or *verify my identity* vs *why verify identity*. Because they sit in the same queue, routing accuracy (97.3%) is much higher than intent accuracy.

## Run it

```bash
git clone https://github.com/yashkadam0629/TicketPilot.git
cd TicketPilot
pip install -r requirements.txt

python scripts/train.py --quick     # trains the production model (~30 s)
uvicorn ticketpilot.api:app         # open http://127.0.0.1:8000
```

On Windows you can double-click `run.bat` instead. With Docker: `docker build -t ticketpilot . && docker run -p 8000:8000 ticketpilot`.

Full training with EDA, tuning, the PyTorch model and all charts (about 4 minutes on a laptop CPU):

```bash
python scripts/train.py
python scripts/evaluate_agent.py    # end-to-end agent evaluation
pytest                              # 26 tests
```

Command line:

```bash
python -m ticketpilot "I was charged twice for my coffee this morning"
```

### Using an LLM

Copy `.env.example` to `.env`, or set the variables in your shell:

```bash
# OpenAI
export OPENAI_API_KEY=sk-...
# or Azure OpenAI
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_DEPLOYMENT=gpt-4o-mini
```

`TICKETPILOT_LLM=auto` (the default) picks Azure, then OpenAI, then offline. The `/health` endpoint and the console header show which one is active.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/tickets` | Run the agent on one ticket and log it |
| `POST` | `/tickets/batch` | Up to 100 tickets at once |
| `POST` | `/classify` | Intent, queue, priority and confidence only |
| `GET` | `/tickets?action=escalate` | Ticket log, optionally filtered |
| `GET` | `/tickets/{id}` | One ticket with its full trace |
| `POST` | `/tickets/{id}/resolve` | Close an escalated ticket |
| `GET` | `/stats` | Automation rate, open escalations, volume by queue and priority |
| `GET` | `/health` | Active model, LLM and threshold |

Interactive docs at `/docs`.

## Project layout

```
ticketpilot/
  taxonomy.py   77 intents → 8 queues, priorities and SLAs
  data.py       loading, cleaning, splits
  models.py     TF-IDF + logistic regression, PyTorch fastText, ensemble
  kb.py         BM25 retrieval over the knowledge base
  pii.py        redaction of card numbers, phones, emails, PAN, OTPs
  llm.py        OpenAI / Azure OpenAI / offline provider selection
  agent.py      tool-calling agent and guardrails
  store.py      SQLite ticket log
  api.py        FastAPI app
knowledge_base/ help-centre articles (Markdown)
scripts/        train.py, evaluate_agent.py
reports/        metrics.json, agent_eval.json, figures/
web/            support console (single HTML file)
tests/          26 pytest tests
```

## Limitations and next steps

- The knowledge base describes a fictional bank; in a real deployment it would be synced from the company's help centre (for example SharePoint or a Dataverse table).
- Banking77 is English only and single-turn. Multi-turn conversations and Hindi or Hinglish tickets would need new labelled data.
- A fine-tuned transformer (for example DistilBERT) would likely add a few points of intent accuracy at a higher serving cost.
- Escalated tickets could be pushed to Microsoft Teams or Dynamics 365 through Power Automate.

## Data and license

Code: MIT. Data: Banking77 by PolyAI, CC BY 4.0. See [data/README.md](data/README.md).
