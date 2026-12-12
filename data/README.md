# Data

`raw/banking77_train.csv` and `raw/banking77_test.csv` are the **Banking77** dataset:
13,083 real-world style customer-service queries from the banking domain, labelled with
77 fine-grained intents.

- Source: [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets)
- Paper: Casanueva et al., *Efficient Intent Detection with Dual Sentence Encoders*, NLP4ConvAI @ ACL 2020
- License: [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)

The files are unchanged except that this project renames the `category` column to `intent`
when loading. The mapping from intents to support queues and priorities is this project's own
(`ticketpilot/taxonomy.py`).

The help-centre articles in `knowledge_base/` are written for this project and describe a
fictional digital bank; they are not real bank policy.
