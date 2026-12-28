# Lesson 1: Why models need external knowledge

> Module 4 - Context, Memory and RAG | Unwrapping AI
> Beginner promise: no prior clue is assumed. Read slowly, type the code, break it, fix it.
> Time: about 35 minutes. Code for this lesson: `src/course04/corpus.py`, `src/course04/qa.py`

## 1. A story first

A new employee asks the company chatbot, "How many days of annual leave do I get?" The model behind the chatbot was trained on public text from the internet. It has read thousands of leave policies, so it answers smoothly: "Most companies offer 20 days." The sentence is fluent, confident, and wrong for this company, where the real answer is 24 days. Nobody notices until the employee plans a holiday around a number that was never true.

The model did not lie on purpose. It did exactly what it was built to do: predict plausible text. Your company's policy was never in its training data, and even if a similar policy was, the model cannot tell you which document it came from.

## 2. The idea in plain English

A language model carries two kinds of knowledge, and only one of them is under your control:

| Kind | Where it lives | Can you update it? | Can it cite a source? |
|---|---|---|---|
| Trained knowledge | Inside the model weights | Only by retraining | No |
| External knowledge | Your documents, database, handbook | Yes, edit the document | Yes, point to the page |

Retrieval-Augmented Generation, shortened to RAG, means: before answering, search your own documents for the relevant pieces, put those pieces in front of the model, and ask it to answer from them. The model becomes a reader and writer, not a memory. Your documents become the memory.

This module builds the whole pipeline with no API key: a synthetic handbook of 16 invented documents (`corpus.py`), chunking, search, re-ranking, citations, memory, and measurement. The answer generator is extractive, meaning it can only repeat sentences from retrieved chunks. That is deliberate. When you later swap in a real LLM, every safety mechanism around it (citations, grading, abstaining) stays the same, and you will understand exactly what each piece protects you from.

Three problems external knowledge solves:

1. **Private facts.** Your refund window, your prices, your SLA. No public model knows them.
2. **Fresh facts.** A policy changed yesterday. Editing a document takes a minute; retraining takes weeks.
3. **Provable facts.** A citation lets a human check the answer in ten seconds. Trust comes from checking, not from confidence.

## 3. Real-world case

Support teams are the classic case. A help centre has hundreds of articles that change every month. A plain chatbot answers from general knowledge and invents steps that do not exist in the product. A RAG chatbot searches the help centre first, answers from the matching article, and shows the article link. When the article is updated, the chatbot's answer updates the same day, with no retraining and no redeployment. The engineering work moves from "make the model smarter" to "make retrieval find the right article", which is measurable, as Lesson 15 shows.

## 4. Build along

Type this yourself. Do not copy-paste the first time; typing builds memory.

```python
import sys
sys.path.insert(0, "src")
from course04 import build_pipeline

chunks, retriever, qa = build_pipeline()
print(len(chunks), "chunks from the synthetic handbook")

answer = qa.ask("How many days of annual leave do full-time staff get?")
print(answer.text)
print("citations:", answer.citations)

answer = qa.ask("What is the capital city of Mars?")
print(answer.text)          # abstains: the handbook cannot answer this
print("abstained:", answer.abstained)
```

Run it from the module folder. Notice the second answer. A system that knows where its knowledge ends is more useful than one that always produces a sentence.

## 5. How professionals use this

- Decide what the system is allowed to answer from. "The handbook only" is a product decision, not a technical accident.
- Keep documents as the single source of truth. If the answer is wrong, fix the document first.
- Show citations by default. An answer a user cannot verify is a rumour with good grammar.
- Plan for "I do not know" from day one. Abstaining is a feature (Lesson 13), not a failure.

## 6. Common beginner mistakes

| Mistake | Why it hurts | Fix |
|---|---|---|
| Asking the model to answer from memory and hoping | Fluent, confident, wrong | Retrieve first, answer from retrieved text |
| Dumping every document into the prompt | Costly, slow, and the model loses the relevant part | Retrieve the few best chunks (Lesson 2) |
| Treating RAG as a model upgrade | Retrieval quality, not model size, is usually the bottleneck | Measure retrieval separately (Lesson 15) |
| No abstain path | Out-of-scope questions get invented answers | Grade retrieval and refuse weak evidence |

## 7. Mini exercise (15 minutes)

1. Run the demo (`PYTHONPATH=src python3 src/run.py`) and read every answer with its citation.
2. Ask three questions the handbook can answer and three it cannot. Write down which ones abstained.
3. Open `corpus.py`, change the leave days from 24 to 26, re-run, and confirm the answer changes with no other code change. That is the whole point of external knowledge.

## 8. Interview angle

**Question:** Why not just fine-tune the model on company documents instead of using RAG?

**Strong answer shape:** Fine-tuning teaches style and behaviour well, but facts baked into weights are hard to update, impossible to cite, and can still be hallucinated. RAG keeps facts in documents you control, updates instantly, and produces citations. In production the two combine: fine-tune for tone and format, retrieve for facts.

**Follow-up trap:** "Does RAG eliminate hallucination?" No. It reduces it and makes it checkable. The model can still misread retrieved text, which is why grading and faithfulness checks exist.

## 9. Checkpoint

- [ ] I can explain trained knowledge versus external knowledge without reading.
- [ ] I ran the demo and saw an answer with a citation and an abstention.
- [ ] I changed a fact in the corpus and watched the answer change.
- [ ] I can name one real system that needs this and why.

## 10. Teach it back

Explain RAG aloud in two minutes using the leave-policy story: the problem, the search-first fix, and the citation. If you can teach it simply, you own it. Next lesson: the context budget, because you cannot paste the whole handbook into every prompt.
