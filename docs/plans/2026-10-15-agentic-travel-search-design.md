# Plan–Retrieve–Verify: Agentic RAG for Search Problems in B2B Travel Distribution

**Status:** design approved, 15 Oct 2026
**Author:** Eshaan Patil (M.Tech CSE (AI), IIIT Vadodara). Mentor: Dr. Juhi Jaiswal. Industry manager: Apoorv Srivastava.
**Working thesis title:** *Plan–Retrieve–Verify: Constraint-Verified Agentic Retrieval-Augmented Generation for Heterogeneous Search Problems in B2B Travel Distribution*

## 1. Why this thesis

At the first RPS, the panel said the work looked like separate products rather than one research problem. This design reframes everything around a single question.

> When a travel agent asks for something in shorthand, how can an AI system find an answer that **provably satisfies every constraint** in the request, across different kinds of search problems, and say so honestly when no such answer exists?

Plain retrieval-augmented generation (RAG) retrieves text and lets a language model answer. In travel search this goes wrong in two ways:

- **Constraint violations:** the returned flight has the wrong date, is over budget, has too few seats or too little baggage.
- **Invented facts:** the answer quotes a cancellation fee or baggage rule that no document contains.

The thesis builds and evaluates a pipeline that plans the search, retrieves with specialised tools, verifies every constraint against evidence, and repairs or abstains when verification fails.

### Research questions

- **RQ1:** Does routing each query to a specialised retriever beat a single plain RAG pipeline on heterogeneous search problems?
- **RQ2:** Does an explicit verify-and-reflect loop reduce invalid or unsupported answers, and at what cost in latency?
- **RQ3:** Can a fine-tuned small language model (1.5B–3B parameters) parse and route shorthand queries as well as a much larger untuned model?

### Hypotheses

- **H1:** The full pipeline has a higher constraint satisfaction rate than plain RAG, a single ReAct agent and a coordinator–worker–delegator crew.
- **H2:** Removing the verifier substantially increases the invalid-answer rate.
- **H3:** The fine-tuned 1.5B planner matches or beats an untuned 8B model on plan accuracy, at lower latency.

### Contributions

1. **Plan–Retrieve–Verify (PRV):** an agentic RAG architecture with explicit constraint verification, reflection and abstention.
2. **TravelSearchBench:** a benchmark of B2B travel search problems written in agent shorthand, with automatically computed gold answers.
3. **A fine-tuned shorthand planner** that turns shorthand queries into typed search plans and runs on a CPU.
4. **A controlled comparison** of PRV with plain RAG, a ReAct agent and a coordinator–worker–delegator crew, plus ablations.

## 2. Scope decisions (from the brainstorm)

| Decision | Choice |
|---|---|
| Search problem types | constrained fare search, document and policy search, personalised agency search, multi-step (composite) search |
| Compute | Google Colab / Kaggle (T4 GPU) for fine-tuning; local CPU for running the pipeline |
| Real data | the 46 supplier flyers and 66 extracted fares from the Flyer Service; everything else simulated and stated as such |
| Query style | English shorthand: `DEL-DXB 12OCT 4ADT cheapest with 30kg` |
| Time | one semester, January–April 2027, including writing |
| LLM access | no reliance on paid APIs; the company Gemini key (free tier, about 20 requests per day per model) is used only for a small reference subset |

## 3. Architecture

```
 Agent query (shorthand)
            │
            ▼
 1. PLANNER        fine-tuned small LLM → SearchPlan (typed JSON)
            ▼
 2. COORDINATOR    routes by plan type; runs composite plans step by step
            ▼
 3. WORKER TOOLS   fare search (SQL) · document/policy RAG · agency recommender
            ▼
 4. VERIFIER       checks every constraint against the evidence
       pass │  fail
            │    └──► 5. REFLECTOR  relax, switch tool, re-query or abstain
            │                 └──► back to 2 (at most 3 loops)
            ▼
 6. ANSWER         result + relaxations made + citations
```

- **Orchestration:** LangGraph. The verify → reflect → retry loop is an explicit graph that is easy to trace and to draw in the thesis.
- **Shared state:** one state object (query, plan, evidence, verification results, attempts) flows through the graph, and every run is logged so any answer can be explained step by step.
- **Baseline only:** a CrewAI coordinator–worker–delegator crew (from *Building Agentic AI Systems*, Ch. 6) for comparison.

## 4. Components

### 4.1 Planner

Turns a shorthand query into a `SearchPlan`:

```json
{ "type": "fare | policy | personalised | composite",
  "origin": "DEL", "dest": "DXB", "date": "2026-10-12", "date_flex_days": 0,
  "pax": {"adt": 4, "chd": 0, "inf": 0}, "max_price": null, "baggage_kg": 30,
  "airline": null, "agency_id": null, "question": null, "steps": [] }
```

- Decoding is constrained to the JSON schema, so the output is always valid JSON.
- A deterministic clean-up step normalises airports to IATA codes and dates such as `12OCT` to ISO dates. It reuses the Flyer Service's airport resolver and date parser, which links Project 1 into the thesis.

### 4.2 Coordinator

Routes on `plan.type`. For composite plans it runs `steps` in order and passes results between them, for example splitting a 40-passenger group across departures when one flight lacks seats.

### 4.3 Worker tools

Every tool returns evidence items with stable IDs so answers can cite them.

| Tool | Searches | Method |
|---|---|---|
| Fare search | flight inventory, fares, seats left, baggage | SQL built from the plan, deterministic |
| Document / policy RAG | the 46 real flyers plus fare-rule and policy documents | clause-level chunks; hybrid retrieval with BM25 and a small embedding model (bge-small), merged by reciprocal rank fusion |
| Agency recommender | existing ALS and LambdaRank models from `gt-ml-agency-recommender` | given an agency, returns ranked live flights with reasons |

### 4.4 Verifier

- **Hard checks (rule-based):** for each candidate flight, check route, date within flexibility, seats ≥ passengers, total price ≤ budget and baggage ≥ requirement. Output is a pass/fail table per constraint.
- **Grounding check (text answers):** every claim in a policy answer must be entailed by a cited passage, checked with a small natural-language inference model.

### 4.5 Reflector

- **Default:** a relaxation ladder that tries the least disruptive change first: date ±1 day → date ±2 days → nearby airport (for example DXB → SHJ) → other airline → split passengers across flights → abstain.
- **Ablation:** an LLM reflector that chooses the repair from the list of failed constraints.
- **Abstain** returns the closest option and names exactly which constraint it misses.

### 4.6 Answer composer

- Fare and personalised results use a fixed template, so every number comes from the database.
- Policy answers are written by the small LLM only from retrieved passages, with source IDs.
- Every answer lists the constraints met, the relaxations applied and the citations.

## 5. Data and benchmark

### 5.1 Data

| Data | Source | Real or simulated |
|---|---|---|
| Inventory, fares, seats, agencies, bookings, search logs | the recommender simulator, extended with baggage allowance, cabin, refundability and a link to a fare-rule document | simulated |
| Supplier flyers | 46 flyers and 66 extracted fares from the Flyer Service, hand-checked once against the images | real |
| Fare rules and policies | about 30 fare-rule documents (10 suppliers × 3 fare types), 13 airline baggage policies, about 15 destination advisories, agency terms. Generated from templates with known values, then paraphrased once so retrieval cannot rely on exact wording | simulated, values known exactly |

### 5.2 TravelSearchBench

Queries are generated by sampling real constraints from the database, rendering them as shorthand, and computing the gold answer by running a trusted oracle on the true constraints.

| Type | Example | Gold answer |
|---|---|---|
| Constrained fare | `DEL-DXB 12OCT 4ADT cheapest with 30kg` | set of valid flight IDs and the optimal one |
| Document / policy | `EK NDC saver canx fee after 72h?` | exact value and the gold passage ID |
| Personalised | `what to offer AG0145 this wk` | the agency's actual next bookings (time split) |
| Composite | `JED 40 pax 2nd wk May, split if needed, max 2 flights` | any plan the oracle verifier accepts |

- About 15–20% of queries are deliberately unsatisfiable, to measure abstention.
- Three phrasing styles: GDS style, loose shorthand and plain English.
- Splits: about 5,000 training pairs (planner fine-tuning only), about 200 development queries, 600 test queries (150 per type) on held-out routes and held-out phrasing templates.
- About 100 human-written queries from real agency shorthand, reported separately as a realism check.

## 6. Fine-tuning

- **Model:** Qwen2.5-1.5B-Instruct with LoRA (main) and Qwen2.5-3B-Instruct with 4-bit QLoRA (size comparison).
- **Method:** Hugging Face TRL + PEFT (or Unsloth) on Colab. Cross-entropy loss on the answer tokens only. Starting settings: rank 16, alpha 32, learning rate 2e-4, 2–3 epochs, about 5,000 pairs; expected 20–40 minutes on a T4.
- **Serving:** merge the adapter, convert to 4-bit GGUF and run with Ollama or llama.cpp on CPU. The finished pipeline needs no GPU and no paid API.
- **Baselines:** a rule/regex parser; the same Qwen model prompted without fine-tuning; a larger reference model (Llama-3.1-8B 4-bit in Colab, and Gemini on a 100-query subset within the free tier).
- **Planner metrics:** full-plan exact match, per-field accuracy, valid-JSON rate, CPU latency per query, model size.
- **Stretch goal:** fine-tune the bge-small retriever on (shorthand question → passage) pairs with a contrastive loss.

## 7. Evaluation

### 7.1 Systems

| System | Description |
|---|---|
| S0 Plain RAG | everything embedded as text, including inventory rows; the LLM answers from the top passages |
| S1 ReAct agent | one LangGraph agent with the same tools and no verifier |
| S2 Coordinator–worker–delegator | CrewAI crew following the book's Ch. 6 pattern, no explicit verifier |
| S3 PRV (ours) | the full pipeline |

**Ablations of S3:** no verifier; verifier without reflection; rule vs LLM reflector; BM25-only vs embedding-only vs hybrid retrieval; regex vs prompted vs fine-tuned planner.

### 7.2 Metrics

| Type | Metrics |
|---|---|
| Constrained fare | constraint satisfaction rate, optimality, abstention precision and recall on unsatisfiable queries |
| Document / policy | answer accuracy, Recall@5 and MRR for the gold passage, hallucination rate |
| Personalised | Recall@10, NDCG@10 |
| Composite | task success rate, steps taken |
| All | invalid-answer rate (headline), latency, LLM calls and tokens per query |

**Statistics:** 95% bootstrap confidence intervals; McNemar's test on paired correct/incorrect outcomes between systems. The human-written set is reported separately.

## 8. Timeline (January–April 2027)

| Weeks | Work |
|---|---|
| 1–2 | extend simulator, document corpus, benchmark generator, hand-check flyer gold |
| 3–4 | worker tools and verifier |
| 5–6 | LangGraph pipeline, reflector, answer composer; baselines S0–S2 |
| 7–8 | planner fine-tuning in Colab (1.5B, 3B), GGUF export |
| 9–10 | experiments, ablations, statistics |
| 11–12 | human-written set, error analysis, small demo screen |
| 13–16 | thesis writing, paper draft, final presentation |

## 9. Project layout and reuse

- New project folder: `E:\ATS\gt-agentic-travel-search`.
- Reuses `gt-ml-agency-recommender` (database and models) as the personalised-search tool. The recommender itself is not rewritten.
- Reuses the Flyer Service's airport and date normalisation, and its 46 flyers and 66 fares as real data.

## 10. Risks

| Risk | Mitigation |
|---|---|
| Synthetic queries make results look better than reality | held-out templates and routes in the test set; separate human-written set |
| Free-tier LLM limits | everything runs on local small models; the large-model reference uses a 100-query subset |
| Simulated documents are too easy | paraphrased wording, distractor documents with similar rules, hybrid retrieval measured against single methods |
| One semester is tight | the stretch goal (retriever fine-tuning) is optional; the core contribution needs only the planner, verifier and benchmark |

## 11. Closest related work and how this differs

| Work | What it does | Difference here |
|---|---|---|
| RAG (Lewis et al., 2020) | retrieve passages, then generate | PRV adds planning, typed tools and constraint verification |
| ReAct (Yao et al., 2022) | interleaves reasoning and tool calls | used as baseline S1; it has no explicit verifier or abstention |
| Reflexion (Shinn et al., 2023) | agents learn from verbal self-feedback | PRV's reflector repairs against explicit failed constraints, not free-form critique |
| Self-RAG (Asai et al., 2023), Corrective RAG (Yan et al., 2024) | the model critiques or corrects its own retrieval | these judge text relevance; PRV checks hard numeric and date constraints against database evidence |
| TravelPlanner (Xie et al., 2024) | benchmark of consumer travel itinerary planning with constraints | PRV targets B2B shorthand search across four problem types, with abstention on unsatisfiable requests |

## 12. References

- Building Agentic AI Systems (Packt), https://github.com/PacktPublishing/Building-Agentic-AI-Systems
- Lewis et al. (2020), Retrieval-augmented generation for knowledge-intensive NLP tasks, https://arxiv.org/abs/2005.11401
- Yao et al. (2022), ReAct: Synergizing reasoning and acting in language models, https://arxiv.org/abs/2210.03629
- Shinn et al. (2023), Reflexion: Language agents with verbal reinforcement learning, https://arxiv.org/abs/2303.11366
- Asai et al. (2023), Self-RAG, https://arxiv.org/abs/2310.11511
- Yan et al. (2024), Corrective retrieval augmented generation, https://arxiv.org/abs/2401.15884
- Xie et al. (2024), TravelPlanner: A benchmark for real-world planning with language agents, https://arxiv.org/abs/2402.01622
- Hu et al. (2021), LoRA: Low-rank adaptation of large language models, https://arxiv.org/abs/2106.09685
- Dettmers et al. (2023), QLoRA: Efficient finetuning of quantized LLMs, https://arxiv.org/abs/2305.14314
- Hu, Koren, Volinsky (2008), Collaborative filtering for implicit feedback datasets, https://doi.org/10.1109/ICDM.2008.22
- Ke et al. (2017), LightGBM, https://proceedings.neurips.cc/paper/2017/file/6449f44a102fde848669bdd9eb6b76fa-Paper.pdf
- Xu et al. (2020), LayoutLM, https://arxiv.org/abs/1912.13318
- Kim et al. (2022), Donut, https://arxiv.org/abs/2111.15664
