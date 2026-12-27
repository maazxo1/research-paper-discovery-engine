# 15. Training data for the learned ranker: research and plan

Written 2026-12-24 after ADR-034: the LambdaMART ranker trained on citation contexts
(CitCtx) beat fusion on its own test split and lost to it on held-out LitSearch (nDCG@10
0.257 vs 0.442, even with popularity balancing). This note collects what production search
engines and the research literature do about training data, and turns it into a plan.

## 1. What others do

### Production scholarly search
- **Semantic Scholar** reranks the top results of an Elasticsearch first stage with a
  LightGBM LambdaRank model over ~22 features: text match on title, abstract, venue and
  author, language-model scores, citations and recency. Their write-up reports that about a
  third of the training data failed "sensibility checks" (labels that contradicted citation
  counts, recency and text match) and was removed, for a 10–15% gain; that a few rules are
  applied after the model (exact year match, quoted phrases); and that the model was judged
  on a hand-built set of 250 real queries with per-component criteria (author, venue, year,
  text) rather than nDCG alone, then confirmed by an A/B test (+8% clicks per query). The
  reranker is published ([s2search](https://github.com/allenai/s2search)).
- **Google Scholar** weighs citation counts more than any other factor (Beel & Gipp 2009,
  1.36M articles), which helps for popular topics and is criticised for burying less cited
  work (a "Matthew effect").
- **Citation-derived ground truth is biased toward popular papers.** A 2026 study of local
  citation recommendation argues that systems trained and evaluated on the citation graph
  may "simply learn to replicate existing popularity"; it builds its test set from review
  papers instead, and finds no preference for citations or recency there (Basseri et al.,
  arXiv 2610.15832). That is the failure measured in ADR-034.

### Labels without click logs
- **LLM relevance labels work for training, if calibrated.** Bing replaced crowd labels with
  LLM labels selected for agreement with a small set of real searcher preferences; the
  labels matched human accuracy and trained "notably better rankers" (Thomas et al.,
  SIGIR 2024). UMBRELA reproduces this with open prompts for TREC.
- **LLM labels vs clicks.** LLM labels judge semantic relevance well and are better than
  clicks for medium- and low-frequency queries; clicks capture authority and usefulness
  among similar documents for frequent queries. Combining both (warm-start on LLM labels,
  then add clicks for frequent queries) beats either (Yu et al., arXiv 2511.06635). A new
  engine has no clicks and mostly tail queries, which is the LLM-label regime.
- **Known judge failures.** LLM judges are lenient (label inflation), can be fooled by
  keyword stuffing, and favour LLM-based rankers, so a system tuned and judged by the same
  kind of model is graded too kindly ("circularity"; Faggioli et al. 2023; Balog et al.,
  arXiv 2503.19092; Clarke & Dietz, arXiv 2412.17156). The counter-measures are: a human
  audit with an agreement statistic, more than one judge family, and judges that are not
  ranking features. Where no in-house labels exist, the audit can use public collections
  whose relevance grades come from human experts (section 3, step 3).

### Queries without users
- **Generate queries from documents, then filter.** InPars and Promptagator have an LLM
  write a query for a sampled document and keep it only if a retriever ranks that document
  high (consistency filtering); rerankers trained on the result reach the state of the art
  on BEIR (InPars-v2, arXiv 2301.01820; Promptagator, arXiv 2209.11755).
- **For scientific search**, LitSearch itself was made this way: GPT-4 rewrote citing
  paragraphs into literature-search questions, which experts checked. Question-style
  queries generated from masked excerpts are often better than extracted keywords
  (arXiv 2506.08196). Plain generation tends to repeat a paper's main concept; asking for
  concepts not yet covered gives more diverse queries (CCQGen, arXiv 2601.00567).

### When the training queries differ from real ones
- Learning to rank under query shift is covariate shift: reweight training queries toward
  the target distribution (the query-level weighting of ADR-034), and keep the training mix
  close to the queries the system will see (MS-Shift and domain-generalisation work,
  arXiv 1902.04484). A practitioner report trained LambdaMART on LLM grades of top-30
  candidates and shipped it only if it beat retrieval order on a golden set; it did not, so
  it was not installed. A ship gate is standard, not a formality.

### Later: real users at $0
- Interleaving (team draft) compares two rankers on live traffic with far fewer queries than
  an A/B test (Chapelle et al., TOIS 2012), and click-based learning needs position-bias
  correction (unbiased LambdaMART, arXiv 1809.05818). Both need traffic a course project
  may not have; they are future work, not part of Phase 3.

## 2. What this means for RPDE

| Problem seen | Cause (evidence) | Fix |
|---|---|---|
| Ranker learned "cited = relevant" | CitCtx labels come from citations: 96% of targets in the top popularity fifth | Labels from relevance judgements (LLM, audited), not from citations |
| Lost on LitSearch even without citation features | Training queries are citing sentences; users type questions, keywords, titles, names | Train on queries that look like user queries: generated questions and keywords, plus the 200 template queries |
| Too little data outside popular papers | Corpus selection by citation threshold, CitCtx targets | Generate queries from papers sampled evenly across popularity strata |
| Hard to tell if a ranker is better | One held-out benchmark (LitSearch) that must stay untouched | Held-out judged split as the ship gate; LitSearch once, afterwards; a small "unit test" query set like Semantic Scholar's |

## 3. Plan

1. **Queries (local GPU, $0).** Sample ~1,000 papers evenly across the five popularity
   strata, never a LitSearch gold paper. For each, `qwen3:8b` writes one query in one of
   the four classes (a literature-search question, 2–4 keywords, a title fragment, an author
   + topic query). Keep a query only if its source paper is in its own candidate pool (the
   top 150 the ranker reorders), as in InPars/Promptagator: a ranker cannot learn from a
   query whose answer it never sees.
2. **Labels.** Pool the top 30 of lexical, dense, RRF and (where present) LTR for each
   query; grade with both judges (UMBRELA 0–3) and average; the source paper keeps at
   least grade 2. Apply Semantic Scholar's sensibility check: drop a query whose labels make
   no sense (no paper graded ≥ 2, or every paper graded ≥ 2).
3. **Audit against human experts, without new human labelling.** Grade a stratified sample
   of pairs from two public collections with expert grades and report Cohen's κ (quadratic
   weights) per judge and for their average, plus the inflation rate (judge grade above
   the human grade). Choose how to combine the judges by this agreement, as Bing chose its
   prompt (Thomas et al.):
   * **CSFCube** (NeurIPS 2021): 50 computer-science query papers, candidate pools judged
     0–3 by four graduate-level annotators with high agreement; same domain and scale as
     ours, though its queries are whole abstracts with a facet (Mysore et al.).
   * **TREC-COVID**: NIST assessors' graded judgements of scientific articles for 50
     topics; a second domain, to see whether judge behaviour is stable.
   Limitations, to state in the report: neither collection has our query styles (keywords,
   title lookups, author + topic), and no human checks our own pool. Agreement between the
   two judge families on our pool is reported as well. (The project owner does not do
   manual labelling; `tools/label-ui` stays available but is not part of the plan.)
4. **Training.** LambdaMART on judged queries (GroupKFold by query; fewer leaves and more
   regularisation for ~1,200 queries), CitCtx kept only as a down-weighted auxiliary set
   for the natural-language class, popularity weights from ADR-034, citation features
   monotone. Model selection on the judged dev split, stratified by popularity.
5. **Ship gate.** Ship only if the ranker beats C0 on the held-out judged split overall and
   in the low-popularity strata, then run LitSearch once and report it whatever it says.
6. **Behaviour tests.** A small fixed set of queries with expected outcomes (an exact title
   finds its paper first, an author + topic query finds that author), in the spirit of
   Semantic Scholar's 250-query benchmark, run in CI on the sample index.

**Cost.** Generation and judging of ~1,000 queries × ~70 pooled papers × 2 judges is about
14 GPU-hours at the measured 2.7 pairs/s; judging only the top 20 brings it near 9. No
accounts, no paid services.

## Sources
- Semantic Scholar reranker: [s2search](https://github.com/allenai/s2search) · write-up (mirror): [Building a Better Search Engine for Semantic Scholar](https://frutik.github.io/awesome-search/Articles/Building-a-Better-Search-Engine-for-Semantic-Scholar)
- Beel & Gipp 2009, Google Scholar and citation counts: [preprint](https://isg.beel.org/pubs/Google%20Scholar's%20Ranking%20Algorithm%20-%20The%20Impact%20of%20Citation%20Counts%20--%20preprint.pdf)
- Basseri et al. 2026, citation recommendation without graph signals: [arXiv 2610.15832](https://arxiv.org/abs/2610.15832)
- Thomas et al. 2024, LLMs predict searcher preferences: [arXiv 2309.10621](https://arxiv.org/abs/2309.10621)
- Yu et al. 2025, LLM annotations vs clicks for LTR: [arXiv 2511.06635](https://arxiv.org/abs/2511.06635)
- UMBRELA: [arXiv 2406.06519](https://arxiv.org/html/2406.06519v1) · judge critiques: [arXiv 2412.17156](https://arxiv.org/pdf/2412.17156), [arXiv 2503.19092](https://arxiv.org/html/2503.19092v2), [Faggioli et al. 2023](https://arxiv.org/pdf/2304.09161)
- InPars-v2: [arXiv 2301.01820](https://arxiv.org/pdf/2301.01820) · Promptagator: [arXiv 2209.11755](https://arxiv.org/pdf/2209.11755.pdf) · InPars toolkit: [arXiv 2307.04601](https://arxiv.org/html/2307.04601v1)
- LitSearch: [arXiv 2407.18940](https://arxiv.org/abs/2407.18940v2) · question generation for citation recommendation: [arXiv 2506.08196](https://arxiv.org/html/2506.08196v1) · CCQGen: [arXiv 2601.00567](https://arxiv.org/html/2601.00567)
- LTR under query shift: [arXiv 1902.04484](https://ar5iv.labs.arxiv.org/html/1902.04484) · practitioner ship gate: [intelligent-search PR #7](https://github.com/Agent299/intelligent-search/pull/7)
- CSFCube: [arXiv 2103.12906](https://arxiv.org/abs/2103.12906v2) · data: github.com/iesl/CSFCube
- TREC-COVID and LLM-assisted judging: [LARA, arXiv 2411.06877](https://arxiv.org/html/2411.06877v4)
- Interleaving: [Chuklin et al. 2015](https://irlab.science.uva.nl/wp-content/papercite-data/pdf/chuklin-comparative-2015.pdf) · unbiased LambdaMART: [arXiv 1809.05818](https://arxiv.org/pdf/1809.05818)
