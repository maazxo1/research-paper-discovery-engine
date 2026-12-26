/**
 * The daily check's fixed searches and its verdict (doc 08 §6). Expected papers are named by
 * title, because doc ids change with every index build. The searches were chosen because the engine
 * answered them when the check was written: this finds what broke, it does not measure quality
 * (LitSearch and the behaviour tests do that).
 */
export interface CanaryCase {
  readonly q: string;
  /** The paper that must be found (compared without case and punctuation). */
  readonly title: string;
  /** The lowest acceptable position. */
  readonly within: number;
}

const byTitle = (title: string): CanaryCase => ({ q: title, title, within: 3 });

export const CASES: readonly CanaryCase[] = [
  byTitle("Attention Is All You Need"),
  byTitle("Deep Residual Learning for Image Recognition"),
  byTitle("BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"),
  byTitle("Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks"),
  byTitle("LightGBM: A Highly Efficient Gradient Boosting Decision Tree"),
  byTitle("Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"),
  byTitle("node2vec: Scalable Feature Learning for Networks"),
  byTitle("Optuna: A Next-generation Hyperparameter Optimization Framework"),
  byTitle("On Calibration of Modern Neural Networks"),
  byTitle("Mamba: Linear-Time Sequence Modeling with Selective State Spaces"),
  // An author and topic words.
  {
    q: "Kipf graph convolutional semi-supervised",
    title: "Semi-Supervised Classification with Graph Convolutional Networks",
    within: 10,
  },
  {
    q: "Hamilton inductive graphs",
    title: "Inductive Representation Learning on Large Graphs",
    within: 10,
  },
  {
    q: "Reimers sentence embeddings siamese",
    title: "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    within: 10,
  },
  {
    q: "Finn meta-learning fast adaptation",
    title: "Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks",
    within: 10,
  },
  {
    q: "Pennington global vectors",
    title: "GloVe: Global Vectors for Word Representation",
    within: 10,
  },
  // A description in other words than the title's.
  {
    q: "federated averaging of model updates from mobile devices",
    title: "Communication-Efficient Learning of Deep Networks from Decentralized Data",
    within: 10,
  },
  {
    q: "neural networks forget old tasks when trained on new ones",
    title: "Overcoming catastrophic forgetting in neural networks",
    within: 10,
  },
  {
    q: "step by step reasoning in prompts for large language models",
    title: "Chain-Of-Thought Prompting Elicits Reasoning in Large Language Models",
    within: 10,
  },
  {
    q: "how does language model loss depend on model size, data and compute",
    title: "Scaling Laws for Neural Language Models",
    within: 10,
  },
  {
    q: "object detection in a single network pass",
    title: "You Only Look Once: Unified, Real-Time Object Detection",
    within: 10,
  },
];

export interface CanaryResult {
  readonly case: CanaryCase;
  /** Titles in result order. */
  readonly titles: readonly string[];
  readonly degraded: readonly string[];
  readonly ms: number;
  readonly error: string | null;
}

const norm = (s: string): string =>
  s
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();

/** 1-based position of the expected paper, or null. */
export function rankOf(r: CanaryResult): number | null {
  const want = norm(r.case.title);
  const i = r.titles.findIndex((t) => norm(t) === want);
  return i < 0 ? null : i + 1;
}
export const found = (r: CanaryResult): boolean =>
  (rankOf(r) ?? Number.POSITIVE_INFINITY) <= r.case.within;

/** One known paper may slip (a new near-duplicate, say); two mean something changed. */
export const MAX_MISSED = 1;
/** Searches allowed without the vector side (a single timeout is no incident). */
export const MAX_DEGRADED = 2;
/** From a GitHub runner without an HTTP cache, a healthy search takes about a second or two. */
export const MAX_MEDIAN_MS = 6000;
/** The daily collection starts at 02:00 UTC. */
export const MAX_COLLECTION_AGE_MS = 36 * 3_600_000;

/** Whether the two models behind a search still answer. */
export interface ModelCheck {
  /** A search nobody made before, so its query vector had to come from the model. */
  readonly embedded: boolean;
  /** At least one page was reordered by the cross-encoder. */
  readonly reranked: boolean;
}

/** The problems worth an issue; empty when the site is healthy. */
export function problems(
  results: readonly CanaryResult[],
  collectedTo: string | null,
  now: number,
  models: ModelCheck = { embedded: true, reranked: true },
): string[] {
  const out: string[] = [];
  const runbook = "check the Worker logs for a retired model (doc 09 §7)";
  if (!models.embedded) out.push(`the embedding model did not answer a new search: ${runbook}`);
  if (!models.reranked) out.push(`no page was reranked: ${runbook}`);
  const failed = results.filter((r) => r.error !== null);
  for (const r of failed) out.push(`"${r.case.q}" failed: ${r.error}`);
  const answered = results.filter((r) => r.error === null);
  const missed = answered.filter((r) => !found(r));
  if (missed.length > MAX_MISSED) {
    for (const r of missed) {
      out.push(
        `"${r.case.q}" should find "${r.case.title}" in the top ${r.case.within}; found at ${rankOf(r) ?? "no position"}`,
      );
    }
  }
  const noVectors = answered.filter((r) => r.degraded.some((d) => d.startsWith("dense")));
  if (noVectors.length > MAX_DEGRADED) {
    const why = [...new Set(noVectors.flatMap((r) => r.degraded))].join(", ");
    out.push(`${noVectors.length} searches ran without vector search (${why})`);
  }
  const times = answered.map((r) => r.ms).sort((a, b) => a - b);
  const median = times[Math.floor(times.length / 2)] ?? 0;
  if (median > MAX_MEDIAN_MS) out.push(`searches took ${Math.round(median)} ms (median)`);
  // Null until the first collection: that is a site being set up, not one that broke.
  if (collectedTo !== null && now - Date.parse(collectedTo) > MAX_COLLECTION_AGE_MS) {
    out.push(`new papers have not been collected since ${collectedTo}`);
  }
  return out;
}
