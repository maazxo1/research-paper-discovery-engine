# 17: Demo script (6 minutes)

Live site: https://rpde.maazmalikmm7.workers.dev

## Before you start
1. **On the morning of the demo**, run this. It walks through every step below on the live site and takes about 20 seconds:
   ```
   pnpm --filter @rpde/web demo
   ```
   It must end with `ready`. It also saves the backup: ten screenshots and `demo.webm` in `out/demo`. If it names a step that failed, skip that step.
2. Copy `out/demo` to a USB stick or your phone.
3. Open the site once on the demo computer. Set the browser zoom so the back row can read it (125% to 150%).
4. Copy the searches from this page and paste them. Typing mistakes cost time.

## The walk

| Time | Do this | Say this |
|---|---|---|
| **0:00** | Open the home page. | "This is a search engine for research papers. It holds 1,044,636 papers, mostly computer science, and 19.3 million citations between them. It runs entirely on Cloudflare's free plan, so it costs nothing. That limit shaped the whole database design." |
| **0:30** | Search `Attention Is All You Need` | "First, the easy case. If you know the title, the paper comes first. In our tests that worked for 99.5% of titles." |
| **0:50** | Open the first result. Point at **Read full paper**, then scroll to **Similar papers** and the citation lists. | "We store titles, abstracts and citations, not the full text. This button opens a free copy when one exists." |
| **1:20** | Click **Citation map**. | "Papers that cite it are above, its references are below, and similar papers are level with it. This is a graph traversal. It runs in the browser, on adjacency lists stored in plain files." |
| **1:50** | Search `neural networks forget old tasks when trained on new ones` | "Now I don't know the title or the technical term. The field calls this *catastrophic forgetting*. I never typed 'catastrophic', but those papers come first." |
| **2:30** | Tick **Show ranking details** on the left. | "Every search uses two indexes. *Keyword* is the position in an inverted index. *Meaning* is the position in a vector index. Look at the first result: it is only number 158 by keyword, but number 1 by meaning. Keywords alone would have buried it. The two lists are merged, and then a trained model sets the order." |
| **3:10** | Untick it. Search `Kipf graph convolutional semi-supervised` | "An author's name and a few topic words, the way people remember papers." |
| **3:30** | Search `how does language model loss depend on model size, data and compute` | "A full question. The first result is the paper that answers it, *Scaling Laws for Neural Language Models*." |
| **3:55** | Search `learned index structures database` | "One for this course: replacing a B-tree with a trained model." |
| **4:15** | Search `author:hinton year:2014..2017 distillation` | "It also has a query language, with fields, year ranges and exact phrases. This asks for what Hinton wrote about distillation in those years. A parser turns it into a query plan." |
| **4:40** | Open `/p/doi:10.1002/jgt.22177` (keep it ready in a second tab). | "This paper was withdrawn. The engine warns you here, and leaves such papers out of search results." |
| **5:00** | Stay on the page and talk. | "Three design points. **One:** the index is about 15,800 read-only files. The browser downloads only the pieces a search needs, so there is no database server to pay for. **Two:** new papers go into a small SQL database first and are merged into the big index later, the same idea as an LSM tree. **Three:** we wrote down each pass rule before its test, and several ideas failed and were dropped." |
| **5:40** | Finish. | "It is not a replacement for Google Scholar. It finds about 78% of well-known papers from a description, and it searches abstracts only. But it is a complete search engine, measured end to end, at zero cost." |

## If something goes wrong
| Problem | Do this |
|---|---|
| No internet | Play `out/demo/demo.webm`, or show the screenshots in order. The words above still fit. |
| A search is slow | Keep talking. Keyword results appear first, and the final order follows. |
| The final order looks different | The last ranking step has a daily limit. Without it the order is slightly less accurate, but every paper in this script is still on the first page. |
| Someone asks for their own search | Say yes. Prefer a computer science topic. If it finds nothing useful, say that coverage is 1 million papers, not 200 million. |

**Avoid these two searches.** They are known misses: `Hamilton inductive graphs` and `federated averaging of model updates from mobile devices`. If someone asks about weaknesses, they are honest examples.

## Questions you may get
| Question | Short answer |
|---|---|
| Why not use Elasticsearch or a normal database? | They need a server that runs all the time, and that is not free. Files on a content network are. |
| How is the keyword index built? | An inverted index. Each word has a list of papers, best matches first and compressed. Common words keep only their 20,000 strongest entries. |
| How does the vector index avoid comparing a million vectors? | The vectors are grouped into clusters, and only the closest clusters are read. Short codes give a first ranking, and the best candidates are compared more precisely. |
| How do you know the results are good? | Three kinds of tests: LitSearch, a public benchmark with expert labels; judged searches; and title and author lookups. Changes are compared with significance tests. |
| Who judged the searches? | An AI model graded most of them. We measured how well it agrees with human experts on public collections. The report states this limit. |
| What was the hardest part? | The free plan gives each request about 10 ms of processor time. The first version searched on the server and used far too much, so the search moved into the browser. |
| Does it update itself? | It collects new papers every day. The weekly job that merges them into the index is built and has been rehearsed, but is not switched on yet. |
| What did not work? | Training the ranker on citations, two ways of boosting well-known papers, and showing same-day papers in search. Each failed a rule we set beforehand. |
| Did you use AI tools to build it? | Answer truthfully, and follow your course's rules. |
