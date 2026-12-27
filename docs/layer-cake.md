# The layer cake

Status: prototype. Built: the observer, model and reasoner layers, mesh layers through the mesh
link, the layer report in the chat, and the two-mesh demo. Not built: learned plans, the
federation channel for mesh layers, revocation and deletion duties. Design:
architecture/model-multiplexer-spec.md, "Layer cake and the network observer".

In layer mode, one question goes through several layers, and a network observer plans and combines
them. Each layer adds what it knows: a model, this node's knowledge and reasoner, or another mesh's
knowledge under a signed agreement. The reply shows which layers ran, where, how long each took,
and every fact used with its lineage.

## Turning it on

In the chat, open the **+** menu and tick **Layers**. The switch shows only where layer mode can
change the answer: the node has a `layers.json`, or its knowledge store holds imported facts
(`brahma knowledge import`, or chats you brought from Claude or ChatGPT). Without either, the
plan is the primary model alone, the same as a plain chat, so the switch is hidden. Through the API, send `"mode": "layers"` or
`"model": "brahma/auto:deep"` to `/api/chat`. Layer mode is the node owner's: members can't use it,
because mesh layers send the question's terms to partner meshes.

## Layers

| Kind | What it adds | Where it runs |
|---|---|---|
| `model` | A model on this node with an instruction: the general model, or a specialist the observer adds when the question names one of its domains | This node's engines (multimodel.py) |
| `reasoner` | Imported facts in this node's knowledge store (not those read from chats here) near the terms the question names, and what the reasoner derives from them | This node ([knowledge.md](knowledge.md)) |
| `mesh` | Conclusions another mesh derives from its own facts and the facts our agreement lets us send | The partner mesh ([mesh-policy.md](mesh-policy.md)) |

`BRAHMA_HOME/layers.json` lists them. Without one, the plan is the reasoner (unless knowledge is off)
and the primary model.

```json
{"layers": [
  {"name": "oncology-knowledge", "kind": "reasoner"},
  {"name": "pharma-mesh", "kind": "mesh", "peer": "ed25519:pharma-mesh"},
  {"name": "general", "kind": "model"},
  {"name": "coder", "kind": "model", "model": "qwen-coder", "domains": ["python", "stack trace"]}],
 "combiner": "", "max_model_layers": 2}
```

A layer with `domains` is added only when the question names one of them as whole words. A mesh
layer without `domains` is asked every time. `timeout_s` (default 180) bounds each layer.

## How a question runs

1. **Facts.** The reasoner and mesh layers run in parallel.
2. **Drafts.** The model layers run in parallel. Each gets the facts as a numbered list, with
   status (fact, hypothesis, known) and lineage, plus its own instruction. With one draft, its reply
   streams to the chat.
3. **Combine.** With several drafts, one model writes the answer from the drafts and the facts. If
   the drafts agree (word overlap 0.85 or more), the first is returned and the combiner is skipped.

A layer that fails or runs out of time drops out. The answer comes from the rest, and the report
names the missing layer. Facts the layers find are not written back into the knowledge store, and
layer-mode replies are not read for facts: a hypothesis stays a hypothesis.

## The mesh link

`brahma/meshlink.py` carries mesh layers: signed JSON over HTTP, for this prototype. Each mesh has a
`BRAHMA_HOME/meshlink.json` with its BMP policy, its partners' URLs, keys and policies, and a salt.
Its derive endpoint is served by:

```bash
brahma meshlink serve
```

A home with no node can serve it, so a mesh can be knowledge only. The asking side:

1. finds the terms the question names in its own store;
2. sends the partner those terms and the facts near them that its export allows (predicates,
   minimum confidence, sources). The question's own text is never sent;
3. signs the request with its node key, and checks the reply's signature with the partner's key.

The partner checks the signature, the clock (5 minutes) and the nonce. It keeps only the sent facts
its import allows, runs its reasoner over those and its own facts, and returns each conclusion that
used one of the sent facts:

* as a `hypothesis`, or `known` when its own record already has it (for example, a drug already
  approved for that disease);
* with lineage: the asker's premises in full, and its own premises as ids the asker can't read
  back unless its export says `reshare: attributed` or `open`;
* with the terms the conclusion inherits (`meshpolicy.derived_terms`): the stricter value of each
  field, for example `reshare: none` and `derive: notify`;
* with confidence: the product of each premise's confidence and the trust in its mesh.

Every body sent and received is written to `BRAHMA_HOME/meshlink-traffic.jsonl`.

Other commands:

```bash
brahma meshlink key                        # this node's public key, for a partner's meshlink.json
brahma meshlink ask --partner ed25519:pharma-mesh --question "What could treat GIST?"
brahma knowledge import --file facts.tsv   # curated facts (source "curated", confidence 0.9)
```

## The demo

An oncology mesh holds gene-tumour facts. A pharma mesh holds drug-target facts, the indications
each drug is approved for, and rules such as
`candidate_for(?d, ?t) :- inhibits(?d, ?g), mutated_in(?g, ?t)`. Five later approvals are held out of
both meshes. Neither mesh can derive them alone:

| Drug | Later approval | Approved |
|---|---|---|
| imatinib | gastrointestinal stromal tumor | 2002 |
| trastuzumab | HER2-positive gastric cancer | 2010 |
| crizotinib | ROS1-positive non-small cell lung cancer | 2016 |
| vemurafenib | Erdheim-Chester disease | 2017 |
| dabrafenib | anaplastic thyroid cancer | 2018 |

Every fact and case in `brahma/demos/layercake_data.json` names its source.

Without a model:

```bash
python -m brahma.demos.layercake offline            # add --blind for coded names
```

On real nodes:

```bash
BRAHMA_HOME=~/brahma-onc brahma init --model granite
python -m brahma.demos.layercake setup --onc-home ~/brahma-onc --pharma-home ~/brahma-pharma
BRAHMA_HOME=~/brahma-pharma brahma meshlink serve          # terminal 1
BRAHMA_HOME=~/brahma-onc brahma run                        # terminal 2
python -m brahma.demos.layercake run --onc-home ~/brahma-onc --pharma-home ~/brahma-pharma \
  --gate gate.json
```

`run` asks each question in layer mode, then the model alone, then each mesh's reasoner alone. It
checks the traffic log: the question text must never leave, no pharma premise may come back
readable, and only exported predicates may be sent. Results go to `layercake-results.json` in the
oncology home. `gate.json` holds the pass marks, written before the run, for example
`{"layer_cake_min": 0.8, "baseline_max": 0.2}`. Without it, the run reports its numbers and no
verdict.

`--blind` (on `setup` and `run`) replaces every drug, gene and disease name with a code. A model can
know these approvals from its training data; with codes it can't, and only the meshes' facts can
produce the candidates.

## Limits

* Plans come from rules (named domains), not from measured outcomes yet.
* The mesh link is HTTP with signed bodies, not the federation channel, and has no TLS of its own:
  run it on loopback or behind TLS. It doesn't honour `exclude_classes`, `aggregate_min`,
  revocation or deletion duties yet.
* Matching terms is literal: the question has to name a term the store holds.
* A small model can misstate the facts it was given. The report keeps them exact, so check the
  answer against it.
