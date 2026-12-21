# CartiKG target source index v1

This companion to [CartiKG KG v0.1.0](https://github.com/dr-yi-zhang/CartiKG/releases/tag/v0.1.0) links drug-to-gene rows to historical extractions. It is not a replacement database. The corresponding software ships the same CSV and manifest. The ZIP is for separate archival and verification, not for extraction over the database.

## Scope

The release has 2,012 drug-to-gene rows. Of 1,739 rows marked as literature extractions, 1,579 have a unique forward extraction with the same mapped endpoints, action and stored confidence, a consistent source PMID and a contiguous passage in the corresponding historical abstract after whitespace folding. These links cover 805 PMIDs. The 160 remaining literature rows and 273 other rows are not linked. Ambiguous records, reversed roles, benchmark-only matches, and passages requiring additional punctuation or typography matching were not promoted.

This post hoc reconstruction was not part of the original retrieval experiments. A linked passage may be off-topic, describe altered expression, refer to another context, or concern computational docking. It does not validate the relation, physical binding, disease indication or efficacy. A gene-to-disease citation is **not** a drug-to-gene citation.

## Access

With the updated package and the compatible local KG:

```sh
cartikg evidence --drug Quercetin
cartikg evidence --pmid 40963712 --json
```

```python
from cartikg.data.paths import kuzu_path
from cartikg.graph import GraphTraversal, KuzuStore

with KuzuStore(kuzu_path(), read_only=True) as store:
    rows = GraphTraversal(store).target_evidence(drug_id="DRUGBANK:DB12672")
    for r in rows:
        print(r["gene_symbol"], r["action"], r["status"], r["target_url"])
```

The website presents these sources separately from association evidence. No key or remote fetch is needed. In the original release 1,576 links have locally verifiable passages; three are PMID-only. A missing or changed abstract suppresses the excerpt. If the target table differs, the overlay is disabled, even where a name or offset appears to match.

In Graph Explorer, search for a drug, gene or publication. Drug Repurposing and Query Chat
show the targeting rows contributing to each candidate, not every target of the compound.
KG Statistics offers the complete CSV and manifest for a matching graph. The per-candidate
download is a local report, not the public index. In Python, pass
`include_target_evidence=True` to `GraphTraversal` or `GraphRAG` to attach source rows
to retrieval results. Recovered text is not supplied to the synthesis model.

## File contract

The public CSV contains only integer coordinates, PMIDs and SHA-256 digests. No titles, passages, raw caches, author workbooks, model outputs or ambiguous candidate lists are included. The hash manifest identifies the source KG, the ordered targeting table and the exact CSV bytes.

- `target_offset`: Kuzu relationship offset in DRUG_TARGETS_GENE. Not portable to a different table. The manifest's table fingerprint is SHA-256 of the UTF-8 encoding of the ordered array below, serialized with Python `json.dumps(rows, ensure_ascii=False, separators=(",", ":"), allow_nan=False)`.
- `pmid`: PubMed identifier of the recovered extraction source.
- `start`, `end`: zero-based Unicode character positions in the original abstract, excluding the end position. The fragment need not be a complete sentence.
- `abstract_sha256`, `excerpt_sha256`: hashes of the exact UTF-8 text, without normalization. Verify both before displaying a passage. Do not transfer offsets to a different rendering of an abstract.

```cypher
MATCH (d:Drug)-[t:DRUG_TARGETS_GENE]->(g:Gene)
RETURN offset(id(t)), d.id, g.id, t.action, t.confidence, t.source, d.name, g.symbol
ORDER BY offset(id(t))
```

Cite the KG version, this index version and the individual source articles consulted. No third-party abstract text is licensed or distributed by this index.
