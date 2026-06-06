"""Post-build script: import additional DrugBank drugs into existing Kuzu KG.

Run AFTER cartikg build completes:
    python scripts/import_drugbank_post.py
"""

import sys
from pathlib import Path
import kuzu

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from cartikg.integration.drugbank_api import OA_RELEVANT_DRUGS
from cartikg.data.paths import kuzu_path


def import_drugs():
    db_path = kuzu_path()
    if not Path(db_path).exists():
        print(f"KG not found at {db_path}. Run 'cartikg build' first.")
        sys.exit(1)

    db = kuzu.Database(str(db_path))
    conn = kuzu.Connection(db)

    # Check existing drug count
    result = conn.execute("MATCH (d:Drug) RETURN count(d) AS cnt")
    while result.has_next():
        row = result.get_next()
        existing = row[0]
    print(f"Existing Drug nodes: {existing}")

    added = 0
    updated = 0
    edges_added = 0

    for drug in OA_RELEVANT_DRUGS:
        db_id = drug["drugbank_id"]
        name = drug["name"]
        approved = drug.get("fda_approved", False)
        mechanism = drug.get("mechanism", "")
        action = drug.get("action", "")

        # Check if drug exists (id is the PK) - use parameterized query
        check = conn.execute(
            "MATCH (d:Drug {id: $id}) RETURN count(d) AS cnt",
            {"id": db_id}
        )
        count = 0
        while check.has_next():
            row = check.get_next()
            count = row[0]

        if count > 0:
            # Update existing drug
            conn.execute(
                "MATCH (d:Drug {id: $id}) SET d.fda_approved = $approved, "
                "d.mechanism = $mechanism, d.source = 'DrugBank_curated'",
                {"id": db_id, "approved": approved, "mechanism": mechanism}
            )
            updated += 1
        else:
            # Create drug node
            conn.execute(
                "CREATE (d:Drug {id: $id, name: $name, "
                "fda_approved: $approved, mechanism: $mechanism, "
                "source: 'DrugBank_curated'})",
                {"id": db_id, "name": name, "approved": approved,
                 "mechanism": mechanism}
            )
            added += 1

        # Add target edges (skip duplicate edges)
        for target in drug["targets"]:
            # Check if edge already exists
            edge_check = conn.execute(
                "MATCH (d:Drug {id: $drug_id})-[e:DRUG_TARGETS_GENE]->"
                "(g:Gene {symbol: $symbol}) RETURN count(e) AS cnt",
                {"drug_id": db_id, "symbol": target}
            )
            edge_exists = False
            while edge_check.has_next():
                row = edge_check.get_next()
                edge_exists = row[0] > 0

            if edge_exists:
                continue

            # Verify gene exists
            gene_check = conn.execute(
                "MATCH (g:Gene {symbol: $symbol}) RETURN count(g) AS cnt",
                {"symbol": target}
            )
            gene_count = 0
            while gene_check.has_next():
                row = gene_check.get_next()
                gene_count = row[0]

            if gene_count > 0:
                conn.execute(
                    "MATCH (d:Drug {id: $drug_id}), "
                    "(g:Gene {symbol: $symbol}) "
                    "CREATE (d)-[:DRUG_TARGETS_GENE {action: $action, "
                    "confidence: 0.9, source: 'DrugBank_curated'}]->(g)",
                    {"drug_id": db_id, "symbol": target, "action": action}
                )
                edges_added += 1

        if (added + updated) % 20 == 0:
            print(f"  Processed {added + updated} drugs, {added} added, "
                  f"{updated} updated, {edges_added} edges...")

    print(f"\nImport complete:")
    print(f"  Drugs added: {added}")
    print(f"  Drugs updated: {updated}")
    print(f"  Drug-target edges added: {edges_added}")

    # Final count
    result = conn.execute("MATCH (d:Drug) RETURN count(d) AS cnt")
    while result.has_next():
        row = result.get_next()
        total = row[0]
    print(f"  Total Drug nodes: {total}")


if __name__ == "__main__":
    import_drugs()
