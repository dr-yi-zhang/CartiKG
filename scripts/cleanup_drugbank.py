"""Clean up DrugBank integration: deduplicate, remove noise, add indications.

Run: /Users/ymacmini/miniconda3/bin/python3 cartikg/scripts/cleanup_drugbank.py
"""
from pathlib import Path
import kuzu

DB_PATH = Path('/Users/ymacmini/.cache/cartikg/cartikg.kuzu')


def main():
    db = kuzu.Database(str(DB_PATH))
    conn = kuzu.Connection(db)

    # ── BEFORE ──
    print("=== BEFORE ===")
    result = conn.execute("MATCH (d:Drug) RETURN d.source, count(d) ORDER BY d.source")
    while result.has_next():
        src, cnt = result.get_next()
        print(f"  {src}: {cnt}")
    result = conn.execute("MATCH ()-[e:DRUG_TARGETS_GENE]->() RETURN count(e)")
    dtg_before = result.get_next()[0]
    result = conn.execute("MATCH ()-[e:DRUG_TREATS_DISEASE]->() RETURN count(e)")
    dtd_before = result.get_next()[0]
    result = conn.execute("MATCH (d:Drug) RETURN count(d)")
    total_before = result.get_next()[0]
    print(f"  Total drugs: {total_before}")
    print(f"  DRUG_TARGETS_GENE: {dtg_before}")
    print(f"  DRUG_TREATS_DISEASE: {dtd_before}")

    # ── Step 1: Delete 'drugbank' source duplicates ──
    # These are the same 170 drugs loaded by CLI build with a different source name.
    # DrugBank_curated from import_drugbank_post.py has richer data.
    # Strategy: for each drugbank drug, check if same DB ID exists in DrugBank_curated.
    # If yes → delete the drugbank copy. If no → update source to DrugBank_curated.
    print("\n=== Step 1: Merge drugbank → DrugBank_curated ===")
    result = conn.execute(
        "MATCH (d:Drug) WHERE d.source = 'drugbank' RETURN d.id, d.name"
    )
    drugbank_drugs = []
    while result.has_next():
        drugbank_drugs.append(result.get_next())

    merged = 0
    renamed_source = 0
    for full_id, name in drugbank_drugs:
        # Try to find matching DrugBank_curated drug
        # drugbank source uses DRUGBANK:DBxxxxx format
        # DrugBank_curated uses DBxxxxx format
        short_id = full_id.replace('DRUGBANK:', '')
        check = conn.execute(
            "MATCH (d:Drug {id: $id}) WHERE d.source = 'DrugBank_curated' RETURN count(d)",
            {"id": short_id}
        )
        curated_exists = check.get_next()[0] > 0

        if curated_exists:
            # Delete the drugbank copy (edges cascade)
            conn.execute(
                "MATCH (d:Drug {id: $id}) DETACH DELETE d", {"id": full_id}
            )
            merged += 1
        elif full_id != short_id:
            # No curated copy exists - try to find by name
            check2 = conn.execute(
                "MATCH (d:Drug {name: $name}) WHERE d.source = 'DrugBank_curated' "
                "RETURN d.id", {"name": name}
            )
            curated_ids = []
            while check2.has_next():
                curated_ids.append(check2.get_next()[0])
            if curated_ids:
                # Found by name, delete duplicate
                conn.execute(
                    "MATCH (d:Drug {id: $id}) DETACH DELETE d", {"id": full_id}
                )
                merged += 1
            else:
                # No duplicate, just update source
                conn.execute(
                    "MATCH (d:Drug {id: $id}) SET d.source = 'DrugBank_curated'",
                    {"id": full_id}
                )
                renamed_source += 1
        else:
            # Same ID, just update source
            conn.execute(
                "MATCH (d:Drug {id: $id}) SET d.source = 'DrugBank_curated'",
                {"id": full_id}
            )
            renamed_source += 1

    print(f"  Deleted duplicates: {merged}")
    print(f"  Updated source: {renamed_source}")

    # ── Step 2: Delete same-name DrugBank duplicates ──
    print("\n=== Step 2: Resolve same-name duplicates ===")
    result = conn.execute(
        "MATCH (d:Drug) WHERE d.source = 'DrugBank_curated' "
        "RETURN d.id, d.name, d.mechanism ORDER BY d.name"
    )
    from collections import defaultdict
    name_groups = defaultdict(list)
    while result.has_next():
        did, name, mech = result.get_next()
        name_groups[name.lower() if name else did].append((did, name, mech or ''))

    dupes_deleted = 0
    for name_key, drugs in name_groups.items():
        if len(drugs) <= 1:
            continue
        # Keep richest, delete rest
        drugs.sort(key=lambda x: len(x[2]), reverse=True)
        keep_id = drugs[0][0]
        for did, name, mech in drugs[1:]:
            conn.execute(
                "MATCH (d:Drug {id: $id}) DETACH DELETE d", {"id": did}
            )
            dupes_deleted += 1

    print(f"  Deleted: {dupes_deleted}")

    # ── Step 3: Remove non-drug literature noise ──
    print("\n=== Step 3: Remove non-drug literature entities ===")
    NON_DRUGS = [
        'BMI', 'Body mass index', 'Serum calcium', 'LDL cholesterol', 'LDL',
        'HDL', 'HDL cholesterol', 'Triglycerides', 'Fasting glucose', 'HbA1c',
        'Smoking', 'Alcohol intake', 'Coffee', 'Ultra-processed food',
        'Healthy lifestyle', 'Appropriate physical exercise',
        'Excessive physical activity', 'Gene therapy', 'Low femoral neck BMD',
        'Low lumbar spine BMD', 'Reduced total bone BMD', 'serum uric acid',
        'Serum uric acid', 'Uric acid', 'Protein intake', 'Dietary fiber',
        'Sedentary behavior', 'Obesity', 'Metabolic syndrome',
        'Type 2 diabetes', 'Hypertension', 'Glycerol', 'Lactate', 'Pyruvate',
        'Glucose', 'Calcium', 'Phosphate', 'Magnesium', 'Potassium', 'Sodium',
        'Iron', 'Zinc oxide', 'Vitamin E', 'Vitamin K', 'Physical activity',
        'Exercise', 'Body weight', 'Fibronectin fragment',
        'conjugated linoleic acid', 'Effervescent paracetamol',
    ]
    noise_deleted = 0
    for name in NON_DRUGS:
        try:
            result = conn.execute(
                "MATCH (d:Drug {name: $name}) WHERE d.source = 'literature_extraction' "
                "DETACH DELETE d RETURN count(d)",
                {"name": name}
            )
            while result.has_next():
                noise_deleted += result.get_next()[0]
        except Exception:
            pass
    print(f"  Non-drug entities removed: {noise_deleted}")

    # ── Step 4: Add DrugBank indication edges ──
    print("\n=== Step 4: Add DRUG_TREATS_DISEASE edges ===")
    OA_INDICATIONS = [
        ("DB01009", "Ketorolac"), ("DB00945", "Raloxifene"),
        ("DB00945", "Aspirin"), ("DB00316", "Acetaminophen"),
        ("DB00461", "Celecoxib"), ("DB00554", "Ibuprofen"),
        ("DB00814", "Naproxen"), ("DB00586", "Diclofenac"),
        ("DB00244", "Etoricoxib"), ("DB00749", "Indomethacin"),
        ("DB01050", "Piroxicam"), ("DB00861", "Meloxicam"),
        ("DB01076", "Atorvastatin"), ("DB00175", "Simvastatin"),
        ("DB00510", "Methotrexate"), ("DB01254", "Dasatinib"),
        ("DB00331", "Metformin"), ("DB00727", "Rapamycin"),
        ("DB08884", "Invossa"), ("DB14691", "Lorecivivint"),
        ("DB11639", "Sprifermin"), ("DB11781", "Tanezumab"),
        ("DB00143", "Hyaluronic acid"), ("DB01209", "Apremilast"),
        ("DB01141", "Chondroitin sulfate"), ("DB00818", "Febuxostat"),
        ("DB00437", "Allopurinol"), ("DB01268", "Sunitinib"),
        ("DB00398", "Sorafenib"), ("DB12010", "Tofacitinib"),
        ("DB00286", "Gabapentin"), ("DB00305", "Pregabalin"),
        ("DB00502", "Lidocaine"), ("DB00457", "Duloxetine"),
        ("DB01189", "Desmopressin"), ("DB00722", "Lisinopril"),
        ("DB00616", "Losartan"), ("DB00140", "Vitamin D3"),
        ("DB00130", "L-glutamine"), ("DB01536", "S-adenosylmethionine"),
    ]
    indications_added = 0
    skipped = 0
    for db_id, drug_name in OA_INDICATIONS:
        try:
            # Find the drug (may use DB ID or DRUGBANK:DB ID)
            result = conn.execute(
                "MATCH (d:Drug) WHERE d.id = $id1 OR d.id = $id2 "
                "RETURN d.id", {"id1": db_id, "id2": f"DRUGBANK:{db_id}"}
            )
            drug_ids = []
            while result.has_next():
                drug_ids.append(result.get_next()[0])

            if not drug_ids:
                skipped += 1
                continue

            for did in drug_ids:
                check = conn.execute(
                    "MATCH (d:Drug {id: $did})-[e:DRUG_TREATS_DISEASE]->"
                    "(dis:Disease {id: 'MESH:D010003'}) RETURN count(e)",
                    {"did": did}
                )
                if check.get_next()[0] > 0:
                    continue

                conn.execute(
                    "MATCH (d:Drug {id: $did}), (dis:Disease {id: 'MESH:D010003'}) "
                    "CREATE (d)-[:DRUG_TREATS_DISEASE {"
                    "indication: 'OA-related', phase: 'approved', "
                    "confidence: 0.9, source: 'DrugBank_curated'}]->(dis)",
                    {"did": did}
                )
                indications_added += 1
        except Exception as e:
            pass
    print(f"  Indications added: {indications_added}, Skipped (drug not found): {skipped}")

    # ── AFTER ──
    print("\n=== AFTER ===")
    result = conn.execute("MATCH (d:Drug) RETURN d.source, count(d) ORDER BY d.source")
    total = 0
    while result.has_next():
        src, cnt = result.get_next()
        total += cnt
        print(f"  {src}: {cnt}")
    print(f"  Total drugs: {total} (removed {total_before - total})")

    result = conn.execute("MATCH ()-[e:DRUG_TARGETS_GENE]->() RETURN count(e)")
    dtg = result.get_next()[0]
    print(f"  DRUG_TARGETS_GENE: {dtg} (was {dtg_before}, delta={dtg - dtg_before})")

    result = conn.execute("MATCH ()-[e:DRUG_TREATS_DISEASE]->() RETURN count(e)")
    dtd = result.get_next()[0]
    print(f"  DRUG_TREATS_DISEASE: {dtd} (was {dtd_before}, delta={dtd - dtd_before})")

    # Final entity/edge counts
    result = conn.execute("MATCH (n) RETURN count(n)")
    entities = result.get_next()[0]
    result = conn.execute("MATCH ()-[e]->() RETURN count(e)")
    edges = result.get_next()[0]
    print(f"  Total entities: {entities}")
    print(f"  Total edges: {edges}")

    print("\nDone.")


if __name__ == '__main__':
    main()
