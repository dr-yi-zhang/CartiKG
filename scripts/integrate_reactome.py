"""Integrate Reactome pathway data into the built CartiKG."""
import sys
sys.path.insert(0, '/Volumes/ySanDisk/macmini2/cartikg/src')

from pathlib import Path
from cartikg.integration.reactome_api import ReactomeIntegrator
from cartikg.graph.builder import GraphBuilder
from cartikg.graph.kuzu_store import KuzuStore
from cartikg.integration import IDHarmonizer

DATA_DIR = Path('/Users/ymacmini/.cache/cartikg')
DB_PATH = DATA_DIR / 'cartikg.kuzu'

def main():
    reactome_int = ReactomeIntegrator(DATA_DIR / 'reactome')
    store = KuzuStore(DB_PATH)
    builder = GraphBuilder(store)
    harmonizer = IDHarmonizer()

    print('Fetching cartilage-relevant pathways from Reactome...')
    pathways = reactome_int.get_cartilage_pathways()
    print(f'Got {len(pathways)} pathways\n')

    edges_added = 0
    total_genes = set()
    for pw in pathways:
        pid = pw['pathway_id']
        pname = pw['pathway_name']
        genes = pw['genes']
        if not genes:
            continue
        builder.merge_pathway(
            pathway_id=pid, name=pname,
            species='Homo sapiens', source='reactome',
        )
        for gene_sym in genes:
            ent_id = harmonizer.symbol_to_entrez(gene_sym) or gene_sym
            builder.merge_gene(
                gene_id=f'GENE:{ent_id}', symbol=gene_sym,
                source='reactome',
            )
            if builder.add_edge(
                'GENE_PARTICIPATES_IN_PATHWAY',
                f'GENE:{ent_id}', pid,
                from_type='Gene', to_type='Pathway',
                role='participant',
                confidence=0.9,
                source='reactome',
            ):
                edges_added += 1
        total_genes.update(genes)
        print(f'  {pname}: {len(genes)} genes, {len(genes)} edges')

    print(f'\nTotal pathways: {len(pathways)}')
    print(f'Gene-pathway edges: {edges_added}')
    print(f'Unique genes: {len(total_genes)}')
    print('Done.')

if __name__ == '__main__':
    main()
