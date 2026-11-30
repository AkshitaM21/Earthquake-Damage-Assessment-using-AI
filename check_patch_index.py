"""Verify every indexed grid and split membership without loading imagery."""
from collections import defaultdict
from pathlib import Path
from xbddata import PatchDataset,grid
from xbdprep.core import read_csv,write_json,sha256


def main():
    root=Path('data/indexes/xbd_256_v1')
    manifest=read_csv('data/processed/xbd_v1/manifest.csv')
    expected={r['original_partition']+'__'+r['pair_id'] for r in manifest if r['status']=='ready'}
    seen=set(); groups=defaultdict(set); counts={}
    for split in ('train','validation','test'):
        dataset=PatchDataset(root,split); byparent=defaultdict(list)
        for row in dataset.rows: byparent[row['parent_id']].append(row)
        for parent,rows in byparent.items():
            assert parent not in seen; seen.add(parent)
            info=dataset.parents[parent]
            wanted=list(grid(parent,split,info['geographic_group'],info['width'],info['height'],256))
            assert len(rows)==len(wanted)
            for actual,want in zip(rows,wanted):
                assert all(str(actual[k])==str(value) for k,value in want.items())
            groups[info['geographic_group']].add(split)
        counts[split]=len(dataset)
    assert seen==expected and all(len(splits)==1 for splits in groups.values())
    report={'status':'passed','patch_counts':counts,'ready_parents':len(seen),
            'all_grids_exact':True,'geographic_leakage':False,'quarantined_parents_indexed':0,
            'test_images_loaded':0,'ml_ran':False,'index_run_sha256':sha256(root/'run.json'),
            'script_sha256':sha256(__file__)}
    write_json(root/'index_checks.json',report); print(report)


if __name__=='__main__': main()
