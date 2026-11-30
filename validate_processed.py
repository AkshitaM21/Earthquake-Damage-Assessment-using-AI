"""Independently verify frozen mask invariants and write a review summary. No ML."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import numpy as np
from xbdprep.core import read_json, read_csv, sha256, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/processed/xbd_v1'))
    args=parser.parse_args(); root=args.root
    run=read_json(root/'run.json'); rows=read_csv(root/'manifest.csv')
    if run['status']!='complete' or not run['split_frozen']:
        raise ValueError('Preprocessing incomplete')
    if sha256(root/'manifest.csv')!=run['manifest_sha256'] or sha256(root/'policy.json')!=run['policy_sha256']:
        raise ValueError('Frozen manifest/policy changed')
    groups=defaultdict(set); sums=defaultdict(Counter); seen=set()
    for index,row in enumerate(rows):
        key=(row['original_partition'],row['pair_id'])
        assert key not in seen; seen.add(key)
        if row['status']!='ready':
            assert row['reason']; continue
        groups[row['geographic_group']].add(row['split'])
        path=root/row['mask_path']
        assert sha256(path)==row['mask_sha256']
        assert sha256(path.with_suffix('.json'))==row['uid_sha256']
        mapping=read_json(path.with_suffix('.json'))
        with np.load(path,allow_pickle=False) as z:
            valid=z['joint_valid'].astype(bool)
            assert z['joint_valid'].dtype==np.uint8
            assert np.isin(z['joint_valid'],[0,1]).all()
            for time in ('pre','post'):
                building=z[time+'_building']; overlap=z[time+'_overlap'].astype(bool)
                instances=z[time+'_instances']
                assert np.isin(building,[0,1]).all()
                assert np.all(building[overlap]==1)
                assert np.all(instances[overlap]==0)
                assert np.all(instances[building==0]==0)
                assert np.array_equal(z[time+'_localization_valid'],valid)
                assert np.array_equal(z[time+'_instance_valid'],valid & ~overlap)
                assert int(instances.max())<=len(mapping[time])
            damage=z['post_damage']; dvalid=z['post_damage_valid'].astype(bool)
            assert np.isin(damage,[0,1,2,3,4,255]).all()
            assert np.array_equal(dvalid,damage!=255)
            assert np.all(damage[~valid]==255)
            assert np.all(damage[z['post_overlap'].astype(bool)]==255)
            assert np.all(z['post_building'][(damage>=1)&(damage<=4)]==1)
            counts=sums[row['split']]
            counts['pairs']+=1; counts['pixels']+=int(valid.size)
            counts['joint_valid_pixels']+=int(valid.sum())
            counts['damage_valid_pixels']+=int(dvalid.sum())
            for label in (0,1,2,3,4,255): counts['damage_value_'+str(label)]+=int((damage==label).sum())
        if (index+1)%500==0: print(f'Validated {index+1}/{len(rows)} pairs',flush=True)
    assert all(len(v)==1 for v in groups.values())
    assert sum(row['split']=='test' for row in rows)==193
    report={'status':'passed','pairs':len(rows),'ready_counts':dict(Counter(r['split'] for r in rows if r['status']=='ready')),
            'quarantined_counts':dict(Counter(r['split'] for r in rows if r['status']!='ready')),
            'supervision_pixel_counts':{k:dict(v) for k,v in sums.items()},
            'manifest_sha256':sha256(root/'manifest.csv'),'validator_sha256':sha256(__file__),
            'ml_ran':False,'note':'Software/data consistency validation, not measured prediction accuracy'}
    write_json(root/'verification.json',report)
    print(report,flush=True)


if __name__=='__main__': main()
