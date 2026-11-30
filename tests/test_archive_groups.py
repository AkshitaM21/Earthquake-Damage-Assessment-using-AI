import unittest
from audit_selected_archive import group_records

def record(name,role,bounds,digest):
    image={'bounds':bounds,'decoded_sha256':digest}
    return dict(pair_id=name,original_partition='tier1',proposed_split=role,pre=image,post=image)

class Groups(unittest.TestCase):
    def test_transitive_target_quarantine(self):
        rows=[record('a','test',[0,0,1,1],'a'),record('b','train',[1,0,2,1],'b'),record('c','validation',[2,0,3,1],'c')]
        got=group_records(rows,0)
        self.assertEqual([r['screened_split'] for r in got],['test','quarantine','quarantine'])
        self.assertEqual(len({r['geographic_group'] for r in got}),1)

    def test_duplicate_overrides_distance(self):
        got=group_records([record('a','validation',[0,0,1,1],'same'),record('b','train',[10,10,11,11],'same')],0)
        self.assertEqual(got[1]['screened_split'],'quarantine')

    def test_separation(self):
        got=group_records([record('a','train',[0,0,1,1],'a'),record('b','validation',[10,10,11,11],'b')])
        self.assertEqual([r['screened_split'] for r in got],['train','validation'])

if __name__=='__main__': unittest.main()
