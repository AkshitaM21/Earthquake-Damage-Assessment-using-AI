import unittest
import numpy as np
from xbddata import grid,crop_pad,synchronized_transform,reconstruct_parent,PatchDataset,ParentGroupedSampler


class PatchChecks(unittest.TestCase):
    def test_edge_padding_and_exact_reconstruction(self):
        source=np.arange(35,dtype=np.float32).reshape(1,5,7)
        rows=list(grid('a','validation','g1',7,5,4))
        patches=[(r,crop_pad(source,r)) for r in rows]
        np.testing.assert_array_equal(reconstruct_parent(patches,7,5),source)
        target=crop_pad(np.ones((5,7),np.uint8),rows[-1],255)
        self.assertTrue((target[1:]==255).all())
        valid=crop_pad(np.ones((5,7),np.uint8),rows[-1],0)
        self.assertEqual(int(valid.sum()),3)

    def test_missing_duplicate_and_mixed_parent_rejected(self):
        rows=list(grid('a','test','g',4,4,2)); tiles=[(r,np.ones((2,2,2))) for r in rows]
        with self.assertRaises(ValueError): reconstruct_parent(tiles[:-1],4,4)
        with self.assertRaises(ValueError): reconstruct_parent(tiles+[tiles[0]],4,4)
        changed=[*tiles]; changed[1]=({**rows[1],'parent_id':'b'},tiles[1][1])
        with self.assertRaises(ValueError): reconstruct_parent(changed,4,4)

    def test_synchronized_image_target_transforms(self):
        pattern=np.arange(16).reshape(4,4)
        arrays={'image':np.stack([pattern,pattern+100]),'damage':pattern,'valid':pattern%2==0}
        for k in range(4):
            for fx in (False,True):
                for fy in (False,True):
                    out=synchronized_transform(arrays,k,fx,fy)
                    np.testing.assert_array_equal(out['image'][0],out['damage'])
                    np.testing.assert_array_equal(out['image'][1]-100,out['damage'])
                    np.testing.assert_array_equal(out['valid'],out['damage']%2==0)
                    self.assertTrue(all(a.flags.c_contiguous for a in out.values()))

    def test_evaluation_augmentation_rejected_before_io(self):
        for split in ('validation','test'):
            with self.assertRaises(ValueError): PatchDataset('missing',split,augment=True)

    def test_group_sampler_no_loss_duplication_or_interleaving(self):
        class Fake:
            split='train'; seed=2026; epoch=0
            rows=[{'parent_id':str(i//4)} for i in range(32)]
            def __len__(self): return len(self.rows)
        dataset=Fake(); sampler=ParentGroupedSampler(dataset,shuffle=True)
        order=list(sampler)
        self.assertEqual(sorted(order),list(range(32)))
        self.assertEqual(order,list(sampler))
        for i in range(0,32,4): self.assertEqual(len({dataset.rows[j]['parent_id'] for j in order[i:i+4]}),1)
        dataset.epoch=1; self.assertNotEqual(order,list(sampler))
        dataset.split='test'
        with self.assertRaises(ValueError): ParentGroupedSampler(dataset,shuffle=True)


if __name__=='__main__': unittest.main()
