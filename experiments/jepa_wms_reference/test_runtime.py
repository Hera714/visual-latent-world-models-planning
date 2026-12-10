import os
import tempfile,unittest
from pathlib import Path
from runtime import cached_hub_load,completed_rows

class Tests(unittest.TestCase):
    def test_local_dino_route_preserves_model_args(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'facebookresearch_dinov2_main').mkdir();(root/'checkpoints').mkdir()
            (root/'facebookresearch_dinov2_main/hubconf.py').write_text('')
            (root/'checkpoints/dinov2_vits14_pretrain.pth').write_text('')
            result=cached_hub_load(lambda *a,**k:(a,k),root,'facebookresearch/dinov2','dinov2_vits14',pretrained=True)
            self.assertEqual(result[0],(str(root/'facebookresearch_dinov2_main'),'dinov2_vits14'))
            self.assertEqual(result[1],{'source':'local','pretrained':True})
    def test_missing_cache_does_not_fall_back_to_network(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):cached_hub_load(None,temp,'facebookresearch/dinov2','dinov2_vits14')
    def test_resume_preserves_valid_failures_but_retries_execution_errors(self):
        cases=[dict(case_id=str(i),episode_id=i,start_offset=0,environment_seed=1,planner_seed=2) for i in range(3)]
        rows=[dict(cases[0],returncode=0,success=True),dict(cases[1],returncode=0,success=False),dict(cases[2],returncode=1,success=None)]
        self.assertEqual(set(completed_rows(rows,cases)),{'0','1'})
        with self.assertRaises(ValueError):completed_rows([dict(rows[0],planner_seed=99)],cases)
        with self.assertRaises(ValueError):completed_rows([rows[0],rows[0]],cases)

if __name__=='__main__':unittest.main()
