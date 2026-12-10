import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import diagnose_miniworld_observed_brightness as m

class BrightnessContracts(unittest.TestCase):
    def test_strict_threshold_and_complete_selected_group_counts(self):
        rows=[{'route':'a','recording_day':'day1','mean_rgb':x} for x in (31.,32.)]+[{'route':'b','recording_day':'day2','mean_rgb':64.}]
        report=m.summarize_partition(rows)
        low=report['threshold_coverage']['32']
        self.assertEqual(low['windows_lt'],1)
        self.assertEqual(low['route'],{'units_total':2,'unit_mean_lt':1,'any_observed_window_lt':1,'all_observed_windows_lt':0})
        self.assertEqual(report['threshold_coverage']['64']['windows_lt'],2)
        json.dumps(report)

    def test_only_history_member_and_only_last_observation_contributes(self):
        history=np.full((4,256,448,3),255,np.uint8);history[-1]=12
        class Archive:
            accessed=[]
            def __enter__(self):return self
            def __exit__(self,*unused):return False
            def __getitem__(self,key):
                self.accessed.append(key)
                if key!='history_rgb':raise AssertionError('future or other member read')
                return history
        archive=Archive()
        with patch.object(m.np,'load',return_value=archive) as load:
            result=m.current_brightness('unused.npz')
        self.assertEqual(archive.accessed,['history_rgb'])
        self.assertEqual(result['mean_rgb'],12.)
        load.assert_called_once_with('unused.npz',allow_pickle=False)

    def test_member_shape_rejected(self):
        class Archive:
            def __enter__(self):return self
            def __exit__(self,*unused):return False
            def __getitem__(self,key):return np.zeros((3,256,448,3),np.uint8)
        with patch.object(m.np,'load',return_value=Archive()),self.assertRaises(ValueError):m.current_brightness('unused')

    def test_average_tie_rank_and_constant_correlations(self):
        np.testing.assert_equal(m.ranks([3,1,1,4]),[3,1.5,1.5,4])
        self.assertIsNone(m.correlations([1,1],[2,3])['pearson'])
        self.assertAlmostEqual(m.correlations([1,2,3],[3,2,1])['spearman'],-1.)

if __name__=='__main__':unittest.main()
