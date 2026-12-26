import unittest
from unittest.mock import patch
from floorplan_change.quality_fusion.observations import prepared_library,recheck_symbols

class PublicCapabilitiesTests(unittest.TestCase):
    def tearDown(self):prepared_library.cache_clear()
    def test_public_templates_without_original_pixels_do_not_abort_fusion(self):
        prepared_library.cache_clear()
        with patch('floorplan_change.quality_fusion.observations.load_library',return_value=({},[dict(kind='NUMBER',sample_id='public',image=None)])):
            _,samples,sha=prepared_library()
        self.assertEqual(samples,[]);self.assertEqual(len(sha),64)
    def test_empty_public_recheck_keeps_other_observations(self):
        prepared_library.cache_clear()
        self.assertEqual(recheck_symbols(None,[]),[])
