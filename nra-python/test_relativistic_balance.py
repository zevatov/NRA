import os
import time
import unittest
from nra_datasets.pytorch import NRAMapDataset
import nra

class TestRelativisticLatencyBalance(unittest.TestCase):
    def setUp(self):
        self.archive_path = "test_rel_balance.nra"
        # Create a small archive
        writer = nra.BetaArchive if hasattr(nra, "BetaArchive") else None
        
        # We can construct a simple archive using a writer in nra
        # Since we just want to verify _update_latency_and_get_ratio, we can mock the archive opening
        # Or build a tiny one using python bindings if writer is exposed, or just mock self._archive
        
    def test_dynamic_ratio_dilation_and_recovery(self):
        # We can instantiate NRAMapDataset without a real file if we mock the initialization,
        # but let's do it cleanly by creating a real tiny archive!
        import nra
        # Let's create a temporary archive
        import tempfile
        self.temp_dir = tempfile.TemporaryDirectory()
        self.archive_path = os.path.join(self.temp_dir.name, "test.nra")
        
        # Build via nra_cli or simple test
        # We can just construct the NRAMapDataset and manually call the update helper!
        # This is extremely robust and does not require file I/O.
        
        dataset = NRAMapDataset.__new__(NRAMapDataset)
        dataset.holographic_ratio = None
        dataset.adaptive_relativistic_balance = True
        dataset._ema_latency = None
        dataset._active_ratio = 1.0
        
        # Scenario 1: Worker is running fast (dt = 5ms)
        for _ in range(5):
            ratio = dataset._update_latency_and_get_ratio(0.005)
        # Should stay at 1.0
        self.assertEqual(ratio, 1.0)
        
        # Scenario 2: Straggler effect! Worker gets very slow (dt = 80ms)
        # EMA will slowly rise
        for _ in range(20):
            ratio = dataset._update_latency_and_get_ratio(0.08)
            
        # The holographic active_ratio must degrade (contract) to alleviate I/O load!
        self.assertLess(ratio, 1.0)
        self.assertGreaterEqual(ratio, 0.25)
        print(f"[TEST] Dilation triggered! Slow worker active_ratio contracted to: {ratio}")
        
        # Scenario 3: Straggler recovers and runs fast again (dt = 5ms)
        for _ in range(30):
            ratio = dataset._update_latency_and_get_ratio(0.005)
            
        # The active_ratio should recover back to 1.0!
        self.assertEqual(ratio, 1.0)
        print(f"[TEST] Recovery triggered! Restored active_ratio back to: {ratio}")
        
        self.temp_dir.cleanup()

if __name__ == "__main__":
    unittest.main()
