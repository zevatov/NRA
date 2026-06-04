import os
import time
import shutil
import tempfile
import unittest
import torch
from torch.utils.data import Dataset, IterableDataset, DataLoader

# Restore or keep fallback/Rust NRA
from nra_datasets.jit_converter import AutoDataset

class SimpleMapDataset(Dataset):
    def __init__(self, size=20):
        self.size = size
        
    def __len__(self):
        return self.size
        
    def __getitem__(self, idx):
        if idx >= self.size or idx < 0:
            raise IndexError("Index out of bounds")
        return f"key_{idx}", f"content-{idx}".encode("utf-8")

class SimpleIterableDataset(IterableDataset):
    def __init__(self, size=20):
        self.size = size
        
    def __iter__(self):
        for i in range(self.size):
            yield f"stream_{i}", f"value-{i}".encode("utf-8")

class TestJitConverter(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.cache_dir = os.path.join(self.temp_dir, "nra_cache")
        
    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    def test_autodataset_from_folder(self):
        # Create a temporary folder with mock files
        src_folder = os.path.join(self.temp_dir, "source_folder")
        os.makedirs(src_folder)
        
        for i in range(5):
            with open(os.path.join(src_folder, f"file_{i}.txt"), "w") as f:
                f.write(f"file-contents-{i}")
                
        # Wrap folder with AutoDataset
        dataset = AutoDataset(src_folder, cache_dir=self.cache_dir)
        self.assertEqual(len(dataset), 5)
        
        # Read before compiled is complete (serves from original folder)
        file_id, data = dataset[2]
        self.assertEqual(file_id, "file_2.txt")
        self.assertEqual(data, b"file-contents-2")
        
        # Wait up to 2 seconds for background compiler to finish
        start_time = time.time()
        while not dataset.is_compiled and time.time() - start_time < 2.0:
            time.sleep(0.1)
            
        self.assertTrue(dataset.is_compiled)
        
        # Read again - now it reads from the compiled NRA archive!
        file_id, data = dataset[4]
        self.assertEqual(file_id, "file_4.txt")
        self.assertEqual(data, b"file-contents-4")

    def test_autodataset_from_map_dataset_with_loader(self):
        # Create custom dataset
        source_ds = SimpleMapDataset(size=50)
        
        # Wrap it
        dataset = AutoDataset(source_ds, cache_dir=self.cache_dir)
        self.assertEqual(len(dataset), 50)
        
        # Create a DataLoader with shuffle=True and multiple workers
        loader = DataLoader(dataset, batch_size=5, shuffle=True, num_workers=0)
        
        # Iterate epoch 0 (while JIT compiler might still be running)
        all_samples = []
        for batch in loader:
            keys, vals = batch
            all_samples.extend(keys)
            
        self.assertEqual(len(all_samples), 50)
        
        # Wait for compilation
        start_time = time.time()
        while not dataset.is_compiled and time.time() - start_time < 2.0:
            time.sleep(0.1)
            
        self.assertTrue(dataset.is_compiled)
        
        # Epoch 1 (reading fully from compiled NRA local cache)
        all_samples_epoch1 = []
        for batch in loader:
            keys, vals = batch
            all_samples_epoch1.extend(keys)
            
        self.assertEqual(len(all_samples_epoch1), 50)
        self.assertEqual(set(all_samples), set(all_samples_epoch1))

    def test_autodataset_from_iterable_dataset(self):
        source_ds = SimpleIterableDataset(size=10)
        
        # Wrap it
        dataset = AutoDataset(source_ds, cache_dir=self.cache_dir)
        
        # Iterate epoch 0 (compilation starts)
        items_epoch0 = list(dataset)
        self.assertEqual(len(items_epoch0), 10)
        
        # Wait for JIT compilation
        start_time = time.time()
        while not dataset.is_compiled and time.time() - start_time < 2.0:
            time.sleep(0.1)
            
        self.assertTrue(dataset.is_compiled)
        
        # Iterate epoch 1 (from local NRA)
        items_epoch1 = list(dataset)
        self.assertEqual(len(items_epoch1), 10)
        
        # Unpack and verify (ignore shuffle order by comparing sets)
        keys0 = [x[0] for x in items_epoch0]
        keys1 = [x[0] for x in items_epoch1]
        self.assertEqual(set(keys0), set(keys1))

if __name__ == "__main__":
    unittest.main()
