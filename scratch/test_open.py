import nra
try:
    archive = nra.BetaArchive("scratch/test.nra")
    print("SUCCESS: BetaArchive successfully opened scratch/test.nra!")
except Exception as e:
    print(f"FAILED to open: {e}")
