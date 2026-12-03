# Leave one training hospital out (--val_source).
from pathlib import Path


def source_of(path):
    return "clinicdb" if Path(path).stem.isdigit() else "kvasir"

def leave_one_out(pairs, source):
    val = [i for i, (p, _) in enumerate(pairs) if source_of(p) == source]
    held = set(val)
    train = [i for i in range(len(pairs)) if i not in held]
    
    if not val or not train:
        raise SystemExit(f"--val_source {source}: no images left on one side (needs PraNet's TrainDataset)")
    
    return train, val
