from torch.utils.data import DataLoader
from gray2color.data.dataset import ColorizationPairDataset

ds = ColorizationPairDataset("data/processed/pairs", "train", augment=True)
print("dataset len:", len(ds))

L, ab = ds[0]
print("L:", L.shape, float(L.min()), float(L.max()), L.dtype)
print("ab:", ab.shape, float(ab.min()), float(ab.max()), ab.dtype)

loader = DataLoader(ds, batch_size=4, shuffle=True, num_workers=0)
for Lb, abb in loader:
    print("batch L:", Lb.shape, "batch ab:", abb.shape)
    break