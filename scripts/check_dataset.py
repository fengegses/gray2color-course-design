import torch
from torch.utils.data import DataLoader
from gray2color.data.dataset import ColorizationPairDataset

ds = ColorizationPairDataset("data/processed/pairs", "train", augment=True)
print("dataset len:", len(ds))

L, ab = ds[0]
print("L:", L.shape, float(L.min()), float(L.max()), L.dtype)
print("ab:", ab.shape, float(ab.min()), float(ab.max()), ab.dtype)

# DataLoader 配置:
# - num_workers=2: 多进程预取,避免增强流水线(旋转/JPEG 等)拖慢训练;
# - pin_memory: GPU 训练时锁定内存页,加速 host->device 拷贝;
# - persistent_workers: worker 常驻,避免每个 epoch 重建进程的开销。
num_workers = 2
loader = DataLoader(
    ds,
    batch_size=4,
    shuffle=True,
    num_workers=num_workers,
    pin_memory=torch.cuda.is_available(),
    persistent_workers=(num_workers > 0),
)
for Lb, abb in loader:
    print("batch L:", Lb.shape, "batch ab:", abb.shape)
    break