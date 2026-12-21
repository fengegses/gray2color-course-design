# Gray2Color 课程设计

## 当前进度
- 数据基础层：RGB→LAB、归一化、COCO/ImageNet 子集抽样与配对构造
- 软件基础层：选区布尔运算、区域生长/漫水填充、Alpha/Overlay 合成、撤销栈、工程文件往返

## 数据准备
1. 将 COCO/ImageNet 子集放入 `data/raw/images/{coco,imagenet}/`
2. 运行 `python scripts/build_pairs.py --max-images 400`
3. 验证：`pytest -vq`