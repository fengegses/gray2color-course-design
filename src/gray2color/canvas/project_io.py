"""
工程文件(project)的保存与加载。

PS 的工程文件(PSD)把「图像数据 + 编辑元信息」打包成一个文件,
本项目用 zip 容器实现同样的思路:

    project.zip
    ├── project.json      元信息:画布尺寸、当前图层、各图层属性
    ├── layers/0.png      第 0 层图层数据(RGBA,PNG 无损)
    ├── layers/1.png      第 1 层 ...
    └── selection.png     选区蒙版(可选,L 模式灰度图)

选择 zip + PNG 的原因:
1. zip 是标准压缩容器,无需自定义二进制格式;
2. PNG 是无损格式,图层数据不会被压缩损失破坏
   (对比 JPEG 保存工程会累积色度误差);
3. 解压后可以用任何图像库读取,便于调试。

注意:每层图层都被量化为 uint8 后存为 PNG,因此图层颜色
精度受 8bit 限制(这是有意为之:工程文件面向「可复现保存」,
不追求 32bit 浮点精度)。
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .layers import Layer


def save_project(path, width, height, layers, selection_mask=None, active=0):
    """
    把画布工程保存为 zip 文件。

    layers:Layer 对象列表(自下而上);
    selection_mask:可选的选区布尔蒙版(H, W),存在时一并保存;
    active:当前激活图层的索引,恢复工程时可直接定位。
    """
    path = Path(path)
    # 工程元信息:先搭骨架,逐层写入时再填充 layers 列表
    meta = {
        "width": int(width),
        "height": int(height),
        "active": int(active),
        "layers": [],
    }

    # 用 zip 容器打包所有数据(Deflate 压缩)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        # 逐层保存:RGBA 浮点 → uint8 → PNG(无损)
        for i, layer in enumerate(layers):
            rgb_u8 = np.clip(layer.rgb * 255.0, 0, 255).astype(np.uint8)
            alpha_u8 = np.clip(layer.alpha * 255.0, 0, 255).astype(np.uint8)
            rgba = np.dstack([rgb_u8, alpha_u8])

            # 先在内存中编码为 PNG 字节流,再写入 zip(不落盘中间文件)
            buf = io.BytesIO()
            Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
            z.writestr(f"layers/{i}.png", buf.getvalue())

            # 每层的元信息(属性 + 数据文件路径)
            meta["layers"].append({
                "name": layer.name,
                "visible": bool(layer.visible),
                "opacity": float(layer.opacity),
                "blend_mode": layer.blend_mode,
                "file": f"layers/{i}.png",
            })

        # 选区蒙版(可选):布尔蒙版 → 0/255 灰度图 → PNG
        if selection_mask is not None:
            m = (np.asarray(selection_mask).astype(np.uint8) * 255)
            buf = io.BytesIO()
            Image.fromarray(m, "L").save(buf, format="PNG")
            z.writestr("selection.png", buf.getvalue())

        # 最后写元信息 JSON(缩进格式便于人工查看工程内容)
        z.writestr(
            "project.json",
            json.dumps(meta, ensure_ascii=False, indent=2)
        )


def load_project(path):
    """
    从 zip 工程文件恢复画布。

    返回 dict:width / height / layers(Layer 列表)/
    selection(布尔蒙版或 None)/ active。
    """
    path = Path(path)

    with zipfile.ZipFile(path, "r") as z:
        # 先读元信息,按其中的 layers 列表逐层恢复
        meta = json.loads(z.read("project.json").decode("utf-8"))

        layers = []
        for item in meta["layers"]:
            # PNG 字节流 → numpy RGBA → 拆回 rgb/alpha 并归一化到 [0,1]
            arr = np.array(
                Image.open(io.BytesIO(z.read(item["file"]))).convert("RGBA")
            )
            rgb = arr[..., :3].astype(np.float32) / 255.0
            alpha = arr[..., 3].astype(np.float32) / 255.0
            # 用元信息重建完整的 Layer 对象(含面板属性)
            layers.append(Layer(
                rgb, alpha,
                name=item["name"],
                visible=item["visible"],
                opacity=item["opacity"],
                blend_mode=item["blend_mode"],
            ))

        # 选区蒙版存在时才恢复;阈值 127 把灰度图二值化回布尔蒙版
        selection = None
        if "selection.png" in z.namelist():
            selection = np.array(
                Image.open(io.BytesIO(z.read("selection.png"))).convert("L")
            ) > 127

        return {
            "width": meta["width"],
            "height": meta["height"],
            "layers": layers,
            "selection": selection,
            "active": meta.get("active", 0),
        }