from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from lightllm.models.llava import llava_visual as vision


def test_prefetch_order_capacity_and_errors(monkeypatch):
    model = vision.LlavaVisionModel()
    model.target_device = torch.device("cpu")
    monkeypatch.setenv("LIGHTLLM_LLAVA_FAST_PREPROCESS", "1")
    model.image_processor = SimpleNamespace(
        size={"shortest_edge": 6}, resample=Image.Resampling.BICUBIC, do_center_crop=True,
        crop_size={"height": 6, "width": 6}, rescale_factor=1 / 255,
        image_mean=[0.48, 0.45, 0.4], image_std=[0.27, 0.26, 0.28],
    )
    data = {}
    images = []
    for i in range(5):
        buf = BytesIO()
        Image.fromarray(np.arange(84, dtype=np.uint8).reshape(7, 12) + i).save(buf, format="PNG")
        data[vision.get_shm_name_data(i)] = buf.getvalue()
        images.append(SimpleNamespace(uuid=i))
    monkeypatch.setattr(vision, "read_shm", data.__getitem__)
    expected = [model._pixels(img).contiguous().half() for img in images]
    model.enable_prefetch()
    try:
        for img in images:
            model.prefetch_image(img)
        assert not hasattr(images[4], "_llava_pixels")
        for i in (3, 0, 4, 2, 1):
            assert torch.equal(model._pixels(images[i]).half(), expected[i])
            assert not hasattr(images[i], "_llava_pixels")

        missing = SimpleNamespace(uuid=-1)
        model.prefetch_image(missing)
        with pytest.raises(KeyError):
            model._pixels(missing)
        for img in images[:4]:
            model.prefetch_image(img)
            assert hasattr(img, "_llava_pixels")
        for img in images[:4]:
            model._pixels(img)
    finally:
        model._workers.shutdown(wait=True)
