"""SegFormer-B0 inference expressed with PyTorch tensor operations."""

from pathlib import Path
import urllib.request, hashlib
from PIL import Image
import torch
from torch.nn import functional as F
import numpy as np
from report import run, save, OUT, plt

CACHE = Path(__file__).parent / "cache"
MODEL = "https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/resolve/21b3847fae21ddee674abd31129307b6a1235bd9/pytorch_model.bin"
DATA = "https://raw.githubusercontent.com/alexgkendall/SegNet-Tutorial/master/CamVid/"
NAMES = [
    "Sky",
    "Building",
    "Pole",
    "Road",
    "Pavement",
    "Tree",
    "Sign",
    "Fence",
    "Car",
    "Person",
    "Cyclist",
]
# Explicit coarse crosswalk. Unsupported predictions still count as misses.
MAP = np.array([3, 4, 1, 1, 7, 2, 6, 6, 5, 5, 0, 9, 10, 8, 8, 8, 11, 10, 10])
PALETTE = np.array(
    [
        [101, 190, 242],
        [118, 128, 157],
        [238, 208, 112],
        [104, 77, 172],
        [214, 129, 193],
        [41, 155, 102],
        [255, 136, 61],
        [125, 87, 61],
        [47, 87, 204],
        [226, 49, 75],
        [53, 211, 203],
        [26, 31, 45],
    ],
    dtype=np.uint8,
)


def fetch(name, url):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / name
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    return path


def predict(img, weights):
    """Overlapping patches, spatially reduced attention and mixed feedforward blocks."""

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def norm(x, key):
        return F.layer_norm(
            x, (x.size(-1),), weights[key + ".weight"], weights[key + ".bias"], 1e-5
        )

    def conv(x, key, stride=1, padding=0, groups=1):
        return F.conv2d(
            x,
            weights[key + ".weight"],
            weights.get(key + ".bias"),
            stride,
            padding,
            groups=groups,
        )

    def tokens(x):
        return x.flatten(2).transpose(1, 2)

    features = []
    base = "segformer.encoder."
    for stage, (heads, reduction) in enumerate(zip([1, 2, 5, 8], [8, 4, 2, 1])):
        prefix = base + f"patch_embeddings.{stage}."
        img = conv(img, prefix + "proj", 4 if stage == 0 else 2, 3 if stage == 0 else 1)
        b, c, h, w = img.shape

        def spatial(x):
            return x.transpose(1, 2).reshape(b, -1, h, w)

        def split(x):
            return x.reshape(b, -1, heads, c // heads).transpose(1, 2)

        x = norm(tokens(img), prefix + "layer_norm")
        for j in range(2):
            block = base + f"block.{stage}.{j}."
            att = block + "attention.self."
            full = norm(x, block + "layer_norm_1")
            small = full
            if reduction > 1:
                small = norm(
                    tokens(conv(spatial(full), att + "sr", reduction)),
                    att + "layer_norm",
                )
            q = split(linear(full, att + "query"))
            k, v = [split(linear(small, att + name)) for name in ["key", "value"]]
            context = (
                F.scaled_dot_product_attention(q, k, v)
                .transpose(1, 2)
                .reshape(b, -1, c)
            )
            x = x + linear(context, block + "attention.output.dense")
            mid = linear(norm(x, block + "layer_norm_2"), block + "mlp.dense1")
            local = conv(
                spatial(mid),
                block + "mlp.dwconv.dwconv",
                padding=1,
                groups=mid.size(-1),
            )
            x = x + linear(F.gelu(tokens(local)), block + "mlp.dense2")
        img = spatial(norm(x, base + f"layer_norm.{stage}"))
        features.append(
            spatial(linear(tokens(img), f"decode_head.linear_c.{stage}.proj"))
        )
    maps = [
        F.interpolate(v, features[0].shape[2:], mode="bilinear", align_corners=False)
        for v in reversed(features)
    ]
    fused = conv(torch.cat(maps, 1), "decode_head.linear_fuse")
    fused = F.batch_norm(
        fused,
        *(
            weights["decode_head.batch_norm." + s]
            for s in ["running_mean", "running_var", "weight", "bias"]
        ),
    )
    return conv(fused.relu(), "decode_head.classifier")


def main():
    torch.set_num_threads(4)
    path = fetch("seg.bin", MODEL)
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == "027ed78d8ff9c535df5a66361c92b9673cca3cb923cbeb8c5802385b6b93194c"
    )
    weights = torch.load(path, map_location="cpu", weights_only=True)
    runs = []
    for j, width in enumerate([256, 512, 768]):
        confusion = np.zeros((12, 12), dtype=int)
        fig, axes = plt.subplots(3, 3, figsize=(10, 7.8), layout="constrained")
        for row, num in enumerate([8550, 9180, 9900]):
            name = f"0001TP_{num:06}.png"
            truth = np.array(
                Image.open(fetch("label" + name, DATA + "testannot/" + name))
            )
            image = Image.open(fetch(name, DATA + "test/" + name)).convert("RGB")
            a = (
                np.array(
                    image.resize((width, width * 3 // 4), Image.Resampling.BILINEAR)
                )
                / 255
            )
            a = (a - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
            logits = predict(
                torch.tensor(a, dtype=torch.float32).permute(2, 0, 1)[None], weights
            )
            pred = MAP[
                F.interpolate(
                    logits, truth.shape, mode="bilinear", align_corners=False
                )[0]
                .argmax(0)
                .numpy()
            ]
            valid = truth < 11
            confusion += np.bincount(
                (12 * truth[valid] + pred[valid]), minlength=144
            ).reshape(12, 12)
            for col, mask in enumerate(
                [
                    PALETTE[truth],
                    PALETTE[pred],
                    np.where((pred == truth)[..., None], [19, 71, 79], [255, 133, 78])
                    * valid[..., None],
                ]
            ):
                ax = axes[row, col]
                ax.imshow(mask)
                ax.axis("off")
                if row == 0:
                    ax.set_title(
                        [
                            "CamVid labels",
                            f"Prediction · {width} px",
                            "Errors in orange",
                        ][col]
                    )
        fig.savefig(OUT / f"view-{j}.png", dpi=120)
        plt.close(fig)
        tp = np.diag(confusion)[:11]
        union = (confusion.sum(0) + confusion.sum(1))[:11] - tp
        iou = 100 * tp / np.maximum(1, union)
        examples = [
            [
                name,
                f"IoU · {iou[k]:.2f}%",
                f"{tp[k]:,} overlapping pixels out of {union[k]:,} in the union",
            ]
            for k, name in enumerate(NAMES)
            if union[k]
        ]
        runs.append(
            run(
                str(width) + " px",
                [
                    round(100 * tp.sum() / confusion.sum(), 2),
                    round(iou[union > 0].mean(), 2),
                    round(iou[3], 2),
                ],
                "Scene masks",
                confusion,
                [],
                [],
                examples,
                "Three fixed CamVid views. Teal marks correct pixels, orange marks mistakes and black denotes ignored ground truth. The same Cityscapes weights serve all resolutions.",
            )
        )
    save(["Input width", "Pixel acc. (%)", "mIoU (%)", "Road IoU (%)"], runs, True)


if __name__ == "__main__":
    main()
