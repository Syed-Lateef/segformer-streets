# Street Segmentation with SegFormer

## Does a sharper street image help a model see the pavement?

A map of a street needs a label for every pixel. A model can look accurate by getting roads and sky right while missing thin poles, signs and people.

Inspect the orange errors at each width. Then compare road overlap with the score for poles. Large objects dominate raw pixel accuracy.

## What data is available?

I used NVIDIA’s SegFormer-B0 weights trained on Cityscapes and three labelled CamVid test frames from the same driving sequence. Every size sees the same frames and labels.

[Source or background reading — NVIDIA SegFormer-B0](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)

## How the experiment works

1. Resize RGB frames to widths of 256, 512 and 768 at 4:3. Normalise each channel and run the same frozen network.
2. Upsample its 19 class scores to the annotation size, take the strongest class and map it to one of 11 CamVid categories or an unmatched prediction.
3. Ignore void ground truth. Pool all three confusion matrices before computing class overlap and pixel accuracy.

I implemented the inference path using PyTorch tensor operations. Four overlapping patch stages build maps at progressively lower resolutions. Each has two transformer blocks. Spatial reduction factors 8, 4, 2 and 1 shrink the keys and values used by attention.

The decoder projects each stage to 256 channels, aligns the maps, concatenates them and predicts a score for every class. The explicit class mapping groups cars, buses and trucks together. Train predictions count as misses where a label exists.

The code fetches three [CamVid test images and masks](https://github.com/alexgkendall/SegNet-Tutorial/tree/master/CamVid) numbered 008550, 009180 and 009900 from sequence 0001TP. It verifies the checkpoint SHA-256 before reading tensors. Original photos and weights stay in the local cache. Refer to the upstream terms for reuse.

Read the [SegFormer architecture](https://arxiv.org/abs/2105.15203) alongside `predict` in [analyse.py](analyse.py). A 7 × 7 patch convolution starts at stride four. The next three 3 × 3 stages halve each spatial dimension. At 768 × 576 the four feature grids therefore span 192 × 144 down to 24 × 18. The masks in each row show annotation, predicted class and disagreement, in that order. The crosswalk in `MAP` is a modelling assumption. For example, a rider and a bicycle both map to Cyclist.

## Run the code

Start with [analyse.py](analyse.py). The entry point builds the experiment, scores each setting and sends the measurements to [report.py](report.py). [Tests](test_analysis.py) check the method and the saved evidence offline.

The first run downloads pretrained weights and the three image and annotation pairs. The recorded run used Python 3.14. Hardware and numerical libraries can change training results slightly.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analyse.py
python -m unittest -v
```

## How to read the results

- **Pixel acc. (%)** — Correct pixels divided by all labelled pixels.
- **mIoU (%)** — Mean intersection over union across classes present in the prediction or reference, with equal class weights.
- **Road IoU (%)** — Road pixels correctly identified divided by all pixels marked road by either side.

| Input width | Pixel acc. (%) | mIoU (%) | Road IoU (%) |
| --- | --- | --- | --- |
| 256 px | 89.44 | 54.45 | 85.7 |
| 512 px | 91.91 | 67.72 | 88.8 |
| 768 px | 92.46 | 71.59 | 90.04 |

**At 768 pixels, 92.46% of labelled pixels matched. Mean class overlap reached 71.59%, up from 54.45% at 256.** Resolution helped on these three views. Per-class overlap exposes failures hidden by large regions of road and sky.

![Scene masks](results/view-2.png)

Three fixed CamVid views. Teal marks correct pixels, orange marks mistakes and black denotes ignored ground truth. The same Cityscapes weights serve all resolutions.

Compare figures — [256 px](results/view-0.png) · [512 px](results/view-1.png) · [768 px](results/view-2.png)

### Two examples at input width 768 px

**Sky**  
IoU · 92.08%  
115,330 overlapping pixels out of 125,256 in the union

**Building**  
IoU · 86.73%  
85,576 overlapping pixels out of 98,672 in the union

[Full measurements](results/comparison.csv) · [Summary](results/summary.json) · [Examples, chart data and available training traces](results/evidence.json)

## Limits

My original Cityscapes coursework reported 84% accuracy. This independent transfer test uses public weights, different labels and just three CamVid frames. It cannot verify or replace the coursework score.
