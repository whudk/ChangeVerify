# ChangeVerify

**Training-Free Remote Sensing Change Understanding via Competing Hypotheses**

A roof can appear to move between images even when the building is still there. ChangeVerify first checks whether a nearby object explains the discrepancy. It then asks which land-cover transition the two dates support. A frozen mask decoder uses that evidence to refine the footprint.

| Input | Operation | Output |
| --- | --- | --- |
| Two co-registered RGB tiles | DINOv3-SAT feature comparison | Query-independent candidate mask |
| Class names and both image dates | SAM 3 in two registered views | Class scores for each date |
| Patch features and class scores | Cross-temporal persistence verification (CPV) | Class-specific vetoes |
| Competing date and class scores | Sub-region hypothesis competition (SHC) | Directed regions and prompt seeds |
| Regions and visual tokens | Iterative prompt refinement (IPR) | Query masks and ordered change events |

## Scope of this release

This repository contains the shared two-view inference core, three independent ablations, SECOND evaluation, and controlled displacement and temporal reversal experiments. It also provides a simple spatial caption for inspecting the largest detected event.

The paper's **51.71% SECOND mF1** uses an extended readout with additional phrase banks, region and endpoint recovery, contour completion, and class-specific checks for sports fields, height and surface appearance. These extensions and the benchmark-specific BCD and captioning pipelines are outside this release. The included scorer can evaluate their exported masks. Running the shared core alone is a separate experiment.

## Install

Use Python 3.12. The CPU tests and mask scorer work without model weights.

~~~bash
git clone https://github.com/whudk/ChangeVerify.git
cd ChangeVerify
python -m pip install -e .
python -m unittest discover -s tests -v
~~~

For RGB inference, install a CUDA build of PyTorch and torchvision, then install [SAM 3](https://github.com/facebookresearch/sam3) with its image and interactive mask APIs. Install the remaining dependencies in the same environment.

~~~bash
python -m pip install -e ".[inference]"
~~~

The development environment used PyTorch 2.7.0 with CUDA 12.6, torchvision 0.22.0, timm 1.0.27 and the SAM 3 image package (0.1.0). Inference uses BF16 autocast. Obtain the two checkpoints from their publishers under their respective terms. Rename the timm safetensors file as shown.

| Local file in the weights directory | Source |
| --- | --- |
| dinov3_vitl16_sat493m.safetensors | [DINOv3-SAT ViT-L/16 in timm format](https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m) |
| sam3.pt | [SAM 3](https://huggingface.co/facebook/sam3) |

## Run one pair

Supply aligned 512 × 512 RGB tiles. The CLI expects a new output directory and uses only local checkpoints.

~~~bash
python -m changeverify --before t1.png --after t2.png --weights weights --out results/pair
~~~

The default vocabulary covers water, non-vegetated ground, low vegetation, trees, buildings and sports fields. For a custom query, supply the target together with plausible competing classes. Query order determines the output IDs.

~~~bash
python -m changeverify --before t1.png --after t2.png --weights weights --queries "building" "bare ground" "trees" --out results/roofs
~~~

Use **--no-cpv**, **--no-shc** and **--no-ipr** independently. **--low-memory** runs the dates separately, offloads the DINO encoder and decodes one prompt at a time. Batch layout can affect floating-point results.

| File | Meaning |
| --- | --- |
| change.png | Union of all accepted query masks |
| query_01.png, … | Binary mask for each requested class, in input order |
| from.png, to.png | Resolved date-specific class IDs, with zero denoting no change |
| from_rgb.png, to_rgb.png | SECOND colors for the default vocabulary |
| candidates.png | Feature-difference support before verification |
| packed.png | Six-bit membership raster for the default vocabulary |
| result.json | Query IDs, settings, areas and a location-aware event description |

## Run SECOND

Use the 593-pair OpenDPR roster and a local SECOND directory. The batch command needs only images. The scoring command reads the labels separately.

~~~bash
python -m changeverify.batch --root data/SECOND/train --roster data/SECOND_val_593.txt --weights weights --out results/packed
python -m changeverify.second --root data/SECOND/train --roster data/SECOND_val_593.txt --pred results/packed --out results/scores.json
~~~

Read the [protocol and diagnostic commands](docs/protocol.md) for the CPV displacement control, ordered transition accuracy, swap agreement and paired bootstrap intervals.

## License

The original code in this repository is released under the [MIT License](LICENSE). Model checkpoints, datasets and dependencies retain their own terms. No weights, imagery or labels are distributed here.
