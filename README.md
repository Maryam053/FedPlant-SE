# Plant Disease Classification Using SE-Attention CNN under Federated Learning

> **Research direction:** Evaluating Squeeze-and-Excitation (SE) Attention CNNs for Plant Disease Classification under Non-IID Federated Learning.

## Project Overview

This project investigates whether adding a **Squeeze-and-Excitation (SE) attention mechanism** to a Convolutional Neural Network (CNN) affects plant disease classification performance in a Federated Learning (FL) setting.

We plan to compare two models:

1. **Standard CNN** — the baseline model.
2. **SE-Attention CNN** — the proposed model with Squeeze-and-Excitation blocks.

Both models will be evaluated with two types of client data distributions:

- **IID:** clients have approximately similar class distributions.
- **Non-IID:** clients have different class distributions.

The goal is to measure the effect of SE attention under these conditions. We do not assume in advance that the SE-Attention CNN will perform better; this will be determined through experiments.

## Research Question

**Does incorporating Squeeze-and-Excitation attention into a CNN improve plant disease classification performance under Non-IID Federated Learning compared with a standard CNN?**

## Dataset

We use the **PlantVillage** dataset, specifically its RGB color images.

- Dataset repository: https://github.com/spMohanty/PlantVillage-Dataset
- Dataset directory used in the notebook: `raw/color`
- Initial image count observed: **54,305**
- Number of classes: **38**
- Image dimensions observed: **256 × 256**
- Target label: plant disease / healthy class

The dataset contains images organized into class-specific folders. Each folder name represents a plant and its disease/healthy category.

> Dataset counts and results in this README describe the version and run recorded in the current EDA notebook. They may differ if the upstream dataset changes or a different copy is used.

## Repository Contents

Current project work:

```text
project/
├── README.md
└── PlantVillage_EDA_Federated_Learning.ipynb
```

The notebook currently covers dataset exploration, cleaning, train/test splitting, and creation and validation of IID and Non-IID client partitions.

As the project develops, the repository can be extended with model-training notebooks or scripts, saved configurations, evaluation results, and report materials.

## Work Completed So Far

The current notebook contains the following work:

1. **Dataset loading:** cloned the PlantVillage repository and loaded the RGB `raw/color` folder.
2. **Metadata creation:** collected image paths, class names, file names, and extensions into a Pandas DataFrame.
3. **Class distribution analysis:** examined the number of images in each of the 38 classes.
4. **Plant species analysis:** grouped classes by plant species.
5. **Image visualization:** displayed sample images from different classes.
6. **Image integrity checks:** checked image dimensions, formats, color modes, and unreadable files.
7. **Exact duplicate detection:** used SHA-256 hashes to detect exact file-content duplicates.
8. **Duplicate handling:** removed duplicate copies within the same class.
9. **Pixel exploration:** examined RGB channel values and brightness on a sample of images.
10. **Train/test split:** created a stratified 80/20 split.
11. **IID partitioning:** distributed training data across five clients with approximately similar class proportions.
12. **Non-IID partitioning:** created five clients using a Dirichlet distribution with `alpha = 0.3`, while keeping client sizes approximately equal.
13. **Client analysis:** compared client sizes, class distributions, heatmaps, and label entropy.
14. **Partition saving and validation:** saved partition CSV files and checked that every training sample was assigned exactly once in each partitioning scheme.

## EDA Results Recorded in the Notebook

| Check / operation | Recorded result |
|---|---:|
| Initial images | 54,305 |
| Classes | 38 |
| Image dimensions | 256 × 256 |
| Readable images | 54,305 |
| Unreadable/corrupt images | 0 |
| Exact same-class duplicate files removed | 21 |
| Images after duplicate handling | 54,284 |
| Training images (80%) | 43,427 |
| Testing images (20%) | 10,857 |
| Number of clients | 5 |
| Non-IID Dirichlet alpha | 0.3 |

The notebook also reports that all 38 classes are represented in both the training and test sets.

### Client Partition Sizes

**IID partitions**

| Client | Training images |
|---|---:|
| Client 1 | 8,700 |
| Client 2 | 8,696 |
| Client 3 | 8,684 |
| Client 4 | 8,675 |
| Client 5 | 8,672 |
| **Total** | **43,427** |

**Non-IID partitions**

| Client | Training images |
|---|---:|
| Client 1 | 8,685 |
| Client 2 | 8,685 |
| Client 3 | 8,686 |
| Client 4 | 8,685 |
| Client 5 | 8,686 |
| **Total** | **43,427** |

The client sizes are intentionally kept approximately equal. The key difference between IID and Non-IID partitions is the distribution of disease classes across clients, not the total number of images per client.

### Label Entropy

The notebook calculates label entropy for each client to summarize how diverse its class distribution is.

| Client | IID entropy | Non-IID entropy |
|---|---:|---:|
| Client 1 | 4.8263 | 2.8818 |
| Client 2 | 4.8261 | 3.9599 |
| Client 3 | 4.8250 | 4.0116 |
| Client 4 | 4.8238 | 3.8871 |
| Client 5 | 4.8234 | 3.2609 |

The heatmaps and entropy values are descriptive checks of the generated partitions. They do not, by themselves, demonstrate that one model performs better.

## Methodology Planned for the Next Phase

The planned experiments are:

| Experiment | Model | Client data distribution |
|---|---|---|
| 1 | Standard CNN | IID |
| 2 | SE-Attention CNN | IID |
| 3 | Standard CNN | Non-IID |
| 4 | SE-Attention CNN | Non-IID |

We plan to use **Federated Averaging (FedAvg)** to aggregate client model updates.

At a high level, each federated round will involve:

1. The server sends the current global model to participating clients.
2. Each client trains the model using its own local training data.
3. Clients send model updates to the server.
4. The server aggregates the updates using FedAvg.
5. The updated global model is used in the next round.

The held-out test set will be kept separate from client training and used for evaluation.

### Planned Evaluation

We plan to compare the models using:

- Accuracy
- Precision
- Recall
- Macro F1-score
- Confusion matrix
- Training loss and convergence across federated rounds
- Performance under IID versus Non-IID distributions

The final metrics, plots, and conclusions will be added after the experiments have been run.

## Current Project Status

**Completed in the current notebook:**

- [x] Load PlantVillage RGB dataset
- [x] Explore class and plant-species distributions
- [x] Visualize sample images
- [x] Check image dimensions, formats, and corruption
- [x] Detect and handle exact duplicates
- [x] Explore RGB pixel intensity
- [x] Create stratified train/test split
- [x] Create five IID client partitions
- [x] Create five Non-IID client partitions
- [x] Visualize client distributions and calculate label entropy
- [x] Save and validate client partitions

**Not completed yet:**

- [ ] Finalize image preprocessing for model training
- [ ] Build and train the Standard CNN
- [ ] Build and train the SE-Attention CNN
- [ ] Implement FedAvg training rounds
- [ ] Run all four planned experiments
- [ ] Evaluate and compare model performance
- [ ] Add final results, discussion, and conclusions

## How to Run the Current EDA Notebook

The easiest way to run the notebook is with Google Colab.

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload the EDA notebook.
3. Select a runtime. A GPU is not required for the EDA steps, although it may be useful for later model training.
4. Run the cells in order.

The notebook clones the dataset repository using:

```bash
!git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git /content/PlantVillage-Dataset
```

It reads the RGB images from:

```text
/content/PlantVillage-Dataset/raw/color
```

The notebook saves the train/test and client partition CSV files under:

```text
/content/PlantVillage_Federated_Partitions/
```

**Important:** These paths are inside the Colab runtime. They are temporary unless the files are copied to Google Drive or downloaded. If the Colab runtime is reset, the dataset and generated partition files may need to be downloaded or generated again.

## Important Notes

- The current notebook performs EDA and data partition preparation; it does **not** train either CNN model yet.
- The test set must not be used for local client training or model selection in a way that leaks test information.
- Use the same saved client partitions and comparable training settings when comparing the Standard CNN and SE-Attention CNN.
- The exact duplicate check uses SHA-256, so it detects identical file contents; it does not guarantee detection of visually similar images saved with different file contents.
- Federated Learning keeps raw training images at the clients in the intended setup, but sharing model updates alone does not guarantee complete privacy.
- Final conclusions must be based on experimental results, not assumed improvements.

## References

1. PlantVillage Dataset: https://github.com/spMohanty/PlantVillage-Dataset
2. Hu, J., Shen, L., and Sun, G. “Squeeze-and-Excitation Networks.” CVPR 2018. https://arxiv.org/abs/1709.01507
3. McMahan, B. et al. “Communication-Efficient Learning of Deep Networks from Decentralized Data.” 2017. https://arxiv.org/abs/1602.05629

---

**Project stage:** EDA and federated client partition preparation completed in the current notebook. Model development and federated experiments are the next phase.
