# Dataset possession review

This review compares the user-provided list with the local Downloads/Diabetes tree, D1 manifest, and project provenance records. A named folder or label file alone does not prove possession of the full image dataset. Anonymous mixed folders may contain additional copies whose origins remain unresolved.

## Confirmed locally

| Dataset | Local evidence and use |
|---|---|
| EyePACS | `archive (3)` contains images and label CSVs. Original and cropped sources appear in D1. Cropped views are not independent images. |
| APTOS 2019 | `aptos2019-blindness-detection` contains images and labels. A screened subset is in D1. |
| DDR | Full archive extracted in `DDR-extracted-full`; 3,383 screened training images added to D1. Other DDR rows were excluded or reserved. |
| DeepDRiD | `DeepDRiD-1.1` has regular and ultra-widefield images and labels. D1 added 366 screened regular training views. |
| MMRDR-CFP | `Moredataset4` contains CFP images and `RetinKANNOT.csv`. A screened subset is in D1. The CFP images are reported as reannotated DDR images, so check overlap. |

## Partial access

| Dataset | Local evidence and use |
|---|---|
| Messidor-2 | `archive` and `archive1` contain identical adjudicated label CSVs. No matching image filename stems were found in the inspected Downloads/Diabetes tree. Images are not confirmed locally. |
| FGADR | `FGADR-gh-pages` contains repository documentation and illustrations. The dataset image release is not present in that folder. |
| IDRiD | Referenced in project documentation. No complete named raw dataset or D1 source was confirmed. Project references do not establish possession. |

## No confirmed original dataset found

FDR26, SUSTech-SYSU, MFIDDR, Bangladesh ocular dataset, BRSET, mBRSET, MAPLES-DR, Retinal-Lesions/RLDR, SRahim retinal dataset and Bangladesh Multi-Disease Retinal Dataset were not identified as complete, provenance-confirmed local releases or D1 sources. Check anonymous mixed-folder provenance before concluding an image is genuinely new. MAPLES-DR and RLDR are derived from existing source collections according to the supplied list.

No files were downloaded, removed or added to training during this review.
