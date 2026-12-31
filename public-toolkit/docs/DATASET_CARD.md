# Dataset card

## Scope

The pinned binary-v2 train/development manifest has 63,292 rows, comprising
56,676 training and 6,616 reused development rows. The reserved count of 6,615
comes from prior documentation. No reserved rows were opened for this audit.
The task maps original grades 0–1 to 0 and grades 2–4 to 1. Ungradable or
unresolved records were quarantined in earlier work. These are image-level
labels. A group ID is present for every row, but group IDs can reflect duplicate
lineage and do not establish patient identity.

## Source inventory

The machine-readable [aggregate audit](audit-aggregate-v3.json) records exact
source, grade and split counts and mapping-rule counts. It verifies the pinned
train/development manifest and the saved development report. It does not
regrade images or establish clinical correctness.

| Source | Provenance and exposure | Terms / limits |
| --- | --- | --- |
| APTOS 2019 | Direct diagnosis CSV and inherited APTOS copies | [Competition terms](https://www.kaggle.com/c/aptos2019-blindness-detection/data), review before redistribution |
| EyePACS | Original and cropped source labels; inherited copies also occur | [EyePACS](https://www.eyepacs.com/data-analysis), verify applicable terms |
| MMRDR CFP | Local 0–4 schema matched published source description | [MMRDR paper](https://www.nature.com/articles/s41597-026-07005-9); paper identifies OIA-DDR as CFP source; local per-image annotation verification incomplete |
| DDR | Official training subset only | [DDR documentation](https://github.com/nkicsl/DDR-dataset); possible MMRDR overlap |
| DeepDRiD | Regular training subset only | [Challenge](https://deepdrid.grand-challenge.org/); confirm original access and terms |
| Archive aliases and Moredataset3 | Inherited or previously documented labels | Derived lineage and redistribution rights remain incomplete; do not treat aliases as independent sources |

Original source licenses and permission for specific uses must be checked with
the provider. Access for research does not grant redistribution. The public
package contains attributed V1.1 illustrations, with no private dataset images
or patient identifiers.

## Processing and limitations

Earlier audits used source-ID joins, exact hashes and heuristic image matching,
then standardized images. The deployed D6 pipeline uses 384px RGB and the
frozen preprocessing recorded in the model card. Some images lack native
resolution and acquisition-quality metadata in this manifest. Unknown
patient linkage, inherited labels, differing cameras and reused sources can
affect estimates. See [scientific audit](SCIENTIFIC_AUDIT.md).
