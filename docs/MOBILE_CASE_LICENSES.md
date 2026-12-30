# Mobile illustration permissions

The four bundled examples are open illustrations, not a clinical validation set.
Their source captions do not provide verified numerical ICDR grades. The app
therefore shows “Not supplied by source” for the reference grade. It does not
infer a grade from a caption or use the model score as a reference.

| Asset | Source and credit | Reuse |
| --- | --- | --- |
| normal | [Fundus photograph-normal retina EDA06](https://commons.wikimedia.org/wiki/File:Fundus_photograph-normal_retina_EDA06.JPG), National Eye Institute, NIH | Public domain |
| background | [Fundus retinopathy EDA03](https://commons.wikimedia.org/wiki/File:Fundus_retinopathy_EDA03.JPG), National Eye Institute, NIH | Public domain |
| lesions | [Fundus – diabetic retinopathy](https://commons.wikimedia.org/wiki/File:Fundus_-_diabetic_retinopathy.png), Shaofeng Hao et al., *Clinical evaluation of AI-assisted screening for diabetic retinopathy in rural areas of midwest China*, PLOS ONE 2022, [doi:10.1371/journal.pone.0275983](https://doi.org/10.1371/journal.pone.0275983) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| proliferative | [Fundus Proliferative retinopathy EDA01](https://commons.wikimedia.org/wiki/File:Fundus_Proliferative_retinopathy_EDA01.JPG), National Eye Institute, NIH | Public domain |

The images were cropped, contrast adjusted, resized and converted to PNG.
Source file SHA-1, derived SHA-256, attribution, source URL and license URL
are recorded in [the case manifest](../mobile/app/src/main/assets/cases/index.json).
The app includes an attribution dialog. No original clinical dataset images are
bundled. The public images are for illustration and can differ from training data.

To add a numerically graded case, provide written permission covering the
specific image's inclusion in an APK, attribution requirements and an approved
train/development row with its original source grade. The existing
`mobile/tools/prepare_case.py` verifies the pinned manifest and checkpoint and
checks desktop score parity. Never use a locked-test row or assume that permission
to train also permits redistribution. Rebuild and rerun Android parity after any
change. Keep the authorization record outside the APK and free of patient data.
