# Public case gallery format

The hosted gallery reads `web/public/cases.json`. It starts empty by design. Add an entry only after confirming that the image, overlay, and associated derived results can be publicly displayed.

```json
[
  {
    "id": "idrid-example-001",
    "title": "Case 001",
    "image": "/cases/idrid-example-001.png",
    "overlay": "/cases/idrid-example-001-gradcam.png",
    "source": "IDRiD",
    "license": "CC BY 4.0",
    "attribution": "Porwal et al., Indian Diabetic Retinopathy Image Dataset (IDRiD), IEEE DataPort, 2018",
    "model_version": "retinabench-resnet18-...",
    "score": 0.0,
    "threshold": 0.5,
    "predicted_label": "grade_0_to_1",
    "reference_grade": 0
  }
]
```

Replace all example values with measured results before adding an entry. Do not commit a case with invented scores or labels. The reference grade remains hidden in the interface until a viewer chooses to reveal it. Do not add APTOS competition images to the public gallery.
