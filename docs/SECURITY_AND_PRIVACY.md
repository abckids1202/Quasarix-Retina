# Research data and privacy

Keep raw images, private manifests, per-image predictions, checkpoints and review files in authorized local storage. Do not commit them or publish them without checking dataset terms and permissions. The audit evidence in this repository contains aggregate results and checksums. Do not expose patient identifiers or source paths in public demonstrations.

The binary trainer does not upload data. A public release should use only permission-cleared static examples with attribution, or clearly marked synthetic interface illustrations. Keep any optional local inference service bound to loopback and avoid retaining uploaded images. Review the existing app before connecting it to a new checkpoint. The current binary training work does not deploy a public intake service.

RetinaBench is a research prototype. Its scores do not establish a diagnosis, clinical referral decision or absence of disease.
