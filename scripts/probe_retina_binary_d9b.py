"""Public DINOv2 Small fallback to the frozen DINOv3 probe."""
from probe_retina_binary_d9 import main

if __name__ == '__main__':
    main(model_id='facebook/dinov2-small', revision='ed25f3a31f01632728cabb09d1542f84ab7b0056',
         experiment='binary-d9b-frozen-dinov2-probe-v1')
