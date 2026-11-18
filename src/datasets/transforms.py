import cv2
import albumentations as A
from albumentations.pytorch import ToTensorV2


IMAGE_SIZE = 352

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def get_train_transforms():
    return A.Compose([
        A.Resize(
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST
        ),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])


def get_valid_transforms():
    return A.Compose([
        A.Resize(
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST
        ),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2()
    ])
