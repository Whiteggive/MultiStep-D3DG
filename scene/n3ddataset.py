from torch.utils.data import Dataset
import numpy as np
from PIL import Image
from torchvision import transforms as T
import copy
class N3DDataset(Dataset):
    def __init__(
        self,
        dataset,
    ):
        self.dataset = dataset
    def __getitem__(self, index):
        cam = copy.deepcopy(self.dataset[index])
        image = Image.open(cam.image_path)
        image = image.resize(cam.img_wh, Image.LANCZOS)
        image = T.ToTensor()(image)
        cam.original_image = image.clamp(0.0, 1.0)
        cam.image_width = cam.original_image.shape[2]
        cam.image_height = cam.original_image.shape[1]
        return cam
    def __len__(self):
        return len(self.dataset)
