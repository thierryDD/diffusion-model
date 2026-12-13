from collections import namedtuple
from typing import Optional, Tuple

import os
from torch.utils.data import default_collate, DataLoader, Dataset, random_split
from torchvision.datasets import CelebA, FashionMNIST, ImageFolder
import torchvision.transforms as T


DataInfo = namedtuple('DataInfo', 'image_channels image_size num_classes sigma_data')
DataLoaders = namedtuple('DataLoaders', 'train valid')


def load_dataset_and_make_dataloaders(
        dataset_name: str,
        root_dir: str,
        batch_size: int,
        num_workers: int = 0,
        pin_memory: bool = False    
    ) -> Tuple[DataLoaders, DataInfo]:

    train_dataset, valid_dataset, data_info = load_dataset(dataset_name, root_dir)
    dl = make_dataloaders(train_dataset, valid_dataset, data_info.num_classes, batch_size, num_workers, pin_memory)
    return dl, data_info


def load_dataset(dataset_name='FashionMNIST', root_dir='data') -> Tuple[Dataset, Dataset, DataInfo]:

    match dataset_name:
        
        case 'FashionMNIST':
            # T.ToTensor() converts PIL images to PyTorch Tensors in range [0, 1].
            # T.Pad(2) pads 28 x 28 FashionMNIST images up to 32 x 32
            # T.Normalize(mean=(0.5,), std=(0.5,)) shifts pixel values into range [-1, 1]
            t = T.Compose([T.ToTensor(), T.Pad(2), T.Normalize(mean=(0.5,), std=(0.5,))])

            # separate FashionMNIST into 50,000 training samples and 10,000 validation samples
            train_dataset = FashionMNIST(root_dir, download=True, transform=t)
            train_dataset, valid_dataset = random_split(train_dataset, [50000, 10000])
            num_classes = 10
        
        case 'CelebA':
            t = T.Compose([T.ToTensor(), T.CenterCrop(178), T.Resize(64, antialias=True), T.Normalize(mean=(0.5,), std=(0.5,))])
            train_dataset = ImageFolder(os.path.join(root_dir, 'celeba'), transform=t)
            train_dataset, valid_dataset = random_split(train_dataset, [150000, len(train_dataset) - 150000])
            num_classes = None
        
        case other:
            raise RuntimeError('Unknown dataset: ' + other)

    # a Python shortcut to grab 1 single mini-batch of 10000 images without running a full for loop
    # iter(dl.train) converts the iterable container (dl.train {like a list or dataset}) into an iterator — an object that stands at the start of the dataset, ready to serve batches one by one on demand.
    # next() tells the iterator: "Fetch the very next available batch!" The iterator shuffles 32 images, applies all transforms, stacks them into a 4D Tensor (32, 1, 32, 32), and hands them to you
    x, _ = next(iter(DataLoader(train_dataset, batch_size=10000, shuffle=True)))
    _, c, h, w = x.size()
    assert h == w
    sigma_data = x.std()
    
    return train_dataset, valid_dataset, DataInfo(c, h, num_classes, sigma_data)


def make_dataloaders(
        train_dataset: Dataset,
        valid_dataset: Dataset,
        num_classes: Optional[int],
        batch_size: int,
        num_workers: int = 0,
        pin_memory: bool = False    
    ) -> DataLoaders:

    # When PyTorch loads individual samples from a dataset, they are retrieved as a list of tuples: [(img1, label1), (img2, label2), ...]
    # A collate function is the glue that stacks these individual items into unified batch tensors: (batch_images, batch_labels)
    collate_fn = default_collate if num_classes is not None else lambda batch: (default_collate(batch)[0], None)
    kwargs = {'collate_fn': collate_fn, 'num_workers': num_workers, 'persistent_workers': (num_workers > 0), 'pin_memory': pin_memory}
    
    return DataLoaders(
        # DataLoader: Takes the Dataset and acts as an automated batch manager.
        train=DataLoader(train_dataset, batch_size=batch_size, shuffle=True, **kwargs),
        valid=DataLoader(valid_dataset, batch_size=2 * batch_size, **kwargs)  
    )
