import torch
import random
import json
import pickle
import os
import numpy as np
import imageio
from PIL import Image, ImageFile
import torchvision.transforms as transforms
import torch.utils.data as data
from .image_folder import make_dataset
from util import task, util
from options.global_config import TextConfig


class CreateDataset(data.Dataset):
    def __init__(self, opt, debug=False):
        self.opt = opt
        self.debug = debug
        self.img_paths, self.img_size = make_dataset(opt.img_file)

        if opt.mask_file != 'none':
            if not opt.mask_file.endswith('.json'):
                self.mask_paths, self.mask_size = make_dataset(opt.mask_file)
            else:
                with open(opt.mask_file, 'r') as f:
                    self.image_bbox = json.load(f)

        self.transform = get_transform(opt)
        text_config = TextConfig(opt.text_config)
        self.max_length = text_config.MAX_TEXT_LENGTH          # 32
        self.vocab_size = text_config.TEXT_VOCAB_SIZE          # 49408

        with open(text_config.CAPTION, 'r') as f:
            self.captions = json.load(f)

        # Prefer a pre-built vocab pickle; otherwise use CLIP tokenizer.
        vocab_path = getattr(text_config, 'VOCAB', None)
        if vocab_path is not None and os.path.exists(vocab_path):
            with open(vocab_path, 'rb') as f:
                vocab = pickle.load(f)
            self.ixtoword = vocab[2]
            self.wordtoix = vocab[3]
            self.tokenizer = None
        else:
            try:
                from transformers import CLIPTokenizer
                self.tokenizer = CLIPTokenizer.from_pretrained(
                    "openai/clip-vit-base-patch32"
                )
                self.ixtoword = None
                self.wordtoix = None
            except Exception as exc:
                raise RuntimeError(
                    "Either provide a VOCAB pickle in global_config.py or "
                    "install transformers with CLIP tokenizer support."
                ) from exc

        self.epoch = 0

    def __getitem__(self, index):
        index = self.epoch * self.img_size + index
        img, img_path = self.load_img(index)
        mask = self.load_mask(img, index, img_path)
        assert sum(img.shape) == sum(mask.shape), (img.shape, mask.shape)
        caption_idx, caption_len, caption, img_name = self._load_text_idx(index)
        return {'img': img, 'img_path': img_path, 'mask': mask,
                'caption_idx': torch.Tensor(caption_idx).long(),
                'caption_len': caption_len,
                'caption_text': caption,
                'image_path': img_name}

    def __len__(self):
        return self.img_size

    def name(self):
        return "inpainting dataset"

    def load_img(self, index):
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        img_path = self.img_paths[index % self.img_size]
        img_pil = Image.open(img_path).convert('RGB')
        img = self.transform(img_pil)
        img_pil.close()
        return img, img_path

    # ---------- Text loading ----------
    def _load_text_idx(self, image_index):
        img_name = os.path.basename(self.img_paths[image_index % self.img_size])
        captions = self.captions.get(img_name, ["a mural painting"])
        if isinstance(captions, list):
            caption = captions[0] if len(captions) > 0 else "a mural painting"
        else:
            caption = captions

        if self.tokenizer is not None:
            encoded = self.tokenizer(
                caption,
                max_length=self.max_length,
                padding='max_length',
                truncation=True,
                return_tensors='pt',
            )
            caption_idx = encoded['input_ids'].squeeze(0).tolist()
            caption_len = int(encoded['attention_mask'].sum().item())
        else:
            caption_idx, caption_len = util._caption_to_idx(
                self.wordtoix, caption, self.max_length
            )

        return caption_idx, caption_len, caption, img_name

    def load_mask(self, img, index, img_path):
        mask_type_index = random.randint(0, len(self.opt.mask_type) - 1)
        mask_type = self.opt.mask_type[mask_type_index]

        if mask_type == 0:
            return task.center_mask(img)

        if mask_type == 1:
            return task.random_regular_mask(img)

        if mask_type == 2:
            return task.random_irregular_mask(img)

        if mask_type == 3:
            mask_index = index
            mask_pil = Image.open(self.mask_paths[mask_index]).convert('RGB')
            mask_transform = get_transform_mask(self.opt)
            mask = (mask_transform(mask_pil) == 0).float()
            mask_pil.close()
            return mask

        if mask_type == 4:
            if os.path.basename(img_path) not in self.image_bbox:
                return task.random_regular_mask(img)
            img_original = np.asarray(Image.open(img_path).convert('RGB'))
            mask = np.zeros_like(img_original)
            bboxes = self.image_bbox[os.path.basename(img_path)]
            choosen_box = 0, 0, 0, 0
            max_area = 0
            for x1, x2, y1, y2 in bboxes:
                area = (x2 - x1) * (y2 - y1)
                if area > max_area:
                    max_area = area
                    choosen_box = x1, x2, y1, y2
            x1, x2, y1, y2 = choosen_box
            mask[x1:x2, y1:y2] = 1
            mask_pil = Image.fromarray(mask)
            mask_transform = get_transform_mask(self.opt)
            mask = (mask_transform(mask_pil) == 0).float()
            mask_pil.close()
            return mask


def dataloader(opt):
    datasets = CreateDataset(opt)
    dataset = data.DataLoader(
        datasets,
        batch_size=opt.batchSize,
        shuffle=not opt.no_shuffle,
        num_workers=int(opt.nThreads),
        pin_memory=True,
    )
    return dataset


def get_transform_mask(opt):
        transform_list = []
    osize = [opt.loadSize[0], opt.loadSize[1]]
    fsize = [opt.fineSize[0], opt.fineSize[1]]
    if opt.isTrain:
        if opt.resize_or_crop == 'resize_and_crop':
            transform_list.append(transforms.Resize(osize))
            transform_list.append(transforms.RandomCrop(fsize))
        elif opt.resize_or_crop == 'crop':
            transform_list.append(transforms.RandomCrop(fsize))
        if not opt.no_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        if not opt.no_rotation:
            transform_list.append(transforms.RandomRotation(3))
    else:
        transform_list.append(transforms.Resize(fsize))

    transform_list += [transforms.ToTensor()]
    return transforms.Compose(transform_list)


def get_transform(opt):
    transform_list = []
    osize = [opt.loadSize[0], opt.loadSize[1]]
    fsize = [opt.fineSize[0], opt.fineSize[1]]
    if opt.isTrain:
        if opt.resize_or_crop == 'resize_and_crop':
            transform_list.append(transforms.Resize(osize))
            transform_list.append(transforms.RandomCrop(fsize))
        elif opt.resize_or_crop == 'crop':
            transform_list.append(transforms.RandomCrop(fsize))
        if not opt.no_augment:
            transform_list.append(transforms.ColorJitter(0.0, 0.0, 0.0, 0.0))
        if not opt.no_flip:
            transform_list.append(transforms.RandomHorizontalFlip())
        if not opt.no_rotation:
            transform_list.append(transforms.RandomRotation(3))
    else:
        transform_list.append(transforms.Resize(fsize))

    transform_list += [transforms.ToTensor()]
    return transforms.Compose(transform_list)