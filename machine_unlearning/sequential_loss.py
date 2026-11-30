import os
import random
from pathlib import Path

import torch
from torch.nn.functional import mse_loss
from torch.utils.data import ConcatDataset, Subset
from torch.utils.data.dataloader import default_collate

from constants.const import theme_available
from dataset import StyleDataset, get_transform, setup_model


class SequentialLoss:
    def __init__(self, model, config_path, ckpt_path, forget_data_dir, remain_dl, image_size, parameters):
        self.alpha = float(os.getenv('ANCHOR_WEIGHT', '0'))
        self.beta = float(os.getenv('REPLAY_WEIGHT', '0'))
        past = os.getenv('PAST_STYLES', '').split()
        self.replay = []
        if not (self.alpha or (self.beta and past)):
            return
        self.model = model
        self.rng = random.Random(0)
        self.batch_size = remain_dl.batch_size
        self.retain_set = os.getenv('RETAIN_SET', 'wide')
        current = Path(forget_data_dir)
        erased = set(os.getenv('STYLE_SEQUENCE', '').split()) | set(past) | {current.name}
        self.styles = [style for style in theme_available if style not in erased and style != 'Seed_Images']
        transform = get_transform(size=image_size)
        self.replay = [self._dataset(current.parent / style, transform) for style in past] if self.beta else []
        self.retain = remain_dl.dataset
        if self.alpha and self.retain_set == 'wide':
            wide = ConcatDataset([self._dataset(current.parent / style, transform) for style in self.styles])
            self.retain = Subset(wide, random.Random(0).sample(range(len(wide)), len(self.retain)))
        base_ckpt = os.environ['BASE_CKPT']
        anchor_ckpt = ckpt_path if os.getenv('ANCHOR_REFERENCE') == 'previous' else base_ckpt
        self.original = None
        if self.replay or anchor_ckpt == base_ckpt:
            self.original = setup_model(config_path, base_ckpt, model.device).requires_grad_(False)
        self.anchor = self.original
        if self.alpha and anchor_ckpt != base_ckpt:
            self.anchor = setup_model(config_path, anchor_ckpt, model.device).requires_grad_(False)
        if self.alpha and self.retain_set == 'weights':
            selected = set(map(id, parameters))
            original = dict(self.anchor.model.diffusion_model.named_parameters())
            self.weights = [(param, original[name]) for name, param in model.model.diffusion_model.named_parameters()
                            if id(param) in selected]

    @staticmethod
    def _dataset(directory, transform):
        return StyleDataset(directory / 'images.txt', directory / 'prompts.txt', transform=transform)

    def _prediction_loss(self, dataset, reference, replay=False):
        indices = self.rng.sample(range(len(dataset)), self.batch_size)
        images, prompts = default_collate([dataset[index] for index in indices])
        prompts = list(prompts)
        reference_prompts = prompts
        if replay:
            styles = self.rng.choices(self.styles, k=len(prompts))
            reference_prompts = [f"{prompt.rsplit(' in ', 1)[0]} in {style.replace('_', ' ')} style."
                                 for prompt, style in zip(prompts, styles)]
        with torch.no_grad():
            batch = {'edited': images, 'edit': {'c_crossattn': prompts}}
            latents, cond = self.model.get_input(batch, self.model.first_stage_key, uncond=0)
            t = torch.randint(self.model.num_timesteps, (len(images),), device=latents.device)
            noisy = self.model.q_sample(latents, t, noise=torch.randn_like(latents))
            target = reference.apply_model(noisy, t, reference.get_learned_conditioning(reference_prompts))
        return mse_loss(self.model.apply_model(noisy, t, cond), target)

    def backward(self):
        if self.alpha:
            if self.retain_set == 'weights':
                loss = torch.stack([(param - ref).norm() for param, ref in self.weights]).norm()
            else:
                loss = self._prediction_loss(self.retain, self.anchor)
            (self.alpha * loss).backward()
        if self.replay:
            loss = self._prediction_loss(self.rng.choice(self.replay), self.original, replay=True)
            (self.beta * len(self.replay) * loss).backward()
