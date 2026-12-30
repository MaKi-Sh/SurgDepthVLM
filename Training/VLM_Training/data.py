import torch
import json
from pycocotools.coco import COCO
import numpy as np
import os
from PIL import Image
from torch.utils.data import Dataset


class dataset(Dataset):
    def __init__(self, qa_path, coco_path, image_dir, processor, sam_transforms):
        self.image_dir = image_dir
        self.processor = processor
        self.sam_transforms = sam_transforms
        with open(qa_path) as f:
            self.data = json.load(f)
        self.annotation = COCO(coco_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        question = self.data[i]["question"]
        answer = self.data[i]["answer"]
        label_ids = (
            self.data[i]["question_seg_ann_ids"] + self.data[i]["answer_seg_ann_ids"]
        )
        ann = self.annotation.loadAnns(label_ids)
        stack_anns = []
        for a in ann:
            stack_anns.append(self.annotation.annToMask(a))
        tensor = torch.from_numpy(np.stack(stack_anns)).float() if stack_anns else None
        frame = os.path.join(self.image_dir, self.data[i]["file_name"])
        image = Image.open(frame).convert("RGB")
        samimage = self.sam_transforms(image).unsqueeze(0)
        width, height = image.size
        target_size = (height, width)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": question},
                ],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": answer},
                ],
            },
        ]
        full_text = self.processor.apply_chat_template(messages, tokenize=False)
        full = self.processor(text=[full_text], images=[image], return_tensors="pt")
        labels = prompt_text = self.processor.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        prompt = self.processor(text=[prompt_text], images=[image], return_tensors="pt")
        answer_start = prompt["input_ids"].shape[1]
        labels = full["input_ids"].clone()
        labels[:, :answer_start] = -100
        return {
            **full,
            "labels": labels,
            "samimage": samimage,
            "target_size": target_size,
            "gt_mask": tensor,
        }
