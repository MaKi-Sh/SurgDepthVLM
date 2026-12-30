import torch
import json
from pycocotools.coco import COCO
import numpy as np
import os
from PIL import Image
from torch.utils.data import Dataset


class dataset(Dataset):
    def __init__(
        self,
        qa_path,
        coco_path,
        image_dir,
        processor,
        sam_transforms,
        condition,
        disparity_dir,
        d_max,
    ):
        if condition not in (
            "rgb",
            "foundationstereo",
            "sgbm",
            "mono",
            "shuffled",
            "zero",
        ):
            raise ValueError(f"Unknown condition: {condition}")
        self.image_dir = image_dir
        self.processor = processor
        self.sam_transforms = sam_transforms
        with open(qa_path) as f:
            self.data = json.load(f)
        self.annotation = COCO(coco_path)
        self.condition = condition
        self.disparity_dir = disparity_dir
        self.d_max = d_max
        # Saved shuffle list: {frame's file_name: file_name to take disparity from}
        if condition == "shuffled":
            with open(os.path.join(disparity_dir, "shuffle.json")) as f:
                self.shuffle = json.load(f)
        # Repeated names would silently load another sequence's frame or disparity
        names = [img["file_name"] for img in self.annotation.dataset["images"]]
        if len(names) != len(set(names)):
            raise ValueError("file_name is not unique: include the sequence in it")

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
        images = [image]
        content = [{"type": "text", "text": "Camera image:"}, {"type": "image"}]
        if self.condition != "rgb":
            if self.condition == "zero":
                disp_map = np.zeros((height, width), dtype=np.uint8)
            else:
                # These conditions differ only in disparity_dir (and name, if shuffled)
                name = self.data[i]["file_name"]
                if self.condition == "shuffled":
                    name = self.shuffle[name]
                name = os.path.splitext(name)[0] + ".npy"
                disp_map = np.load(os.path.join(self.disparity_dir, name))
                disp_map = np.nan_to_num(disp_map, posinf=0.0, neginf=0.0)
                disp_map = (np.clip(disp_map / self.d_max, 0, 1) * 255).astype(np.uint8)
            rgb_dispmap = np.stack([disp_map, disp_map, disp_map], axis=-1)  # (H, W, 3)
            images.append(Image.fromarray(rgb_dispmap))
            content.append(
                {"type": "text", "text": "Disparity map, brighter is closer:"}
            )
            content.append({"type": "image"})
        content.append({"type": "text", "text": question})
        messages = [
            {
                "role": "user",
                "content": content,
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": answer},
                ],
            },
        ]
        full_text = self.processor.apply_chat_template(messages, tokenize=False)
        full = self.processor(text=[full_text], images=images, return_tensors="pt")
        labels = prompt_text = self.processor.apply_chat_template(
            messages[:1], tokenize=False, add_generation_prompt=True
        )
        prompt = self.processor(text=[prompt_text], images=images, return_tensors="pt")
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
