import argparse
import torch
import torch.nn as nn
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from sam2.build_sam import build_sam2
from monai.losses import DiceLoss
import json
from pycocotools.coco import COCO
import numpy as np
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sam2.utils.transforms import SAM2Transforms
import wandb


# Bridge MLP (multilayer perceptron)
class bridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(3584, 3584), nn.ReLU(), nn.Linear(3584, 256)
        )

    def forward(self, input):
        return self.model(input)


# Wrapper
class wrapper(nn.Module):
    def __init__(self, peftmodel, sammodel, tokenid):
        super().__init__()
        self.peftmodel = peftmodel
        self.sammodel = sammodel
        self.tokenid = tokenid
        self._bb_feat_sizes = [(256, 256), (128, 128), (64, 64)]
        self.bridge = bridge()

    def set_image(self, samimage):
        """
        Calculates the image embeddings for the provided image, allowing
        masks to be predicted with the 'predict' method.

        Arguments:
          image (np.ndarray or PIL Image): The input image to embed in RGB format. The image should be in HWC format if np.ndarray, or WHC format if PIL Image
          with pixel values in [0, 255].
          image_format (str): The color format of the image, in ['RGB', 'BGR'].
        """
        backbone_out = self.sammodel.forward_image(samimage)
        _, vision_feats, _, _ = self.sammodel._prepare_backbone_features(backbone_out)
        # Add no_mem_embed, which is added to the lowest rest feat. map during training on videos
        if self.sammodel.directly_add_no_mem_embed:
            vision_feats[-1] = vision_feats[-1] + self.sammodel.no_mem_embed

        feats = [
            feat.permute(1, 2, 0).view(1, -1, *feat_size)
            for feat, feat_size in zip(vision_feats[::-1], self._bb_feat_sizes[::-1])
        ][::-1]
        return feats

    def forward(
        self,
        samimage,
        labels,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw,
        target_size,
        mm_token_type_ids=None,
    ):
        # Older transformers versions don't return or accept mm_token_type_ids
        extra = {}
        if mm_token_type_ids is not None:
            extra["mm_token_type_ids"] = mm_token_type_ids
        temp = self.peftmodel(
            labels=labels,
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            output_hidden_states=True,
            **extra,
        )  # Call Qwen model
        last_entry = temp.hidden_states[-1]  # Retrieve hidden states from model output
        last_entry_filtered = last_entry[
            input_ids == self.tokenid
        ]  # Filter <SEG> tokens
        last_entry_float = last_entry_filtered.float()  # convert to float32
        bridged_entry = self.bridge(last_entry_float)  # construct bridge
        segnum = bridged_entry.shape[0]  # segnum is number of <SEG> tokens
        if not segnum:  # If empty, don't output segmentations
            return temp.loss, None
        bridged_entry = bridged_entry.unsqueeze(1)  # Unsqueeze bridge entry
        feats = self.set_image(samimage)  # segmentation with SAM2
        sparse, dense = self.sammodel.sam_prompt_encoder(
            points=None, boxes=None, masks=None
        )  # encoder
        dense_pe = self.sammodel.sam_prompt_encoder.get_dense_pe()
        low_res_mask = self.sammodel.sam_mask_decoder(
            image_embeddings=feats[2],
            image_pe=dense_pe,
            sparse_prompt_embeddings=bridged_entry,
            dense_prompt_embeddings=dense.expand(segnum, -1, -1, -1),
            multimask_output=False,
            repeat_image=True,
            high_res_features=[feats[0], feats[1]],
        )  # Decoder
        resized_mask = torch.nn.functional.interpolate(
            low_res_mask[0],
            size=target_size,
            mode="bilinear",
        )
        resized_mask = resized_mask.squeeze(1)
        return temp.loss, resized_mask


Dicefn = DiceLoss(
    sigmoid=True,
)


def loss(pred_mask, gt_mask, text_loss):
    if pred_mask == None or gt_mask == None:
        return text_loss, torch.tensor(0.0), torch.tensor(0.0), text_loss
    BCE = torch.nn.functional.binary_cross_entropy_with_logits(  # Binary Cross Entropy loss
        pred_mask,
        gt_mask,
    )
    pred_mask = pred_mask.unsqueeze(1)
    gt_mask = gt_mask.unsqueeze(1)

    Dice = Dicefn(pred_mask, gt_mask)
    BCE = BCE.float()
    Dice = Dice.float()
    return text_loss, BCE, Dice, text_loss + 2.0 * BCE + 0.5 * Dice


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa_path", type=str, default="", help="")
    parser.add_argument("--coco_path", type=str, default="", help="")
    parser.add_argument("--output_path", type=str, default="", help="")
    parser.add_argument("--image_path", type=str, default="", help="")
    parser.add_argument(
        "--resume", type=str, default="", help="Path to last.pt to resume from"
    )
    parser.add_argument(
        "--save_every", type=int, default=10, help="Epochs between kept snapshots"
    )
    args = parser.parse_args()
    torch.manual_seed(42)
    # Load model
    model_id = "nvidia/Qwen2.5-VL-7B-Surg-CholecT50"
    processor = AutoProcessor.from_pretrained(model_id)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    )
    # Add special token (<SEG>)
    num_added = processor.tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<SEG>"]}
    )
    seg_id = processor.tokenizer.convert_tokens_to_ids("<SEG>")
    # LoRA config
    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "v_proj",
            "k_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        exclude_modules=".*visual.*",
        trainable_token_indices={
            "embed_tokens": [seg_id],
            "lm_head": [seg_id],
        },
        bias="none",
        task_type="CAUSAL_LM",
    )
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    peft_model = get_peft_model(model, config)
    # Build SAM2
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_cfg = "configs/sam2.1/sam2.1_hiera_l.yaml"
    ckpt_path = "checkpoints/sam2.1_hiera_large.pt"

    sammodel = build_sam2(model_cfg, ckpt_path, device=device)
    sammodel.requires_grad_(False)
    sammodel.sam_mask_decoder.requires_grad_(True)
    # Build wrapper between SAM and Qwen2.5
    model_wrapper = wrapper(peft_model, sammodel, seg_id).to("cuda")
    fast, decoder, slow = [], [], []
    for name, p in model_wrapper.named_parameters():
        if not p.requires_grad:
            continue
        if "sam_mask_decoder" in name:
            decoder.append(p)
        elif "bridge" in name:
            fast.append(p)
        else:
            slow.append(p)
    model_wrapper.train()
    sam_transforms = SAM2Transforms(resolution=1024, mask_threshold=0.0)

    train_data = dataset(
        qa_path=args.qa_path,
        coco_path=args.coco_path,
        image_dir=args.image_path,
        processor=processor,
        sam_transforms=sam_transforms,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": fast, "lr": 1e-3},
            {"params": decoder, "lr": 1e-4},
            {"params": slow, "lr": 1e-4},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    )
    by_frame = {}
    for i, d in enumerate(train_data.data):
        by_frame.setdefault(d["image_id"], []).append(i)

    def no_seg(i):
        d = train_data.data[i]
        return not (d["question_seg_ann_ids"] or d["answer_seg_ann_ids"])

    chosen = []
    for ids in list(by_frame.values())[:10]:
        chosen += sorted(ids, key=no_seg)[:4]  # entries with <SEG> come first
    subdata = torch.utils.data.Subset(train_data, chosen)
    train_loader = DataLoader(
        dataset=subdata, batch_size=1, shuffle=True, collate_fn=lambda b: b[0]
    )
    num_epochs = 100
    start_epoch = 0
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        result = model_wrapper.load_state_dict(ckpt["model"], strict=False)
        missing = {
            n for n, p in model_wrapper.named_parameters() if p.requires_grad
        } & set(result.missing_keys)
        if missing or result.unexpected_keys:
            raise ValueError(
                f"Checkpoint mismatch: missing {missing}, "
                f"unexpected {result.unexpected_keys}"
            )
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
    wandb.init(
        project="SurgDepthVLM",
        id=ckpt["wandb_id"] if ckpt else None,
        resume="allow" if ckpt else None,
        config={
            "learning_rate_fast": 1e-3,
            "learning_rate_decoder": 1e-4,
            "learning_rate_slow": 1e-4,
            "epochs": num_epochs,
            "batch_size": 1,
            "optimizer": "AdamW",
            "architecture": "Transformer",
            "dataset": "EndoVis-2018-Modified",
            "seed": 42,
        },
    )
    if ckpt:  # Restore last so nothing above changes the random state
        torch.set_rng_state(ckpt["cpu_rng"])
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
        del ckpt
    for epoch in range(start_epoch, num_epochs):
        running = 0.0
        for step, data in enumerate(train_loader):
            gt_mask = data.pop("gt_mask")
            if gt_mask is not None:
                gt_mask = gt_mask.to(device)
            it = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}

            with torch.autocast("cuda", dtype=torch.bfloat16):
                text_loss, pred_mask = model_wrapper(**it)

            if pred_mask is not None:
                pred_mask = pred_mask.float()
            text_loss, bce, dice, total = loss(pred_mask, gt_mask, text_loss)
            full_total = total.item()
            total = total / 8
            total.backward()
            print(text_loss.item(), bce.item(), dice.item(), full_total)
            wandb.log(
                {
                    "text_loss": text_loss.item(),
                    "bce": bce.item(),
                    "dice": dice.item(),
                    "total": full_total,
                }
            )
            if (step + 1) % 8 == 0 or step + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(fast + decoder + slow, 1.0)
                optimizer.step()
                optimizer.zero_grad()
        trainable = {
            name: p.detach().cpu()
            for name, p in model_wrapper.named_parameters()
            if p.requires_grad
        }
        os.makedirs(args.output_path, exist_ok=True)
        # last.pt is overwritten every epoch and has everything needed to resume
        last_path = os.path.join(args.output_path, "last.pt")
        torch.save(
            {
                "model": trainable,
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "wandb_id": wandb.run.id,
            },
            last_path + ".tmp",
        )
        os.replace(last_path + ".tmp", last_path)  # a crash can't corrupt last.pt
        # Weights-only snapshots are kept
        if (epoch + 1) % args.save_every == 0 or epoch + 1 == num_epochs:
            torch.save(trainable, os.path.join(args.output_path, f"epoch_{epoch}.pt"))
    print("Training Completed")
    wandb.finish()
