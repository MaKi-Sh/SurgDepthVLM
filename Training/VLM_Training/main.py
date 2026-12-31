import argparse
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from peft import LoraConfig, get_peft_model
from sam2.build_sam import build_sam2
import os
from torch.utils.data import DataLoader
from sam2.utils.transforms import SAM2Transforms
import wandb

from data import dataset
from losses import loss
from model import wrapper
@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    total, dice, masks = 0.0, 0.0, 0
    for data in loader:
        gt = data.pop("gt_mask")
        gt = gt.to(device) if gt is not None else None
        it = {k: v.to(device) if torch.is_tensor(v) else v for k, v in data.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            text_loss, pred = model(**it)
        pred = pred.float() if pred is not None else None
        total += loss(pred, gt, text_loss)[3].item()
        if pred is not None:
            p, g = pred > 0, gt > 0.5
            inter = (p & g).sum((1, 2)).float()
            dice += (2 * inter / (p.sum((1, 2)) + g.sum((1, 2)))).sum().item()
            masks += len(g)
    model.train()
    return {"val/total": total / len(loader), "val/dice": dice / max(masks, 1)}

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
    processor.chat_template = AutoProcessor.from_pretrained(
        "Qwen/Qwen2.5-VL-7B-Instruct"
    ).chat_template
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
    VAL = {"seq_3", "seq_16"}
    seq = [d["file_name"].split("_frame")[0] for d in train_data.data]
    train_ids = [i for i, s in enumerate(seq) if s not in VAL]
    val_ids = [i for i, s in enumerate(seq) if s in VAL]
    Subset = torch.utils.data.Subset
    train_loader = DataLoader(Subset(train_data, train_ids), batch_size=1, shuffle=True, num_workers=4, collate_fn=lambda b: b[0])
    val_loader = DataLoader(Subset(train_data, val_ids), batch_size=1, num_workers=4, collate_fn=lambda b: b[0])
    num_epochs = 3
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
        entity="SurgDepthVLM",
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
    best = float("inf")
    best_path = os.path.join(args.output_path, "best.pt")
    if args.resume and os.path.exists(best_path):  # Keep the best score when resuming
        best = torch.load(best_path, map_location="cpu")["val/total"]
    if ckpt:  # Restore last so nothing above changes the random state
        torch.set_rng_state(ckpt["cpu_rng"])
        torch.cuda.set_rng_state(ckpt["cuda_rng"])
        del ckpt
    bad_updates = 0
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
                norm = torch.nn.utils.clip_grad_norm_(fast + decoder + slow, 1.0)
                if torch.isfinite(norm):
                    optimizer.step()
                    bad_updates = 0
                else:  # One bad gradient would turn every weight into NaN
                    bad_updates += 1
                    print(f"SKIPPED update: epoch {epoch} step {step + 1}, norm {norm}")
                    if bad_updates >= 10:
                        raise RuntimeError("10 non-finite updates in a row")
                optimizer.zero_grad()
            if (step + 1) % 1000 == 0:  # Weights-only backup within the epoch
                os.makedirs(args.output_path, exist_ok=True)
                torch.save(
                    {
                        name: p.detach().cpu()
                        for name, p in model_wrapper.named_parameters()
                        if p.requires_grad
                    },
                    os.path.join(args.output_path, "backup.pt"),
                )
        trainable = {
            name: p.detach().cpu()
            for name, p in model_wrapper.named_parameters()
            if p.requires_grad
        }
        os.makedirs(args.output_path, exist_ok=True)
        metrics = validate(model_wrapper, val_loader, device)
        wandb.log({**metrics, "epoch": epoch})
        if metrics["val/total"] < best:
            best = metrics["val/total"]
            torch.save({"model": trainable, "epoch": epoch, "best": best, **metrics}, os.path.join(args.output_path, "best.pt"))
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
