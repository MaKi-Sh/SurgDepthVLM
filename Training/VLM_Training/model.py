import torch
import torch.nn as nn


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
