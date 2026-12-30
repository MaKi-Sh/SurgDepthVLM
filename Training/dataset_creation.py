import argparse
import json
from anthropic import Anthropic
from collections import defaultdict
import random
import time
from pycocotools.coco import COCO
import re
import cv2
import numpy as np

SEG = re.compile(r"<SEG:\s*A?(\d+)\s*>")
INSTRUMENTS = {
    "Monopolar Curved Scissors",
    "Bipolar Forceps",
    "Prograsp Forceps",
    "Suction Instrument",
    "Large Needle Driver",
    "Ultrasound Probe",
    "Clip Applier",
}
OBJECTS = {"Clamp", "Thread", "Needle"}
TISSUE = {"Kidney Parenchyma", "Covered Kidney", "Small Intestine"}
POSITIONS = [
    "top left",
    "top",
    "top right",
    "left",
    "center",
    "right",
    "lower left",
    "down",
    "lower right",
]


def convert_to_ids(text, valid_ids):
    ids = [int(x) for x in SEG.findall(text)]
    clean = SEG.sub("<SEG>", text)
    if "<SEG" in SEG.sub("", text):
        return None
    if any(i not in valid_ids for i in ids):
        return None
    return clean, ids


def build_masks(coco_api, anns, names):
    """Call once per image. Returns {annotation id: mask}, instruments only."""
    return {
        a["id"]: coco_api.annToMask(a)
        for a in anns
        if names[a["category_id"]] in INSTRUMENTS
    }


def adjacent(ann_id, anns, names, masks, gap=10):
    """Return (ids adjacent to ann_id, sentences describing each pair)."""
    if ann_id not in masks:  # tissue, clip, etc.
        return [], []

    by_id = {a["id"]: a for a in anns}

    def label(i):
        return f"{names[by_id[i]['category_id']]} <SEG: A{i}>"

    def layer(i):
        value = by_id[i].get("attributes", {}).get("depth_layer")
        return None if value in (None, "", "null", "None", "unclear") else int(value)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
    grown = cv2.dilate(masks[ann_id], kernel)

    ids, sentences = [], []
    for other_id, other_mask in masks.items():
        if other_id == ann_id or not np.any(grown & other_mask):
            continue
        ids.append(other_id)

        mine, theirs = layer(ann_id), layer(other_id)
        if mine is None or theirs is None:
            sentences.append(
                f"The {label(ann_id)} and the {label(other_id)} are near each other, "
                "but neither covers the other."
            )
        elif mine == theirs:
            print(f"CHECK: A{ann_id} and A{other_id} are both on layer {mine}")
        else:
            top, bottom = (ann_id, other_id) if mine < theirs else (other_id, ann_id)
            sentences.append(
                f"The {label(top)} is partly covering the {label(bottom)}."
            )

    return ids, sentences


def make_absolute_pos(mask, single=0.5, cover=0.75):
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        raise ValueError("Empty mask")
    h, w = mask.shape
    cells = (rows * 3 // h) * 3 + (cols * 3 // w)
    share = np.bincount(cells, minlength=9) / len(rows)

    order = np.argsort(-share)
    if share[order[0]] >= single:
        return [POSITIONS[order[0]]]

    result, total = [], 0.0
    for i in order:
        result.append(POSITIONS[i])
        total += share[i]
        if total >= cover:
            break
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--annotation_path", type=str, required=True, help="Path to annotations"
    )
    parser.add_argument(
        "--output_path",
        type=str,
        required=True,
        help="Path to save modified annotations",
    )
    args = parser.parse_args()
    coco_api = COCO(args.annotation_path)
    client = Anthropic()
    with open(f"{args.annotation_path}") as f:
        coco = json.load(f)

    names = {c["id"]: c["name"] for c in coco["categories"]}

    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)

    def build_system_prompt(n, m, o=0):
        """n = number of instruments, m = number of adjacent pairs, o = number of objects in this image."""
        fusion = m + min(3, n * (n - 1) // 2 - m)
        total = 5 * n + fusion + o + 1
        return f"""
    Context: 
    - Surgical robotics labels of tools and artifacts in a singular frame. The photo will not be provided, only json labels with attributes are provided. 
    - For depth_layer attribute, None means it is neither occluding nor being occluded by any instruments, the lower the depth layer, the closer the instrument is to the camera 
    
    Question requirements: 
    - This frame has {n} instruments and {m} adjacent instrument pairs
    - Write exactly {total} questions for this frame
    - Must have one question per instrument per topic ({random.choice(["true or false", "short answer", "sentance"])}), which is listed below 
    - Topics: 
        - Occulation (one instrument blocking another)
        - Action States (grasping, cutting, idle, etc as described in the attributes) 
        - State (Open, Closed, etc as described in the attributes)
        - Contact (as descibed in the attribute)
        - Absolute location
    - Must have exactly {fusion} fusion questions relating to the interactions between two or more instruments including relative position ({random.choice(["true or false", "short answer", "sentance"])})
    - One question on the observed description of the general surgical scene (long answer / paragraph answer)
    - The frame has {o} objects (clamp, thread, needle) listed under "objects": one absolute location question per object, referenced with <SEG: ref> the same way as tools
    - "tissue" lists the tissue visible in the frame: do not ask questions about tissue, only mention its presence in the surgical scene description

    Guidelines with equal significance: 
    - No inferences should be drawn from the labels, and the questions should be as concise as possible. 
    - No other jargon text should be generated other than specifically the questions and answers.
    - The <SEG> token should be used to reference the image segmentation map of tools 
    - There should be one <SEG> token in the Q&A pair for each distinct tool in the frame
    - When referencing a specific tool, action, or state, ALWAYS use the specific word/s or form of the word listed in the input
    - There must be one question about describing the surgical scene, where the answer does not involve using the <SEG> token
    - Each tool in the input has a "ref". When referencing a tool, write its name followed by <SEG: ref>, e.g. "Bipolar Forceps <SEG: A1753>"
    - Only use refs that appear in the input
    - "absolute_pos" lists the region/s of the frame the tool occupies, largest share first. If there are several, the answer must name all of them
    - "adjacent_to" lists the refs of adjacent tools, and "adjacency" describes how they overlap
    - Must be written in the format <SEG: A00> (case sensitive)
    """

    # schema is sample
    schema = {
        "type": "object",
        "properties": {
            "qa_pairs": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "enum": [
                                "occlusion",
                                "action_state",
                                "state",
                                "contact",
                                "absolute_location",
                                "fusion",
                                "scene_description",
                            ],
                        },
                        "question_type": {
                            "type": "string",
                            "enum": [
                                "true_or_false",
                                "short_answer",
                                "sentence",
                                "paragraph",
                            ],
                        },
                        "instruments": {  # tools this Q&A refers to
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "question": {"type": "string"},
                        "answer": {"type": "string"},
                    },
                    "required": [
                        "topic",
                        "question_type",
                        "instruments",
                        "question",
                        "answer",
                    ],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["qa_pairs"],
        "additionalProperties": False,
    }
    requests = []
    for img in coco["images"]:
        tools = []
        anns = by_image[img["id"]]
        masks = build_masks(coco_api, anns, names)
        adjacent_pairs = set()
        for ann in anns:
            if ann["id"] not in masks:  # tissue, clip, etc.
                continue
            adjacent_ids, sentences = adjacent(ann["id"], anns, names, masks)
            for other_id in adjacent_ids:
                adjacent_pairs.add(frozenset((ann["id"], other_id)))
            tools.append(
                {
                    "ref": f"A{ann['id']}",
                    "type": names[ann["category_id"]],
                    "attributes": ann.get("attributes", {}),
                    "absolute_pos": make_absolute_pos(masks[ann["id"]]),
                    "adjacent_to": [f"A{i}" for i in adjacent_ids],
                    "adjacency": sentences,
                }
            )
        objects, tissue = [], []
        for ann in anns:
            name = names[ann["category_id"]]
            if name in OBJECTS:
                objects.append(
                    {
                        "ref": f"A{ann['id']}",
                        "type": name,
                        "absolute_pos": make_absolute_pos(coco_api.annToMask(ann)),
                    }
                )
            elif name in TISSUE and name not in tissue:
                tissue.append(name)
        if not tools:
            continue
        requests.append(
            {
                "custom_id": str(img["id"]),
                "params": {
                    "model": "claude-haiku-5-5",
                    "max_tokens": 15000,
                    "system": build_system_prompt(
                        len(tools), len(adjacent_pairs), len(objects)
                    ),
                    "output_config": {
                        "format": {"type": "json_schema", "schema": schema}
                    },
                    "messages": [
                        {
                            "role": "user",
                            "content": json.dumps(
                                {"tools": tools, "objects": objects, "tissue": tissue}
                            ),
                        }
                    ],
                },
            }
        )
    batch = client.messages.batches.create(requests=requests)
    print("Batch ID:", batch.id)  # save this!

    while batch.processing_status != "ended":
        time.sleep(60)
        batch = client.messages.batches.retrieve(batch.id)
        print(batch.processing_status, batch.request_counts)

    file_names = {img["id"]: img["file_name"] for img in coco["images"]}
    dataset = []
    dropped = 0
    for item in client.messages.batches.results(batch.id):
        if item.result.type != "succeeded":
            print("Failed:", item.custom_id, item.result)
            continue

        message = item.result.message
        if message.stop_reason != "end_turn":
            print("Incomplete:", item.custom_id, message.stop_reason)
            continue

        text = next(b.text for b in message.content if b.type == "text")
        result = json.loads(text)

        image_id = int(item.custom_id)
        valid_ids = {a["id"] for a in by_image[image_id]}

        for qa in result["qa_pairs"]:
            q = convert_to_ids(qa["question"], valid_ids)
            a = convert_to_ids(qa["answer"], valid_ids)
            if q is None or a is None:
                dropped += 1
                continue
            q_text, q_ids = q
            a_text, a_ids = a
            dataset.append(
                {
                    "image_id": image_id,
                    "file_name": file_names[image_id],
                    "topic": qa["topic"],
                    "question_type": qa["question_type"],
                    "question": q_text,
                    "answer": a_text,
                    "question_seg_ann_ids": q_ids,
                    "answer_seg_ann_ids": a_ids,
                }
            )

    print(f"kept {len(dataset)} QA pairs, dropped {dropped}")

    # 4. Save
    with open(args.output_path, "w") as f:
        json.dump(dataset, f, indent=2)
