import argparse
import json
from anthropic import Anthropic
from collections import defaultdict
import random
import time
from pycocotools import annToMask
import re

SEG = re.compile(r"<SEG:\s*A?(\d+)\s*>")
def convert_to_ids(text, valid_ids): 
    ids = [int(x) for x in SEG.findall(text)]
    clean = SEG.sub("<SEG>", text)
    if "<SEG" in SEG.sub("", text):
        return None
    if any(i not in valid_ids for i in ids):
        return None
    return clean, ids

def make_absolute_pos(resolution, annotation):
    mask = annToMask(annotation)
    x = resolution.first / 3
    y = resolution.second / 3
    maximum = 0
    maximum_ind = [-1, -1]
    for a in range(3):
        for b in range(3):
            pixels = 0
            for i in range(a * x, (a + 1) * x):
                for j in range(b * y, (b + 1) * y):
                    if mask[i][j] == 1:
                        pixels += 1
            maximum = max(maximum, pixels)
            if maximum == pixels:
                maximum_ind = [a, b]
    if maximum_ind == [0, 0]:
        return "top left"
    elif maximum_ind == [0, 1]:
        return "top"
    elif maximum_ind == [0, 2]:
        return "top right"
    elif maximum_ind == [1, 0]:
        return "left"
    elif maximum_ind == [1, 1]:
        return "center"
    elif maximum_ind == [1, 2]:
        return "right"
    elif maximum_ind == [2, 0]:
        return "lower left"
    elif maximum_ind == [2, 1]:
        return "down"
    elif maximum_ind == [2, 2]:
        return "lower right"
    else:
        raise ValueError("Invalid annotation")
        return None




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
    client = Anthropic()
    with open(f"{args.annotation_path}") as f:
        coco = json.load(f)

    names = {c["id"]: c["name"] for c in coco["categories"]}

    by_image = defaultdict(list)
    for ann in coco["annotations"]:
        by_image[ann["image_id"]].append(ann)
    system_prompt = f"""
    Context: 
    - Surgical robotics labels of tools and artifacts in a singular frame. The photo will not be provided, only json labels with attributes are provided. 
    - For depth_layer attribute, None means it is neither occluding nor being occluded by any instruments, the lower the depth layer, the closer the instrument is to the camera 
    
    Question requirements: 
    - Let n be the number of instruments and m be the number of adjacent instrument pairs
    - Q = 5n + m + min(3, n(n-1)/2 - m) + 1 where Q is the number of questions in a particular frame
    - Must have one question per instrument per topic ({random.choice(["true or false", "short answer", "sentance"])}), which is listed below 
    - Topics: 
        - Occulation (one instrument blocking another)
        - Action States (grasping, cutting, idle, etc as described in the attributes) 
        - State (Open, Closed, etc as described in the attributes)
        - Contact (as descibed in the attribute)
        - Absolute location
    - Must have n/2 - m fusion questions relating to the interactions between two or more instruments including relative position ({random.choice(["true or false", "short answer", "sentance"])})
    - One question on the observed description of the general surgical scene (long answer / paragraph answer)

    Guidelines with equal significance: 
    - No inferences should be drawn from the labels, and the questions should be as concise as possible. 
    - No other jargon text should be generated other than specifically the questions and answers.
    - The <SEG> token should be used to reference the image segmentation map of tools 
    - There should be one <SEG> token in the Q&A pair for each distinct tool in the frame
    - When referencing a specific tool, action, or state, ALWAYS use the specific word/s or form of the word listed in the input
    - There must be one question about describing the surgical scene, where the answer does not involve using the <SEG> token
    - Each tool in the input has a "ref". When referencing a tool, write its name followed by <SEG: ref>, e.g. "Bipolar Forceps <SEG: A1753>"
    - Only use refs that appear in the input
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
                                "enum": ["occlusion", "action_state", "state", "contact",
                                         "absolute_location", "fusion", "scene_description"],
                            },
                            "question_type": {
                                "type": "string",
                                "enum": ["true_or_false", "short_answer", "sentence", "paragraph"],
                            },
                            "instruments": {          # tools this Q&A refers to
                                "type": "array",
                                "items": {"type": "string"},
                            },
                            "question": {"type": "string"},
                            "answer": {"type": "string"},
                        },
                    "required": ["topic", "question_type", "instruments", "question", "answer"],
                    "additionalProperties": False,
                },
            }
        }
    }
    requests = []
    for img in coco["images"]:
        tools = []
        for ann in by_image[img["id"]]:
            tools.append(
                {
                    "ref": f"A{ann['id']}",
                    "tool": names[ann["category_id"]],
                    "attributes": ann.get("attributes", {}),
                }
            )
        if not tools:
            continue
        requests.append(
            {
                "custom_id": str(img["id"]),
                "params": {
                    "model": "claude-haiku-5-5",
                    "max_tokens": 10000,
                    "system": system_prompt,
                    "output_config": {
                        "format": {"type": "json_schema", "schema": schema}
                    },
                    "messages": [{"role": "user", "content": json.dumps(tools)}],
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
