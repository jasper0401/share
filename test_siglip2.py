
import requests
import pathlib as pl
from PIL import Image

import torch
from transformers import pipeline
from transformers import AutoProcessor, AutoModel

#model = AutoModel.from_pretrained("google/siglip2-base-patch16-224", dtype=torch.float16, device_map="auto", attn_implementation="sdpa")
#processor = AutoProcessor.from_pretrained("google/siglip2-base-patch16-224")
# load pipeline
ckpt = "google/siglip2-so400m-patch16-naflex"
image_classifier = pipeline(model=ckpt, task="zero-shot-image-classification")



for f in pl.Path("./images").glob("*.jpg"):
    print (f)
    image = Image.open(f)
    #candidate_labels = ["a Pallas cat", "a lion", "a Siberian tiger"]
    candidate_labels = ["left side profile", "right side profile", "left front quarter", "left rear quater", "right front quater", "right rear quarter", "front", "rear"]

    # follows the pipeline prompt template to get same results
    #texts = [f'This photo was taken in the angle of {label}.' for label in candidate_labels]

    # run inference
    outputs = image_classifier(image, candidate_labels)
    score = 0
    ans = None
    for out in outputs:
        if out["score"] > score:
            score = out["score"]
            ans = out["label"]
    print (ans)

    """
    # IMPORTANT: we pass `padding=max_length` and `max_length=64` since the model was trained with this
    inputs = processor(text=texts, images=image, padding="max_length", max_length=64, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)

    logits_per_image = outputs.logits_per_image
    #print (logits_per_image)
    probs = torch.sigmoid(logits_per_image)
    prediction = torch.argmax(probs)
    print (logits_per_image, prediction)

    print(f"{probs[0][0]:.1%} that image 0 is '{candidate_labels[prediction]}'")
    """