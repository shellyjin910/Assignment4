# save_image.py

import base64
import json

json_file = "response_1764473278518.json"

with open(json_file, "r") as f:
    data = json.load(f)


b64 = data["image_base64"].split(",")[1]
img_bytes = base64.b64decode(b64)

with open("generated.png", "wb") as f:
    f.write(img_bytes)

print("saved as generated.png")
