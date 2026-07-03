import json
import re
import time
from pathlib import Path
from typing import Iterable, List, Optional

import requests


# RMBench labels exposed to the VLM.
# Keep these broad and visual: the VLM should describe what it sees, not
# simulator-internal actor names such as sapien-block1/sapien-block2.
# Perception uses the VLM text directly as the LangSAM prompt. Keep labels
# broad but allow spatial/color descriptors like "left red cube".
RMBENCH_OBJECT_CANDIDATES = [
    "plasticbox",
    "breadbasket",
    "cover",
    "numbercard",
    "red button",
    "check_button",
    "shelf",
    "toycar",
    "mouse",
    "stapler",
    "bell",
    "box",
    "lamp",
    "switch",
    "battery_slot_gauge",
    "battery",
    "cube",
    "vis_box",
]


class VLM:
    def __init__(
        self,
        vlm_name: str,
        image=None,
        candidate_objects: Optional[Iterable[str]] = None,
    ):

        self.name = vlm_name
        self.raw_output = ""
        self.image = image
        self.candidate_objects = self._normalize_candidates(candidate_objects)
        self.prompt = self._build_prompt(self.candidate_objects)

    @staticmethod
    def _normalize_candidates(candidate_objects: Optional[Iterable[str]]) -> List[str]:
        if not candidate_objects:
            return []

        seen = set()
        candidates = []
        for item in candidate_objects:
            name = str(item).strip()
            if not name or name in seen:
                continue
            seen.add(name)
            candidates.append(name)
        return candidates

    @classmethod
    def candidates_from_preset(cls, preset: str) -> List[str]:
        normalized = str(preset or "").strip().lower()
        if normalized in {"", "none", "off", "false"}:
            return []
        if normalized == "rmbench":
            return list(RMBENCH_OBJECT_CANDIDATES)
        raise ValueError(
            f"Unknown VLM object preset '{preset}'. Supported presets: none, rmbench."
        )

    @staticmethod
    def candidates_from_file(path: str) -> List[str]:
        candidate_path = Path(path).expanduser()
        if not candidate_path.exists():
            raise FileNotFoundError(f"VLM candidate object file not found: {candidate_path}")

        text = candidate_path.read_text(encoding="utf-8")
        if candidate_path.suffix.lower() == ".json":
            data = json.loads(text)
            if isinstance(data, dict):
                for key in ("objects", "candidate_objects", "labels", "classes"):
                    if key in data:
                        data = data[key]
                        break
            if not isinstance(data, list):
                raise ValueError(
                    "VLM candidate object JSON must be a list, or a dict containing "
                    "one of: objects, candidate_objects, labels, classes."
                )
            return [str(item).strip() for item in data if str(item).strip()]

        # Plain text format: one object per line. Lines beginning with '#'
        # are ignored so users can keep small comments in label files.
        candidates = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            candidates.append(line)
        return candidates

    @staticmethod
    def candidates_from_csv(text: str) -> List[str]:
        if not text:
            return []
        # Accept comma-separated values and newline-separated values.
        raw_items = re.split(r"[,\n]", text)
        return [item.strip() for item in raw_items if item.strip()]

    @staticmethod
    def _build_prompt(candidate_objects: List[str]) -> str:
        candidate_block = ""
        if candidate_objects:
            candidate_lines = "\n".join(f"- {name}" for name in candidate_objects)
            candidate_block = f"""The scene can include none, one, or multiple visible objects from this vocabulary:
{candidate_lines}

Use these broad visual names when they match visible objects. Do not invent simulator-specific names such as sapien-block1, sapien-block2, actor IDs, or hidden object names. In this setup, any small colored block-like object should be called "cube".

Important visual distinctions:
- "cube" means a small colored block-like object only. Do not label large rectangular cards, trays, baskets, or supports as cube.
- Include the visible color before "cube" when it is obvious, for example "left red cube" or "right blue cube". Color is allowed as a descriptor; the object type should still be "cube".
- "numbercard" means a flat rectangular numbered card/pad.
- "breadbasket" means a large rectangular tray/basket-like support.
- "red button" and "check_button" are buttons, not cubes.
- Do not output "playingcard" or "playingcards" for this RMBench scene; use "numbercard" or "breadbasket" depending on the visible object.

If multiple instances of the same object type are visible, list each one separately with a simple spatial hint and color when visible, for example "left red cube", "right blue cube", "left breadbasket", "middle breadbasket", "right breadbasket".

"""

        return f"""You see an RGB image from a robot wrist camera.
{candidate_block}Identify every distinct relevant physical object visible in the image.
List each visible object individually. If multiple similar or identical objects appear, list each one as a separate entry.
Prefer simple broad names from the vocabulary over very specific simulator names.
Do not group or merge objects under one description.
Be concise but descriptive.
Do not include background/table unless it is the only relevant visible thing.
Do not include any explanatory text or formatting other than JSON.
Respond only as a valid JSON array of strings, one string per entity.
Example:
["left breadbasket", "middle breadbasket", "right breadbasket", "left red cube", "right blue cube", "red button"]
"""

    def run(self):
        # single-round single-image conversation
        start = time.time()
        payload = {
            "model": self.name,
            "prompt": self.prompt,
            "keep_alive": 0,
        }
        if self.image is not None:
            payload["images"] = [self.image]

        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            stream=True,
        )
        output = ""
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line.decode("utf-8"))
                        output += data.get("response", "")
                    except json.JSONDecodeError:
                        print("Could not decode:", line)
        else:
            print("Request failed with status", response.status_code)
            print(response.text)
        end = time.time()
        print(f"VLM {self.name} Inference time = {end - start}s")
        print(f"VLM Candidate Objects = {self.candidate_objects}")
        print(f"VLM Prompt = {self.prompt}")
        print(f"VLM Response = {output.strip()}")
        return output.strip()

    def use_as_a_llm(self, prompt: str):
        start = time.time()
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": self.name,
                "prompt": prompt,
                "keep_alive": 0,
            },
            stream=True,
        )
        output = ""
        if response.status_code == 200:
            for line in response.iter_lines():
                if line:
                    try:
                        data = json.loads(line.decode("utf-8"))
                        output += data.get("response", "")
                    except json.JSONDecodeError:
                        print("Could not decode:", line)
        else:
            print("Request failed with status", response.status_code)
            print(response.text)
        end = time.time()
        print(f"LLM: {self.name} Inference time = {end - start}s")
        print(f"LLM Prompt = {self.prompt}")
        print(f"LLM Response = {output.strip()}")
        return output.strip()

    def parse_vlm_output(self):
        """
        Parse the JSON-style output from a VLM into a clean list of strings.

        Args:
            text (str): The VLM response, expected to be a JSON array of strings.

        Returns:
            list[str]: A list of trimmed object descriptions.
        """
        text = self.raw_output.strip()

        # Some Ollama models wrap JSON in markdown fences. Keep the parser
        # strict when possible, but recover that common format cleanly.
        fenced = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()

        try:
            # Attempt to parse as JSON
            text_list = json.loads(text)

            # Ensure it's a list of strings
            if isinstance(text_list, list):
                text_list = [
                    str(t).strip()
                    for t in text_list
                    if isinstance(t, (str, int, float))
                ]
                return [t for t in text_list if t]
            else:
                raise ValueError("Parsed JSON is not a list.")

        except json.JSONDecodeError:
            # Fallback: Try to recover if brackets or quotes are missing
            items = re.findall(r'"(.*?)"|\'(.*?)\'', self.raw_output)
            text_list = [a or b for a, b in items]
            return [t.strip() for t in text_list if t.strip()]

    def run_and_parse(self):
        self.raw_output = self.run()
        parsed_output = self.parse_vlm_output()
        print(f"VLM Parsed Output = {parsed_output}")
        return parsed_output
