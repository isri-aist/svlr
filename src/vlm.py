import json
import re
import time
from pathlib import Path
from typing import Iterable, List, Optional

import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
RMBENCH_OBJECTS_FILE = REPO_ROOT / "config" / "rmbench_vlm_objects.txt"
RMBENCH_GUIDANCE_FILE = REPO_ROOT / "config" / "rmbench_vlm_guidance.txt"


class VLM:
    def __init__(
        self,
        vlm_name: str,
        image=None,
        candidate_objects: Optional[Iterable[str]] = None,
        candidate_guidance: str = "",
    ):

        self.name = vlm_name
        self.raw_output = ""
        self.image = image
        self.candidate_objects = self._normalize_candidates(candidate_objects)
        self.candidate_guidance = str(candidate_guidance or "").strip()
        self.prompt = self._build_prompt(self.candidate_objects, self.candidate_guidance)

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
            return cls.candidates_from_file(str(RMBENCH_OBJECTS_FILE))
        raise ValueError(
            f"Unknown VLM object preset '{preset}'. Supported presets: none, rmbench."
        )

    @classmethod
    def guidance_from_preset(cls, preset: str) -> str:
        normalized = str(preset or "").strip().lower()
        if normalized != "rmbench":
            return ""
        if not RMBENCH_GUIDANCE_FILE.exists():
            return ""
        return RMBENCH_GUIDANCE_FILE.read_text(encoding="utf-8").strip()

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
    def _build_prompt(candidate_objects: List[str], candidate_guidance: str = "") -> str:
        candidate_block = ""
        if candidate_objects:
            candidate_lines = "\n".join(f"- {name}" for name in candidate_objects)
            candidate_block = f"""The scene can include none, one, or multiple visible objects from this vocabulary:
{candidate_lines}

Use these broad visual names when they match visible objects. Do not invent simulator-specific names, actor IDs, or hidden object names.

If multiple instances of the same object type are visible, list each one separately with a simple spatial hint and color when visible, for example "left red cube", "right blue cube", "left breadbasket", "middle breadbasket", "right breadbasket".

"""
        if candidate_guidance:
            candidate_block += f"Additional visual naming guidance:\n{candidate_guidance}\n\n"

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
["breadbasket", "red cube", "red button"]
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
