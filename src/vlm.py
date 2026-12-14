import json
import os
import re
import time
from pathlib import Path
from typing import Iterable, List, Optional

import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
RMBENCH_OBJECTS_FILE = REPO_ROOT / "config" / "rmbench_vlm_objects.txt"
RMBENCH_GUIDANCE_FILE = REPO_ROOT / "config" / "rmbench_vlm_guidance.txt"

SPATIAL_DESCRIPTOR_TOKENS = {
    "left",
    "middle",
    "right",
    "center",
    "centre",
    "top",
    "upper",
    "bottom",
    "lower",
    "front",
    "back",
}

COLOR_DESCRIPTOR_TOKENS = {
    "red",
    "blue",
    "green",
    "yellow",
    "purple",
    "orange",
    "black",
    "white",
    "gray",
    "grey",
    "brown",
    "tan",
    "beige",
    "pink",
    "cyan",
    "magenta",
}

COLORABLE_ALLOWED_LABELS = {"cube", "pad", "mat"}


class VLM:
    def __init__(
        self,
        vlm_name: str,
        image=None,
        candidate_objects: Optional[Iterable[str]] = None,
        candidate_guidance: str = "",
        known_object_names: Optional[Iterable[str]] = None,
    ):

        self.name = vlm_name
        self.raw_output = ""
        self.raw_model_output = ""
        self.image = image
        self.candidate_objects = self._normalize_candidates(candidate_objects)
        self.candidate_guidance = str(candidate_guidance or "").strip()
        self.known_object_names = self._normalize_candidates(known_object_names)
        self.prompt = self._build_prompt(
            self.candidate_objects,
            self.candidate_guidance,
            self.known_object_names,
        )
        self.last_inference_seconds = 0.0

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
            raise FileNotFoundError(
                f"VLM candidate object file not found: {candidate_path}"
            )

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
    def _build_prompt(
        candidate_objects: List[str],
        candidate_guidance: str = "",
        known_object_names: Optional[Iterable[str]] = None,
    ) -> str:
        allowed_labels = ", ".join(candidate_objects)
        allowed_line = (
            f"Allowed labels: {allowed_labels}.\n\n" if allowed_labels else ""
        )
        known_names = VLM._normalize_candidates(known_object_names)
        known_objects_block = ""
        if known_names:
            known_objects_block = (
                "Known object names from earlier observations:\n"
                + "\n".join(f"- {name}" for name in known_names)
                + "\n\n"
            )
        naming_rule = (
            "- Allowed labels only. Use '<color> cube', '<color> pad', or "
            "'<color> mat'; use a plain label only if color unknown."
            if allowed_labels
            else "- Use concise visual object names; add obvious colors when useful."
        )
        temporal_naming_rules = ""
        if known_names:
            temporal_naming_rules = (
                "- Reuse a known object name when a currently visible object is "
                "probably the same object, including harmless material or color "
                "wording changes.\n"
                "- Known names are naming hints, not a list of currently visible "
                "objects. Never output an absent, hidden, or fully occluded object.\n"
                "- Use a new name only for a genuinely new visible object or when "
                "no known name matches.\n"
            )
        guidance_block = f"{candidate_guidance}\n" if candidate_guidance else ""
        return f"""Robot vision parser: list visible tabletop objects.

{allowed_line}{known_objects_block}{guidance_block}Rules:
{naming_rule}
{temporal_naming_rules}- One string per instance; repeat duplicates. Include supports/containers too; do not stop after small objects.
- Return one JSON object with key "objects" only; its value is the list of names.
- Example format only: {{"objects":["green pad","yellow cube","mouse"]}}.
- Count every distinct flat support and every distinct small solid colored square or rotated diamond overlapping/resting in one; neither hides the other.
- For exactly 2 same-class instances prefix left/right; exactly 3 prefix left/middle/right; for more than 3 repeat the plain name.
- Preserve printed digits. Ignore background/table/robot/hidden. Reply with only the JSON object.
"""

    @staticmethod
    def _normalize_label_for_match(name: str) -> str:
        text = str(name or "").lower().replace("_", " ")
        text = re.sub(r"[^a-z0-9 ]+", " ", text)
        return re.sub(r"\s+", " ", text).strip()

    def _canonicalize_to_allowed_label(self, name: str) -> str:
        if not self.candidate_objects:
            return name

        norm_name = self._normalize_label_for_match(name)
        if not norm_name:
            return name

        allowed = [
            (self._normalize_label_for_match(label), label)
            for label in self.candidate_objects
        ]
        allowed = [(norm, label) for norm, label in allowed if norm]
        exact = {norm: label for norm, label in allowed}
        if norm_name in exact:
            return exact[norm_name]

        colorable = {
            self._normalize_label_for_match(label) for label in COLORABLE_ALLOWED_LABELS
        }
        for allowed_norm, allowed_label in sorted(
            allowed, key=lambda item: len(item[0]), reverse=True
        ):
            if allowed_norm in colorable:
                continue
            if not norm_name.endswith(f" {allowed_norm}"):
                continue
            prefix = norm_name[: -len(allowed_norm)].strip()
            if prefix and all(
                token in COLOR_DESCRIPTOR_TOKENS for token in prefix.split()
            ):
                return allowed_label
        return name

    @staticmethod
    def _remove_spatial_descriptors(name: str) -> str:
        tokens = re.split(r"\s+", str(name or "").strip())
        kept = [
            token
            for token in tokens
            if token.strip().lower().strip(".,:;()[]{}")
            not in SPATIAL_DESCRIPTOR_TOKENS
        ]
        cleaned = " ".join(kept).strip()
        return cleaned or str(name or "").strip()

    def _sanitize_parsed_items(self, items: Iterable[str]) -> List[str]:
        cleaned = []
        for item in items:
            # Preserve observable ordering for instance association. The
            # reference parser removes these words from GroundingDINO prompts
            # while retaining them as spatial constraints and executable names.
            name = str(item).strip()
            name = self._canonicalize_to_allowed_label(name)
            if name:
                cleaned.append(name)
        return cleaned

    def run(self):
        """Run one structured visual inventory request without response fusion."""
        start = time.perf_counter()
        ollama_base_url = os.environ.get(
            "SVLR_OLLAMA_URL", "http://127.0.0.1:11434"
        ).rstrip("/")
        schema = {
            "type": "object",
            "properties": {"objects": {"type": "array", "items": {"type": "string"}}},
            "required": ["objects"],
            "additionalProperties": False,
        }
        payload = {
            "model": self.name,
            "prompt": self.prompt,
            "stream": False,
            "keep_alive": 0,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0.0,
                "seed": 0,
                "num_ctx": 8192,
                "num_predict": 256,
            },
        }
        if self.image is not None:
            payload["images"] = (
                list(self.image)
                if isinstance(self.image, (list, tuple))
                else [self.image]
            )

        try:
            response = requests.post(
                f"{ollama_base_url}/api/generate",
                json=payload,
                stream=False,
                timeout=(10.0, 75.0),
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"VLM HTTP {response.status_code}: {response.text[:500]}"
                )
            data = response.json()
            output = str(data.get("response") or data.get("thinking") or "").strip()
        except (requests.RequestException, RuntimeError, ValueError) as exc:
            self.last_inference_seconds = time.perf_counter() - start
            raise RuntimeError(f"VLM request failed: {exc}") from exc

        self.last_inference_seconds = time.perf_counter() - start
        print(f"VLM {self.name} Inference time = {self.last_inference_seconds}s")
        print(f"VLM Candidate Objects = {self.candidate_objects}")
        print(f"VLM Known Object Names = {self.known_object_names}")
        print(f"VLM Prompt = {self.prompt}")
        print(f"VLM Response = {output}")
        return output

    def use_as_a_llm(self, prompt: str):
        start = time.time()
        ollama_base_url = os.environ.get(
            "SVLR_OLLAMA_URL", "http://127.0.0.1:11434"
        ).rstrip("/")
        response = requests.post(
            f"{ollama_base_url}/api/generate",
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
        """Parse the single schema-constrained VLM response strictly."""
        try:
            data = json.loads(self.raw_output)
        except json.JSONDecodeError as exc:
            raise ValueError(f"VLM response is not valid JSON: {exc}") from exc
        if not isinstance(data, dict) or set(data) != {"objects"}:
            raise ValueError("VLM response must be one object with only key 'objects'")
        objects = data["objects"]
        if not isinstance(objects, list) or not all(
            isinstance(item, str) for item in objects
        ):
            raise ValueError("VLM 'objects' must be a list of strings")
        return self._sanitize_parsed_items(
            item.strip() for item in objects if item.strip()
        )

    def run_and_parse(self):
        self.raw_output = self.run()
        self.raw_model_output = self.raw_output
        parsed_output = self.parse_vlm_output()
        print(f"VLM Parsed Output = {parsed_output}")
        return parsed_output
