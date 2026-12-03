# app/skills.py
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


@dataclass(frozen=True, slots=True)
class _SkillMeta:
    name: str
    description: str
    path: Path


# Holds only frontmatter metadata and file paths; bodies are loaded lazily on tool call
_registry: dict[str, _SkillMeta] = {}


def _split_frontmatter(text: str) -> tuple[dict[str, str], str]:
    normalized = text.replace("\r\n", "\n").lstrip("\ufeff")
    if not normalized.startswith("---\n"):
        raise ValueError("Missing opening '---' frontmatter delimiter")

    parts = normalized[4:].split("\n---", 1)
    if len(parts) != 2:
        raise ValueError("Missing closing '---' frontmatter delimiter")

    raw_meta, raw_body = parts
    if raw_body and not raw_body.startswith("\n"):
        raise ValueError("Malformed closing '---' frontmatter delimiter")

    meta: dict[str, str] = {}
    for line in raw_meta.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, value = stripped.split(":", 1)
        val = value.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        meta[key.strip().lower()] = val

    return meta, raw_body.strip()


def scan_skills(skills_dir: Path = _SKILLS_DIR) -> None:
    """Scan skills/*/SKILL.md at startup and index only name and description."""
    _registry.clear()
    if not skills_dir.is_dir():
        logger.warning("Skills directory not found: %s", skills_dir)
        return

    for skill_file in sorted(skills_dir.glob("*/SKILL.md")):
        try:
            text = skill_file.read_text(encoding="utf-8")
            meta, _ = _split_frontmatter(text)
            name = meta.get("name", "").strip()
            description = meta.get("description", "").strip()
            if not name or not description:
                raise ValueError("Frontmatter must define both 'name' and 'description'")
            if name in _registry:
                logger.warning("Duplicate skill name %r in %s; skipping", name, skill_file)
                continue
            _registry[name] = _SkillMeta(name=name, description=description, path=skill_file)
        except Exception as exc:
            logger.warning("Failed to load skill metadata from %s: %s", skill_file, exc)

    logger.info("Indexed %d skill(s): %s", len(_registry), ", ".join(_registry) or "none")


def skills_index() -> str:
    """Return compact '- name: description' lines for the system prompt."""
    return "\n".join(
        f"- {skill.name}: {skill.description}" for skill in _registry.values()
    )


def load_skill_text(name: str) -> str:
    """Lazily read and return a skill's body without frontmatter, or list valid names."""
    key = name.strip()
    # Restricts reads to startup-indexed names so tool arguments cannot traverse paths
    skill = _registry.get(key)
    if skill is None:
        valid = ", ".join(_registry) if _registry else "(none)"
        logger.warning("Requested unknown skill %r", name)
        return f"Unknown skill '{name}'. Valid skills: {valid}"

    try:
        text = skill.path.read_text(encoding="utf-8")
        _, body = _split_frontmatter(text)
    except Exception as exc:
        logger.error("Failed to read skill %r from %s: %s", key, skill.path, exc)
        return f"Failed to load skill '{key}'."

    logger.debug("Loaded skill body for %r (%d chars)", key, len(body))
    return body


# Populates the skill index once at module import time
scan_skills()