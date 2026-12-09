# Copyright 2025-present DatusAI, Inc.
# Licensed under the Apache License, Version 2.0.
# See http://www.apache.org/licenses/LICENSE-2.0 for details.

"""
Skill registry for discovering and managing skills from the filesystem.

Scans configured directories for SKILL.md files, parses their frontmatter,
and provides lazy loading of skill content.
"""

import fnmatch
import logging
import os
import re
import threading
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Dict, List, Optional

import yaml

from datus.tools.skill_tools.skill_config import SkillConfig, SkillMetadata

if TYPE_CHECKING:
    from datus.configuration.agent_config import AgentConfig

logger = logging.getLogger(__name__)

# Regex to extract YAML frontmatter from SKILL.md
FRONTMATTER_PATTERN = re.compile(r"^---\s*\n(.*?)\n---\s*\n", re.DOTALL)
MARKETPLACE_LOCK = ".datus-marketplace.lock"
MARKETPLACE_RECEIPT = ".datus-marketplace"
MARKETPLACE_TRANSACTION_PREFIX = ".datus-marketplace-txn-"


def marketplace_transaction(directory: Path):
    """Stage on the same writable filesystem as the install, hidden from skill discovery."""
    return TemporaryDirectory(prefix=MARKETPLACE_TRANSACTION_PREFIX, dir=directory)


def _skill_files(root: Path):
    if any(part.startswith(MARKETPLACE_TRANSACTION_PREFIX) for part in root.parts):
        return
    for parent, directories, files in root.walk():
        directories[:] = [name for name in directories if not name.startswith(MARKETPLACE_TRANSACTION_PREFIX)]
        for name in fnmatch.filter(files, "SKILL.md"):
            yield parent / name


@contextmanager
def marketplace_write_lock(directory: Path):
    """Serialize managed installs and removes across CLI processes."""
    lock_path = directory / MARKETPLACE_LOCK
    if os.name == "nt":
        from datus.storage.semantic_model.artifact_file import windows_file_lock

        with windows_file_lock(lock_path):
            yield
    else:
        import fcntl

        with lock_path.open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield


@contextmanager
def marketplace_scan_lock(lock_path: Path):
    """Read a managed directory under its writer's persistent sidecar lock."""
    with lock_path.open("rb") as lock:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_RLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
        yield


class SkillRegistry:
    """Registry for discovering and managing skills.

    Scans configured directories for SKILL.md files at startup,
    parses their YAML frontmatter for metadata, and provides
    lazy loading of full skill content.

    Features:
    - Thread-safe skill discovery and access
    - Duplicate skill name detection with warnings
    - Lazy content loading (metadata at startup, content on demand)
    - Support for multiple skill directories

    Example usage:
        registry = SkillRegistry(config)
        registry.scan_directories()

        # List all available skills
        skills = registry.list_skills()

        # Get specific skill metadata
        skill = registry.get_skill("sql-optimization")

        # Load full content when needed
        content = registry.load_skill_content("sql-optimization")
    """

    def __init__(
        self,
        config: Optional[SkillConfig] = None,
        directories: Optional[List[str]] = None,
        agent_config: Optional["AgentConfig"] = None,
    ):
        """Initialize the skill registry.

        Args:
            config: SkillConfig with directories and settings
            directories: Override directories (for testing)
            agent_config: Optional request-scoped AgentConfig used to build
                defaults without consulting CWD/project configuration.
        """
        self.config = config or SkillConfig.from_dict({}, agent_config=agent_config)
        if directories is None:
            self._directories = self.config.discovery_directories()
        else:
            self._directories = list(directories or self.config.directories)
        self._skills: Dict[str, SkillMetadata] = {}
        self._scanned = False
        self._changed_names: set[str] = set()
        self._lock = threading.Lock()

    def scan_directories(self) -> None:
        """Scan all configured directories for SKILL.md files.

        Discovers skills by finding SKILL.md files, parsing their
        YAML frontmatter, and storing metadata. Warns on duplicate
        skill names if configured.

        Thread-safe - uses lock to prevent concurrent scanning.
        """
        directory = Path(self.config.install_dir).expanduser().resolve()
        lock_path = directory / MARKETPLACE_LOCK
        with self._lock:
            if self._scanned and not self._changed_names:
                return
            if not lock_path.exists():
                # Discovery also works on read-only roots. If the first writer
                # creates its persistent lock during this scan, discard the
                # snapshot and repeat under that lock.
                skills = self._discover()
                if not lock_path.exists():
                    self._publish_discovery(skills)
                    return

        # Installation and removal both take the filesystem lock before the
        # registry lock. Readers must acquire them in the same order.
        with marketplace_scan_lock(lock_path), self._lock:
            if not self._scanned or self._changed_names:
                self._publish_discovery(self._discover())

    def _publish_discovery(self, discovered: Dict[str, SkillMetadata]) -> None:
        if self._scanned:
            # Re-evaluate just the changed names, preserving unrelated entries
            # explicitly registered or forgotten in this registry.
            for name in self._changed_names:
                if name in discovered:
                    self._skills[name] = discovered[name]
                else:
                    self._skills.pop(name, None)
        else:
            self._skills.update(discovered)
        self._changed_names.clear()
        self._scanned = True

    @contextmanager
    def _current_skills(self):
        while True:
            with self._lock:
                if self._scanned and not self._changed_names:
                    yield self._skills
                    return
            self.scan_directories()

    def _discover(self) -> Dict[str, SkillMetadata]:
        skills: Dict[str, SkillMetadata] = {}
        seen_names: Dict[str, Path] = {}
        seen_directories: set[Path] = set()
        seen_skill_files: set[Path] = set()
        total_found = 0

        for directory in self._directories:
            dir_path = Path(directory).expanduser().resolve()
            if dir_path in seen_directories:
                logger.debug(f"Skipping duplicate skills directory: {dir_path}")
                continue
            seen_directories.add(dir_path)

            if not dir_path.exists():
                logger.debug(f"Skills directory not found: {dir_path}")
                continue

            if not dir_path.is_dir():
                logger.warning(f"Skills path is not a directory: {dir_path}")
                continue

            logger.debug(f"Scanning skills directory: {dir_path}")

            # Find all SKILL.md files (case-insensitive)
            for skill_file in _skill_files(dir_path):
                try:
                    if skill_file.is_symlink():
                        skill_file = skill_file.resolve()
                        if any(p.startswith(MARKETPLACE_TRANSACTION_PREFIX) for p in skill_file.parts):
                            continue
                    if skill_file in seen_skill_files:
                        logger.debug(f"Skipping duplicate skill file: {skill_file}")
                        continue
                    seen_skill_files.add(skill_file)

                    metadata = self._parse_skill_file(skill_file)
                    if metadata:
                        total_found += 1

                        # Check for duplicates
                        if metadata.name in seen_names:
                            existing_path = seen_names[metadata.name]
                            if skill_file.parent == existing_path:
                                logger.debug(
                                    f"Skipping duplicate skill name '{metadata.name}' from same path: "
                                    f"{skill_file.parent}"
                                )
                                continue
                            if self.config.warn_duplicates:
                                logger.warning(
                                    f"Duplicate skill name '{metadata.name}': "
                                    f"found at {skill_file.parent}, "
                                    f"already exists at {existing_path}"
                                )
                            continue

                        seen_names[metadata.name] = skill_file.parent
                        skills[metadata.name] = metadata
                        logger.debug(f"Discovered skill: {metadata.name} at {skill_file.parent}")

                except Exception as e:
                    logger.error(f"Failed to parse skill file {skill_file}: {e}")

        logger.info(f"Skill registry: discovered {len(skills)} skills from {total_found} SKILL.md files")
        return skills

    def _parse_skill_file(self, path: Path) -> Optional[SkillMetadata]:
        """Parse a SKILL.md file and extract metadata from frontmatter.

        Args:
            path: Path to the SKILL.md file

        Returns:
            SkillMetadata if successfully parsed, None otherwise
        """
        try:
            with path.open(encoding="utf-8") as stream:
                file_stat = os.fstat(stream.fileno())
                content = stream.read()

            # Extract YAML frontmatter
            match = FRONTMATTER_PATTERN.match(content)
            if not match:
                logger.warning(f"No valid frontmatter found in {path}")
                return None

            frontmatter_text = match.group(1)
            frontmatter = yaml.safe_load(frontmatter_text)

            if not frontmatter:
                logger.warning(f"Empty frontmatter in {path}")
                return None

            # Create metadata from frontmatter
            metadata = SkillMetadata.from_frontmatter(frontmatter, path.parent)
            metadata._file_identity = (file_stat.st_dev, file_stat.st_ino)
            if (
                self._managed_location(metadata)
                and not path.parent.is_symlink()
                and (path.parent / MARKETPLACE_RECEIPT).is_file()
            ):
                metadata.source = "marketplace"
            return metadata

        except yaml.YAMLError as e:
            logger.error(f"Invalid YAML in {path}: {e}")
            return None
        except ValueError as e:
            logger.error(f"Invalid skill metadata in {path}: {e}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error parsing {path}: {e}")
            return None

    def get_skill(self, name: str) -> Optional[SkillMetadata]:
        """Get skill metadata by name.

        Thread-safe - locks during access to prevent concurrent modification.

        Args:
            name: Skill name (from frontmatter)

        Returns:
            SkillMetadata if found, None otherwise
        """
        with self._current_skills() as skills:
            return skills.get(name)

    def list_skills(self) -> List[SkillMetadata]:
        """List all discovered skills.

        Thread-safe - returns a snapshot of skills list.

        Returns:
            List of SkillMetadata for all skills
        """
        with self._current_skills() as skills:
            return list(skills.values())

    def load_skill_content(self, name: str) -> Optional[str]:
        """Load full SKILL.md content for a skill.

        Lazy loads the content on first request and caches it.

        Args:
            name: Skill name

        Returns:
            Full SKILL.md content if found, None otherwise
        """
        skill = self.get_skill(name)
        if not skill:
            logger.warning(f"Skill not found: {name}")
            return None

        # Entrypoints are small and loaded lazily. Read current bytes so a
        # same-named skill update invalidates the system-prompt snapshot.
        skill_file = skill.location / "SKILL.md"
        try:
            content = skill_file.read_text(encoding="utf-8")
            skill.content = content
            logger.debug(f"Loaded content for skill: {name}")
            return content
        except Exception as e:
            logger.error(f"Failed to load content for skill {name}: {e}")
            return None

    def refresh(self) -> None:
        """Re-scan directories for skills.

        Clears cached skills and re-scans all directories.
        Useful when skills are added/removed at runtime.
        """
        with self._lock:
            self._skills.clear()
            self._scanned = False

        self.scan_directories()
        logger.info(f"Skill registry refreshed: {len(self._skills)} skills")

    def skill_exists(self, name: str) -> bool:
        """Check if a skill exists.

        Thread-safe - locks during access.

        Args:
            name: Skill name

        Returns:
            True if skill exists
        """
        return self.get_skill(name) is not None

    def get_skills_by_tag(self, tag: str) -> List[SkillMetadata]:
        """Get all skills with a specific tag.

        Thread-safe - returns a snapshot of filtered skills.

        Args:
            tag: Tag to filter by

        Returns:
            List of skills with the given tag
        """
        return [skill for skill in self.list_skills() if tag in skill.tags]

    def get_validators(self, node_name: str, node_class: Optional[str] = None) -> List[SkillMetadata]:
        """Return validator skills active for a given node.

        Only skills with ``kind='validator'``, ``severity != 'off'``, and whose
        ``allowed_agents`` (if any) include ``node_name`` / ``node_class`` are
        returned. Per-target filtering (``skill.targets`` vs the active
        deliverable) happens later in :class:`ValidationHook` — this accessor
        does the coarse skill-level filtering.

        Args:
            node_name: Agent node alias
            node_class: Canonical class name for the node (e.g. gen_table);
                matched against allowed_agents alongside node_name

        Returns:
            Ordered list of SkillMetadata matching the filter
        """
        skills = self.list_skills()

        result: List[SkillMetadata] = []
        for skill in skills:
            if skill.kind != "validator":
                continue
            if skill.severity == "off":
                continue
            if not skill.is_allowed_for(node_name, node_class):
                continue
            result.append(skill)
        return result

    def get_skill_count(self) -> int:
        """Get total number of discovered skills.

        Thread-safe - locks during access.

        Returns:
            Number of skills in registry
        """
        with self._current_skills() as skills:
            return len(skills)

    def _managed_location(self, skill: SkillMetadata) -> bool:
        directory = Path(self.config.install_dir).expanduser().resolve()
        return skill.location.parent == directory and skill.location.name == skill.name

    def install_skill(self, name: str, skill_dir: Path) -> Optional[SkillMetadata]:
        """Register a marketplace-installed skill.

        Parses the SKILL.md in the given directory and adds it to the registry
        with source='marketplace'.

        Args:
            name: Skill name (used as key)
            skill_dir: Path to extracted skill directory

        Returns:
            SkillMetadata if successful, None otherwise
        """
        skill_file = Path(skill_dir) / "SKILL.md"
        if not skill_file.exists():
            logger.error(f"SKILL.md not found in {skill_dir}")
            return None

        metadata = self._parse_skill_file(skill_file)
        if not metadata:
            return None

        if name and metadata.name != name:
            logger.error(f"Marketplace skill name mismatch: requested '{name}' but SKILL.md declares '{metadata.name}'")
            return None

        if self._managed_location(metadata):
            if skill_dir.is_symlink():
                logger.warning("Refusing to register a linked marketplace directory: %s", skill_dir)
                return None
            (skill_dir / MARKETPLACE_RECEIPT).touch()
        metadata.source = "marketplace"
        with self._lock:
            self._skills[metadata.name] = metadata
            if self._managed_location(metadata) and any(
                skill_dir.resolve().is_relative_to(Path(root).expanduser().resolve()) for root in self._directories
            ):
                self._changed_names.add(metadata.name)
            logger.info(f"Installed marketplace skill: {metadata.name} at {skill_dir}")
        return metadata

    def remove_skill(self, name: str, *, delete_local_files: bool = False) -> bool:
        """Forget a skill, detaching its files for managed installs or confirmed local deletions."""
        skill = self.get_skill(name)
        if skill is None:
            return False
        managed = skill.source == "marketplace"
        remove_files = self._managed_location(skill) if managed else delete_local_files
        if remove_files:
            path = skill.location
            try:
                with marketplace_write_lock(path.parent):
                    try:
                        path.lstat()
                    except FileNotFoundError:
                        with self._lock:
                            if self._skills.get(name) is not skill:
                                return False
                            del self._skills[name]
                            self._changed_names.add(name)
                        return True
                    file_stat = (path / "SKILL.md").stat()
                    if (
                        path.is_symlink()
                        or skill._file_identity != (file_stat.st_dev, file_stat.st_ino)
                        or (path / MARKETPLACE_RECEIPT).is_file() != managed
                    ):
                        logger.warning("Skill changed since discovery; leaving %s untouched", path)
                        return False
                    with marketplace_transaction(path.parent) as trash:
                        path.rename(Path(trash) / "removed")
                    with self._lock:
                        self._skills.pop(name, None)
                        self._changed_names.add(name)
            except OSError as exc:
                logger.error("Could not remove skill %s: %s", name, exc)
                return False
        else:
            with self._lock:
                self._skills.pop(name, None)
        logger.info(f"Removed skill from registry: {name}")
        return True
