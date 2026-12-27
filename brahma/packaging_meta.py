# SPDX-License-Identifier: AGPL-3.0-only
"""Packaging metadata loader and AppStream XML generator."""

import tomllib
from pathlib import Path
from xml.etree import ElementTree as ET

from typing import Any, Dict, List, Optional

DEFAULT_METADATA_PATH = Path(__file__).parent.parent / "packaging" / "metadata.toml"

REQUIRED_FIELDS = [
    "display-name",
    "publisher",
    "short-description",
    "long-description",
    "categories",
    "license",
]


class MetadataValidationError(ValueError):
    """Raised when metadata validation fails."""


def load_metadata(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load metadata from a TOML file.

    Args:
        path: Path to the metadata file. Defaults to packaging/metadata.toml.

    Returns:
        Parsed metadata as a dictionary.
    """
    if path is None:
        path = DEFAULT_METADATA_PATH

    with open(path, "rb") as f:
        return tomllib.load(f)


def validate_metadata(metadata: Dict[str, Any], filename: str = "packaging/metadata.toml") -> None:
    """Validate metadata against a schema.

    Args:
        metadata: The metadata dictionary to validate.
        filename: The filename to include in error messages.

    Raises:
        MetadataValidationError: If validation fails.
    """
    errors: List[str] = []

    # Check required fields
    for field in REQUIRED_FIELDS:
        if field not in metadata:
            errors.append(f"Missing required field: {field}")
        elif field == "categories" and not isinstance(metadata[field], list):
            errors.append(f"Field '{field}' must be a list, got {type(metadata[field]).__name__}")

    if errors:
        error_msg = f"Validation failed for {filename}:\n"
        error_msg += "\n".join(f"  - {e}" for e in errors)
        raise MetadataValidationError(error_msg)


def generate_appstream_xml(metadata: Dict[str, Any]) -> bytes:
    """Generate AppStream XML from metadata.

    Args:
        metadata: The metadata dictionary.

    Returns:
        AppStream XML as bytes.

    Raises:
        MetadataValidationError: If metadata validation fails.
    """
    validate_metadata(metadata)

    root = ET.Element("component")
    root.set("type", "desktop-application")

    # id
    app_id = ET.SubElement(root, "id")
    app_id.text = metadata.get("macos", metadata.get("desktop", "com.asyml8.mybrahma"))

    # name
    name = ET.SubElement(root, "name")
    name.text = metadata["display-name"]

    # summary
    summary = ET.SubElement(root, "summary")
    summary.text = metadata["short-description"]

    # description
    description = ET.SubElement(root, "description")
    desc_para = ET.SubElement(description, "p")
    desc_para.text = metadata["long-description"]

    # developer
    developer = ET.SubElement(root, "developer")
    developer_name = ET.SubElement(developer, "name")
    developer_name.text = metadata["publisher"]

    # categories
    for category in metadata["categories"]:
        cat_elem = ET.SubElement(root, "category")
        cat_elem.text = category

    # urls
    if "homepage" in metadata:
        url_homepage = ET.SubElement(root, "url")
        url_homepage.set("type", "homepage")
        url_homepage.text = metadata["homepage"]

    if "support-url" in metadata:
        url_support = ET.SubElement(root, "url")
        url_support.set("type", "support")
        url_support.text = metadata["support-url"]

    # license
    license_elem = ET.SubElement(root, "license")
    license_elem.text = metadata.get("license", "LicenseRef-proprietary")

    # Convert to bytes with proper encoding
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)
