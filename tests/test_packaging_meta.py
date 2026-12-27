# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for brahma.packaging_meta."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

try:
    import tomllib
except ImportError:
    tomllib = None

from brahma import packaging_meta


class TestLoadMetadata:
    def test_loads_default_metadata(self):
        """load_metadata loads the repository's packaging/metadata.toml."""
        metadata = packaging_meta.load_metadata()
        assert metadata["display-name"] == "Mybrahma"
        assert metadata["publisher"] == "Asyml8 Labs"
        assert metadata["categories"] == ["developer-tools", "education", "artificial-intelligence"]

    def test_loads_explicit_path(self):
        """load_metadata accepts an explicit path."""
        fixture = Path(__file__).parent / "fixtures" / "metadata.toml"
        metadata = packaging_meta.load_metadata(fixture)
        assert metadata["display-name"] == "Test App"


class TestValidateMetadata:
    def test_validates_required_fields(self):
        """validate_metadata raises on missing required fields."""
        minimal = {"display-name": "Test", "publisher": "Org"}
        with pytest.raises(packaging_meta.MetadataValidationError) as exc_info:
            packaging_meta.validate_metadata(minimal)
        err = exc_info.value
        assert "packaging/metadata.toml" in str(err)
        assert "short-description" in str(err)
        assert "long-description" in str(err)

    def test_validates_categories_is_list(self):
        """validate_metadata raises when categories is not a list."""
        payload = {
            "display-name": "Test",
            "publisher": "Org",
            "short-description": "Short",
            "long-description": "Long",
            "categories": "not-a-list",
        }
        with pytest.raises(packaging_meta.MetadataValidationError) as exc_info:
            packaging_meta.validate_metadata(payload)
        assert "categories" in str(exc_info.value)


def test_load_valid_metadata():
    """load_metadata loads the repository's packaging/metadata.toml."""
    metadata = packaging_meta.load_metadata()
    assert metadata["display-name"] == "Mybrahma"
    assert metadata["publisher"] == "Asyml8 Labs"
    assert metadata["short-description"] == "Mybrahma: run open-weight AI models on your own devices, no GPU needed."
    assert metadata["long-description"] == "Mybrahma is an open-source AI mesh that runs open-weight Mixture-of-Experts models across laptops, mini PCs, phones and cloud CPUs with no GPU. It brings AI to your hardware, not the other way around."
    assert metadata["homepage"] == "https://mybrahma.com/"
    assert metadata["support-url"] == "https://mybrahma.com/support"
    assert metadata["license"] == "LicenseRef-proprietary"
    assert metadata["categories"] == ["developer-tools", "education", "artificial-intelligence"]


def test_schema_fails_when_required_field_missing():
    """validate_metadata raises MetadataValidationError when a required field is missing."""
    minimal = {
        "display-name": "Test",
        "publisher": "Org",
        "short-description": "Short",
        "long-description": "Long",
        "categories": ["test"],
        # missing license
    }
    with pytest.raises(packaging_meta.MetadataValidationError) as exc_info:
        packaging_meta.validate_metadata(minimal)
    assert "license" in str(exc_info.value)


def test_metainfo_xml_generated_from_metadata():
    """generate_appstream_xml produces valid AppStream XML from metadata."""
    metadata = {
        "display-name": "Mybrahma",
        "publisher": "Asyml8 Labs",
        "short-description": "Short desc",
        "long-description": "Long desc",
        "categories": ["developer-tools"],
        "homepage": "https://mybrahma.com/",
        "support-url": "https://mybrahma.com/support",
        "license": "LicenseRef-proprietary",
        "macos": "com.asyml8.mybrahma",
    }
    xml_bytes = packaging_meta.generate_appstream_xml(metadata)
    root = ET.fromstring(xml_bytes)
    assert root.tag == "component"
    assert root.get("type") == "desktop-application"

    name_elem = root.find("name")
    assert name_elem is not None
    assert name_elem.text == "Mybrahma"

    summary_elem = root.find("summary")
    assert summary_elem is not None
    assert summary_elem.text == "Short desc"

    description_elem = root.find("description")
    assert description_elem is not None
    desc_p = description_elem.find("p")
    assert desc_p is not None
    assert desc_p.text == "Long desc"

    developer_elem = root.find("developer")
    assert developer_elem is not None
    developer_name = developer_elem.find("name")
    assert developer_name is not None
    assert developer_name.text == "Asyml8 Labs"

    category_elems = root.findall("category")
    assert len(category_elems) == 1
    assert category_elems[0].text == "developer-tools"

    url_homepage = root.find("url[@type='homepage']")
    assert url_homepage is not None
    assert url_homepage.text == "https://mybrahma.com/"

    url_support = root.find("url[@type='support']")
    assert url_support is not None
    assert url_support.text == "https://mybrahma.com/support"

    license_elem = root.find("license")
    assert license_elem is not None
    assert license_elem.text == "LicenseRef-proprietary"


class TestGenerateAppstreamXml:
    def test_emits_valid_xml(self):
        """generate_appstream_xml produces valid XML."""
        metadata = {
            "display-name": "Mybrahma",
            "publisher": "Asyml8 Labs",
            "short-description": "Short desc",
            "long-description": "Long desc",
            "categories": ["developer-tools"],
            "homepage": "https://mybrahma.com/",
            "support-url": "https://mybrahma.com/support",
            "license": "LicenseRef-proprietary",
            "macos": "com.asyml8.mybrahma",
            "apple-bundle-id": "com.asyml8.mybrahma",
        }
        xml_bytes = packaging_meta.generate_appstream_xml(metadata)
        root = ET.fromstring(xml_bytes)
        assert root.tag == "component"
        assert root.get("type") == "desktop-application"

    def test_escapes_special_characters(self):
        """generate_appstream_xml escapes special characters in text."""
        metadata = {
            "display-name": "Mybrahma & Co",
            "publisher": "Asyml8 Labs",
            "short-description": "Short & long <desc>",
            "long-description": "Long & <desc>",
            "categories": ["developer-tools"],
            "homepage": "https://mybrahma.com/",
            "support-url": "https://mybrahma.com/support",
            "license": "LicenseRef-proprietary",
            "macos": "com.asyml8.mybrahma",
            "apple-bundle-id": "com.asyml8.mybrahma",
        }
        xml_bytes = packaging_meta.generate_appstream_xml(metadata)
        root = ET.fromstring(xml_bytes)
        name_elem = root.find("name")
        assert name_elem is not None
        assert name_elem.text == "Mybrahma & Co"
        summary_elem = root.find("summary")
        assert summary_elem is not None
        assert summary_elem.text == "Short & long <desc>"

    def test_missing_required_field_raises(self):
        """generate_appstream_xml raises when required fields are missing."""
        incomplete = {
            "display-name": "Test",
            "publisher": "Org",
            # missing short-description, long-description, categories
        }
        with pytest.raises(packaging_meta.MetadataValidationError):
            packaging_meta.generate_appstream_xml(incomplete)
