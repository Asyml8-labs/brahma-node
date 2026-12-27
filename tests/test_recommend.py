# SPDX-License-Identifier: AGPL-3.0-only
"""Tests for the model recommendation API."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from brahma import models_api

TASKS = ('chat', 'coding', 'reasoning', 'summarizing', 'voice', 'vision')


def _preset(key, ram_gb, *tasks):
    return {
        'dir': key,
        'hub': f'acme/{key}',
        'name': key,
        'ram_gb': ram_gb,
        'description': f'{key} is a deterministic test catalog model.',
        'strengths': [f'{key} strength'],
        'weaknesses': [f'{key} weakness'],
        'tasks': list(tasks),
    }


FAKE_PRESETS = {
    'chat-small': _preset('chat-small', 2.0, 'chat', 'summarizing'),
    'code-7b': _preset('code-7b', 8.0, 'coding'),
    'reason-14b': _preset('reason-14b', 12.0, 'reasoning'),
    'summary-3b': _preset('summary-3b', 4.0, 'summarizing', 'chat'),
    'voice-7b': _preset('voice-7b', 8.0, 'voice', 'chat'),
    'vision-7b': _preset('vision-7b', 8.0, 'vision', 'chat'),
    'boundary-17b': _preset('boundary-17b', 17.0, 'reasoning'),
    'too-big-18b': _preset('too-big-18b', 18.0, 'coding'),
    'mesh-40b': _preset('mesh-40b', 40.0, 'reasoning'),
}


def _number(mapping, *names):
    for name in names:
        value = mapping.get(name)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _estimate_marked(mapping):
    for name in ('estimated', 'estimate', 'is_estimate', 'estimates', 'estimated_fields'):
        if name not in mapping:
            continue
        value = mapping[name]
        if value is True:
            return True
        if isinstance(value, str) and 'estimate' in value.lower():
            return True
        if isinstance(value, (dict, list)) and value:
            return True
    return False


def _estimate_notice(payload):
    for name in (
        'estimate_notice', 'estimates_notice', 'notice', 'disclaimer',
        'estimate_note', 'estimates_note', 'estimate', 'estimates',
    ):
        value = payload.get(name)
        if isinstance(value, str) and 'estimate' in value.lower():
            return value
    for value in payload.values():
        if isinstance(value, str) and 'estimate' in value.lower():
            return value
    return None


class TestRecommendBasic:
    """Test basic tier recommendations."""

    def test_recommend_returns_device_task_and_notice(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object(), 'node-b': object(), 'node-c': object()},
            models=None,
        )

        result = models_api.recommend(node)
        assert isinstance(result, dict)
        assert _estimate_notice(result)

        device = result.get('device')
        assert isinstance(device, dict)
        assert device.get('ram_gb') == pytest.approx(20.0)
        assert device.get('cpu_count') == 8
        description = device.get('description')
        assert isinstance(description, str) and description.strip()
        assert any(word in description.lower() for word in ('ram', 'memory', 'cpu', 'core'))
        assert _estimate_marked(device)

        device_nodes = _number(device, 'mesh_nodes', 'node_count', 'nodes', 'mesh_size')
        if device_nodes is None and isinstance(device.get('mesh'), dict):
            device_nodes = _number(device['mesh'], 'mesh_nodes', 'node_count', 'nodes', 'mesh_size')
        assert device_nodes == 3

        recommendations = result.get('recommendations')
        assert isinstance(recommendations, dict)
        assert set(TASKS).issubset(recommendations)
        catalog_ids = set(FAKE_PRESETS)
        for task in TASKS:
            recommendation = recommendations[task]
            assert isinstance(recommendation, dict)
            assert recommendation.get('model_id') in catalog_ids
            assert isinstance(recommendation.get('name'), str) and recommendation['name'].strip()
            assert isinstance(recommendation.get('description'), str) and recommendation['description'].strip()
            assert isinstance(recommendation.get('rationale'), str) and recommendation['rationale'].strip()
            for field in ('strengths', 'weaknesses'):
                values = recommendation.get(field)
                assert isinstance(values, (list, tuple)) and values
                assert all(isinstance(value, str) and value.strip() for value in values)

        assert 'catalog' not in result

    def test_recommend_case_insensitive_tier(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object()},
            models=None,
        )

        basic1 = models_api.recommend(node, tier='basic')
        basic2 = models_api.recommend(node, tier='BASIC')
        basic3 = models_api.recommend(node, tier='BaSiC')
        
        assert basic1 == basic2 == basic3
        assert 'catalog' not in basic1

    def test_recommend_ram_share_boundary(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object()},
            models=None,
        )

        result = models_api.recommend(node, tier='advanced')
        catalog = result.get('catalog', [])
        by_id = {entry['id']: entry for entry in catalog}

        # boundary-17b should fit (17 <= 20 * 0.85 = 17)
        assert by_id['boundary-17b']['fits_now'] is True
        # too-big-18b should not fit (18 > 20 * 0.85 = 17)
        assert by_id['too-big-18b']['fits_now'] is False


class TestRecommendAdvanced:
    """Test advanced tier recommendations."""

    def test_recommend_advanced_catalog_coverage(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object(), 'node-b': object(), 'node-c': object()},
            models=None,
        )

        result = models_api.recommend(node, tier='AdVaNcEd')
        catalog = result.get('catalog')
        assert isinstance(catalog, list)
        assert len(catalog) == len(FAKE_PRESETS)

        keys = [entry.get('key') for entry in catalog]
        ids = [entry.get('id') for entry in catalog]
        assert len(set(keys)) == len(FAKE_PRESETS)
        assert len(set(ids)) == len(FAKE_PRESETS)
        assert set(keys) == set(FAKE_PRESETS.keys())
        assert set(ids) == set(FAKE_PRESETS.keys())

    def test_recommend_advanced_catalog_fields(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object()},
            models=None,
        )

        result = models_api.recommend(node, tier='advanced')
        catalog = result.get('catalog', [])
        by_id = {entry['id']: entry for entry in catalog}

        for model_id, entry in by_id.items():
            preset = FAKE_PRESETS[model_id]
            assert entry.get('key') == model_id
            assert isinstance(entry.get('name'), str) and entry['name'].strip()

            memory = _number(
                entry,
                'estimated_memory_gb', 'memory_gb', 'estimated_ram_gb', 'ram_gb',
            )
            assert memory is not None
            assert memory == pytest.approx(float(preset['ram_gb']))

            tokens_per_second = _number(
                entry,
                'estimated_tokens_per_second', 'tokens_per_second',
                'predicted_tokens_per_second',
            )
            assert tokens_per_second is not None and tokens_per_second >= 0

            fits_now = entry.get('fits_now')
            assert type(fits_now) is bool
            assert fits_now == (memory <= 20.0 * models_api.RAM_SHARE)
            assert _estimate_marked(entry)
            assert (
                entry.get('fits_now_estimated') is True
                or entry.get('fits_now_is_estimate') is True
                or _estimate_marked(entry)
            )

    def test_recommend_advanced_mesh_predictions(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object(), 'node-b': object(), 'node-c': object()},
            models=None,
        )

        result = models_api.recommend(node, tier='advanced')
        catalog = result.get('catalog', [])
        by_id = {entry['id']: entry for entry in catalog}

        for model_id, entry in by_id.items():
            mesh = next(
                (
                    entry[name]
                    for name in ('mesh', 'mesh_predictions', 'mesh_estimate')
                    if isinstance(entry.get(name), dict)
                ),
                None,
            )
            assert isinstance(mesh, dict)
            assert _number(mesh, 'node_count', 'nodes', 'mesh_nodes', 'node_total') == 3

            aggregate_memory = _number(
                mesh,
                'estimated_aggregate_memory_gb', 'aggregate_memory_gb',
                'aggregate_ram_gb', 'estimated_memory_gb', 'memory_gb',
            )
            assert aggregate_memory is not None and aggregate_memory > 0

            aggregate_tokens_per_second = _number(
                mesh,
                'estimated_aggregate_tokens_per_second',
                'aggregate_tokens_per_second',
                'estimated_tokens_per_second',
                'tokens_per_second',
            )
            assert aggregate_tokens_per_second is not None
            assert aggregate_tokens_per_second >= 0

            mesh_fit = mesh.get('fits', mesh.get('fits_now', mesh.get('mesh_fits')))
            assert type(mesh_fit) is bool
            assert _estimate_marked(mesh)

    def test_recommend_advanced_mesh_description(self, monkeypatch, tmp_path):
        from brahma import cli

        monkeypatch.setattr(cli, 'PRESETS', FAKE_PRESETS)
        monkeypatch.setattr(models_api, 'PRESETS', FAKE_PRESETS, raising=False)
        monkeypatch.setattr(models_api, 'ram_gb', lambda: 20.0, raising=False)
        monkeypatch.setattr(models_api, 'cpu_count', lambda: 8, raising=False)
        monkeypatch.setattr(models_api, 'home', lambda: str(tmp_path))
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)

        node = SimpleNamespace(
            spec=SimpleNamespace(source_dir='/models/chat-small', name='chat-small'),
            members={'local': object(), 'node-b': object(), 'node-c': object()},
            models=None,
        )

        result = models_api.recommend(node, tier='advanced')
        advanced_text = json.dumps(result).lower()
        assert 'identical' in advanced_text
        assert 'parallel' in advanced_text
