"""Configure, train, and evaluate agents.

Every function returns Python objects. Rust failures raise ``OniroError``.
"""

from __future__ import annotations

from collections.abc import Mapping as _Mapping
from typing import Literal as _Literal
from typing import Optional as _Optional

from ._oniro import (
    OniroError,
    __version__,
    algos,
    can_run,
    default_config_toml,
    envs,
    evaluate,
    schemas,
    train,
)

__all__ = [
    "__version__",
    "OniroError",
    "default_config_toml",
    "algos",
    "envs",
    "schemas",
    "can_run",
    "train",
    "evaluate",
    "config_model",
    "config",
    "family_section",
]


def family_section(family: str, space: _Optional[str] = None) -> str:
    """Return a config section, preferring discrete when ``space`` is omitted.

    Exact section names need no ``space``; invalid spaces raise ``ValueError`` and missing matches
    raise ``KeyError``.
    """
    if space not in (None, "discrete", "continuous"):
        raise ValueError(
            f"space must be 'discrete', 'continuous', or None; got {space!r}"
        )

    secs = schemas()
    algo = next((item for item in algos() if item["name"] == family), None)
    if algo is not None:
        by_space = {
            item["action_kind"]: item["section"]
            for item in algo["config_sections_by_space"]
        }
        if space is not None:
            section = by_space.get(space)
            if section is None:
                raise KeyError(
                    f"family={family!r} has no dedicated config section for space={space!r}"
                )
            return section
        for preferred in ("discrete", "continuous"):
            if preferred in by_space:
                return by_space[preferred]
        raise KeyError(f"family={family!r} has no dedicated config section")

    if space is None and family in secs:
        return family
    raise KeyError(
        f"no config section for family={family!r} (space={space!r}); known sections: {sorted(secs)}"
    )


_JSON_TO_PY = {"integer": int, "number": float, "boolean": bool, "string": str}


def _model_from_schema(name: str, schema: dict):
    """Build a Pydantic v2 model from a section schema, including nested objects."""
    from pydantic import ConfigDict, Field, create_model

    fields = {}
    for prop_name, prop in schema.get("properties", {}).items():
        t = prop["type"]
        tname = t if isinstance(t, str) else t[0]
        if tname == "object" and "properties" in prop:
            sub = _model_from_schema(f"{name}_{prop_name}", prop)
            fields[prop_name] = (
                sub,
                Field(default_factory=sub, description=prop.get("description", "")),
            )
            continue
        base = _JSON_TO_PY.get(tname, float)
        enum_values = prop.get("enum")
        if enum_values:
            pytype = _Literal.__getitem__(tuple(enum_values))
        else:
            pytype = base if isinstance(t, str) else _Optional[base]
        kw = {}
        if "minimum" in prop:
            kw["ge"] = prop["minimum"]
        if "maximum" in prop:
            kw["le"] = prop["maximum"]
        if "exclusiveMinimum" in prop:
            kw["gt"] = prop["exclusiveMinimum"]
        if "exclusiveMaximum" in prop:
            kw["lt"] = prop["exclusiveMaximum"]
        fields[prop_name] = (
            pytype,
            Field(prop.get("default"), description=prop.get("description", ""), **kw),
        )
    # Reject unknown fields before serialization can hide a typo from the Rust loader.
    return create_model(
        name,
        __config__=ConfigDict(extra="forbid", strict=True, validate_default=True),
        **fields,
    )


def config_model(
    family: str, space: _Optional[str] = None, *, include_world_model: bool = True
):
    """Build a strict Pydantic v2 model from a family or section schema.

    ``space`` selects the action-space section. The model includes schema types, defaults, enums,
    and bounds. Dreamer includes ``[world_model]`` unless ``include_world_model=False``.
    """
    secs = schemas()
    name = family_section(family, space)
    model = _model_from_schema(name, secs[name])
    if name == "dreamer" and include_world_model and "world_model" in secs:
        from pydantic import ConfigDict, Field, create_model

        wm = _model_from_schema("world_model", secs["world_model"])
        # create_model does not inherit config from copied fields. Keep the nested Dreamer model strict.
        base_fields = {n: (f.annotation, f) for n, f in model.model_fields.items()}
        base_fields["world_model"] = (
            wm,
            Field(
                default_factory=wm,
                description="World-model + RSSM internals ([world_model]).",
            ),
        )
        model = create_model(
            "dreamer",
            __config__=ConfigDict(extra="forbid", strict=True, validate_default=True),
            **base_fields,
        )
    return model


def _as_table(name: str, value) -> dict:
    if isinstance(value, type):
        raise TypeError(
            f"[{name}] got the model CLASS {value.__name__}; pass an instance "
            f"(e.g. {value.__name__}()) so its values are validated"
        )
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, _Mapping):
        return dict(value)
    raise TypeError(
        f"[{name}] must be a pydantic model or a mapping, got {type(value)!r}"
    )


def _without_none(table: _Mapping) -> dict:
    """Drop ``None`` values at every depth, so Rust applies those fields' defaults."""
    return {
        key: _without_none(value) if isinstance(value, _Mapping) else value
        for key, value in table.items()
        if value is not None
    }


def config(**sections) -> dict:
    """Collect config sections into one dict for :func:`train`.

    Pass Pydantic models or mappings; Rust validates the result. Omitted sections and ``None``
    fields use Rust defaults. Unknown sections raise ``KeyError``. Put ``world_model`` inside
    Dreamer or pass it separately; doing both raises ``ValueError``.
    """
    known = schemas()
    unknown = sorted(set(sections) - set(known))
    if unknown:
        raise KeyError(
            f"unknown config [section]s: {unknown}; known sections: {sorted(known)}"
        )
    tables = {name: _as_table(name, value) for name, value in sections.items()}

    dreamer = tables.get("dreamer")
    if dreamer is not None and isinstance(dreamer.get("world_model"), _Mapping):
        if "world_model" in tables:
            raise ValueError(
                "[dreamer] already holds a world_model table; pass either that or an "
                "explicit world_model= section, not both "
                "(config_model('dreamer', include_world_model=False) omits it)"
            )
        dreamer = dict(dreamer)
        tables["world_model"] = dreamer.pop("world_model")
        tables["dreamer"] = dreamer
    return {name: _without_none(table) for name, table in tables.items()}
