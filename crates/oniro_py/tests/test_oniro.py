"""Check the installed Python extension, its type stubs, configs and training API.

Run from the repository root.

    python3 -m venv .venv && . .venv/bin/activate
    python -m pip install maturin==1.16.0 pydantic==2.14.4
    maturin develop
    python3 crates/oniro_py/tests/test_oniro.py

Run this file directly. Pytest collects no tests here. Runs use a temporary directory.
Exit 0 ends with `test_oniro OK`. Exit 1 reports a failed check or unexpected exception.
Exit 2 means the package is missing or Python assertions are disabled.
"""

import ast
import json
import os
import pathlib
import sys
import tempfile

try:
    import oniro
except ModuleNotFoundError as err:
    # Only a missing top-level package is an install prerequisite. Missing extension modules or
    # dependencies inside an installed package remain product failures with the original traceback.
    if err.name != "oniro":
        raise
    print("test_oniro requires an installed oniro package", file=sys.stderr)
    sys.exit(2)


def check_introspection() -> None:
    """Check the algorithm and environment information returned by the package."""
    names = sorted(a["name"] for a in oniro.algos())
    assert names == [
        "dqn",
        "dreamer",
        "ppo",
        "q_learning",
        "reinforce",
        "sac",
        "tdmpc2",
    ], names
    q_learning = next(a for a in oniro.algos() if a["name"] == "q_learning")
    assert q_learning["allowed_environments"] == ["taxi"]
    assert q_learning["supports"] == [["discrete", "cpu"]]
    assert not q_learning["web_enabled"]
    assert oniro.can_run("q_learning", "taxi", False)
    assert not oniro.can_run("q_learning", "cartpole", False)
    sac = next(a for a in oniro.algos() if a["name"] == "sac")
    assert set(sac["spaces"]) == {"discrete", "continuous"} and "cpu" in sac["tiers"]
    assert {"cartpole", "pendulum"} <= {e["name"] for e in oniro.envs()}

    # The environment determines the action space.
    assert oniro.can_run("sac", "pendulum", False)
    assert oniro.can_run("reinforce", "pendulum", False)
    assert not oniro.can_run("sac", "nonesuch", False)


def check_schemas_and_models() -> None:
    """Check section schemas and their Pydantic models."""
    sch = oniro.schemas()
    hidden = sch["sac"]["properties"]["hidden"]
    assert hidden["type"] == "integer"
    assert hidden["default"] == 128
    assert hidden["minimum"] == 8
    assert hidden["maximum"] == 1024
    assert hidden["x-step"] == 8

    Sac = oniro.config_model("sac")
    assert Sac().hidden == 128  # default from the Rust `Default`, via the schema
    assert Sac(hidden=256, learning_rate=1e-4).hidden == 256

    # The managed Taxi schedule is public Python config, with defaults documented in README.
    from math import isclose

    q_schema = sch["q_learning"]
    q_props = q_schema["properties"]
    assert set(q_props) == {
        "epsilon_start",
        "epsilon_floor",
        "epsilon_decay_transitions",
    }
    assert q_schema["additionalProperties"] is False
    assert q_props["epsilon_start"]["type"] == "number"
    assert q_props["epsilon_start"]["default"] == 1.0
    assert q_props["epsilon_start"]["minimum"] == 0.0
    assert q_props["epsilon_start"]["maximum"] == 1.0
    assert q_props["epsilon_start"]["x-step"] == 0.01
    assert q_props["epsilon_floor"]["type"] == "number"
    assert isclose(
        q_props["epsilon_floor"]["default"], 0.05, rel_tol=0.0, abs_tol=1e-08
    )
    assert q_props["epsilon_floor"]["minimum"] == 0.0
    assert q_props["epsilon_floor"]["maximum"] == 1.0
    assert q_props["epsilon_floor"]["x-step"] == 0.01
    assert q_props["epsilon_decay_transitions"]["type"] == "integer"
    assert q_props["epsilon_decay_transitions"]["default"] == 1600000
    assert q_props["epsilon_decay_transitions"]["minimum"] == 1
    assert q_props["epsilon_decay_transitions"]["maximum"] == 1000000000
    QLearning = oniro.config_model("q_learning")
    assert set(QLearning.model_fields) == set(q_props)
    assert QLearning().epsilon_start == 1.0
    assert QLearning().epsilon_floor == q_props["epsilon_floor"]["default"]
    assert QLearning().epsilon_decay_transitions == 1_600_000
    configured_q = QLearning(
        epsilon_start=0.8, epsilon_floor=0.1, epsilon_decay_transitions=100
    )
    assert configured_q.epsilon_start == 0.8
    assert configured_q.epsilon_floor == 0.1
    assert configured_q.epsilon_decay_transitions == 100
    from pydantic import ValidationError

    for values in (
        {"epsilon_start": 1.01},
        {"epsilon_decay_transitions": 0},
        {"epsilon_statr": 0.5},
    ):
        _reject(ValidationError, lambda: QLearning(**values), f"q_learning {values}")
    _reject(ValidationError, lambda: Sac(hidden=99999), "Sac hidden maximum")
    _reject(ValidationError, lambda: Sac(hiden=256), "Sac unknown field")

    for section in (
        "ppo",
        "tdmpc2",
        "tdmpc2_continuous",
        "dreamer",
        "reinforce_continuous",
        "dqn",
    ):
        oniro.config_model(section)

    # With replay_cap unset, DQN uses num_envs * 128.
    Dqn = oniro.config_model("dqn")
    assert Dqn().batch_size == 128
    assert Dqn().replay_cap is None
    _reject(ValidationError, lambda: Dqn(updates_per_iter=999), "Dqn upper bound")

    # Run, smoothing and train are exported alongside the algorithm sections.
    assert {"run", "smoothing", "train"} <= set(sch)
    assert len(sch) == 12
    Run = oniro.config_model("run")
    assert Run().num_envs == 1
    assert Run().tier == "auto"
    Train = oniro.config_model("train")
    assert Train().algo == "reinforce"
    assert Train().gamma == 0.99

    # TD-MPC2 selects a model by action space.
    assert oniro.family_section("tdmpc2") == "tdmpc2"
    assert oniro.family_section("tdmpc2", "continuous") == "tdmpc2_continuous"
    assert oniro.family_section("reinforce") == "reinforce_continuous"
    TdC = oniro.config_model("tdmpc2", space="continuous")
    assert "plan_samples" in TdC.model_fields  # a continuous-only MPPI field
    assert (
        "plan_samples" not in oniro.config_model("tdmpc2").model_fields
    )  # discrete tune
    # The world model includes its RSSM settings.
    Wm = oniro.config_model("world_model")
    assert "rssm" in Wm.model_fields
    assert Wm().rssm.groups == 8  # nested default from Rust
    # `dreamer` folds its [world_model] internals into one family model.
    Dreamer = oniro.config_model("dreamer")
    assert "world_model" in Dreamer.model_fields
    assert Dreamer().world_model.rssm.groups == 8


def check_exclusive_schema_bounds() -> None:
    from pydantic import ValidationError

    # Exercise the installed adapter, including optional and nested numeric properties.
    # Inclusive bounds may coexist with exclusive ones; neither may erase the other.
    schema = {
        "properties": {
            "count": {
                "type": "integer",
                "default": 1,
                "minimum": 0,
                "exclusiveMaximum": 4,
            },
            "ratio": {
                "type": "number",
                "default": 0.0,
                "exclusiveMinimum": -1.0,
                "exclusiveMaximum": 1.0,
            },
            "closed": {"type": "integer", "default": 0, "minimum": 0, "maximum": 4},
            "optional": {
                "type": ["number", "null"],
                "default": None,
                "exclusiveMaximum": 1.0,
            },
            "combined": {
                "type": "number",
                "default": 0.0,
                "minimum": 0.0,
                "exclusiveMinimum": -1.0,
                "maximum": 2.0,
                "exclusiveMaximum": 3.0,
            },
            "nested": {
                "type": "object",
                "properties": {
                    "value": {
                        "type": "number",
                        "default": 0.0,
                        "exclusiveMaximum": 1.0,
                    },
                },
            },
        }
    }
    Model = oniro._model_from_schema("ExclusiveBoundsFixture", schema)
    assert Model(count=3, ratio=0.5, closed=4, optional=0.5, combined=2.0).closed == 4
    assert Model().optional is None
    for values in (
        {"count": 4},
        {"ratio": -1.0},
        {"ratio": 1.0},
        {"optional": 1.0},
        {"closed": 5},
        {"combined": -0.5},
        {"combined": 2.5},
        {"nested": {"value": 1.0}},
    ):
        _reject(ValidationError, lambda: Model(**values), f"schema endpoint {values}")


def _reject(error, call, label: str) -> None:
    """Require the expected exception and propagate any other error."""
    try:
        call()
    except error:
        return
    raise AssertionError(f"{label}: expected {error}")


def check_strict_python_config_contracts() -> None:
    """Schema enums, strict Python scalars, raw mapping fidelity, and space selection."""
    from pydantic import ValidationError

    sch = oniro.schemas()
    assert sch["run"]["properties"]["tier"]["enum"] == ["auto", "cpu", "gpu"]

    Run = oniro.config_model("run")
    Train = oniro.config_model("train")
    for label, construct in (
        ("unknown tier", lambda: Run(tier="gup")),
        ("string boolean", lambda: Train(normalize_obs="false")),
        ("fractional integer", lambda: Run(num_envs=1.9)),
    ):
        _reject(ValidationError, construct, label)

    # Plain mappings bypass the models and keep their values; only `None` is dropped, so Rust
    # applies that field's default. Rust's strict loader then judges the values.
    raw = oniro.config(
        train={"normalize_obs": "false"},
        dqn={"batch_size": 1.9, "replay_cap": None},
        world_model={"rssm": {"deter": 8, "groups": None}},
    )
    assert raw == {
        "train": {"normalize_obs": "false"},
        "dqn": {"batch_size": 1.9},
        "world_model": {"rssm": {"deter": 8}},
    }, raw

    by_name = {algo["name"]: algo for algo in oniro.algos()}
    assert by_name["tdmpc2"]["config_sections_by_space"] == [
        {"action_kind": "discrete", "section": "tdmpc2"},
        {"action_kind": "continuous", "section": "tdmpc2_continuous"},
    ]
    assert by_name["reinforce"]["config_sections_by_space"] == [
        {"action_kind": "continuous", "section": "reinforce_continuous"}
    ]

    for family, space in (("reinforce", "discrete"), ("tdmpc2", "continous")):
        _reject(
            (KeyError, ValueError),
            lambda: oniro.family_section(family, space),
            f"family_section({family}, {space})",
        )


def check_typed_surface_matches_the_live_module() -> None:
    """Check the installed extension against its shipped type stubs and py.typed marker."""
    from oniro import _oniro

    package = pathlib.Path(_oniro.__file__).parent
    stub = package / "_oniro.pyi"
    assert (package / "py.typed").is_file(), package
    assert stub.is_file(), stub

    declared = {}
    attributes = set()
    for node in ast.parse(stub.read_text(), filename=str(stub)).body:
        if isinstance(node, ast.FunctionDef):
            declared[node.name] = _text_signature(node.args)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            attributes.add(node.target.id)
        elif isinstance(node, ast.ClassDef):
            assert issubclass(getattr(_oniro, node.name), RuntimeError), node.name
            attributes.add(node.name)

    live = {n for n in dir(_oniro) if not n.startswith("_")} | {"__version__"}
    assert live == set(declared) | attributes, sorted(
        live ^ (set(declared) | attributes)
    )
    for name, expected in sorted(declared.items()):
        # Callers can pass each argument by keyword, so names and defaults are API.
        signature = getattr(_oniro, name).__text_signature__
        assert signature == expected, (name, signature, expected)
    assert isinstance(_oniro.__version__, str) and _oniro.__version__


def _text_signature(args: ast.arguments) -> str:
    """Render stub parameters the way PyO3 writes ``__text_signature__``."""
    first_default = len(args.args) - len(args.defaults)
    params = [
        (
            arg.arg
            if index < first_default
            else f"{arg.arg}={ast.unparse(args.defaults[index - first_default])}"
        )
        for index, arg in enumerate(args.args)
    ]
    if args.kwonlyargs:
        params.append("*")
        params += [
            arg.arg if default is None else f"{arg.arg}={ast.unparse(default)}"
            for arg, default in zip(args.kwonlyargs, args.kw_defaults)
        ]
    return "(" + ", ".join(params) + ")"


def _toml_tables(text: str) -> dict:
    """Read Rust's flat TOML output as table, key and literal value.

    Keep values as Rust wrote them for exact comparisons.
    """
    tables: dict = {}
    table = None
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("["):
            assert line.endswith("]"), line
            table = line[1:-1]
            tables.setdefault(table, {})
            continue
        key, sep, value = line.partition(" = ")
        assert sep and table is not None, line
        tables[table][key] = value
    return tables


def _flat(text: str) -> dict:
    return {
        (table, key): value
        for table, entries in _toml_tables(text).items()
        for key, value in entries.items()
    }


def check_model_round_trip(root: str) -> None:
    """Compare the config Rust saves after loading Python's sections with Rust's own defaults."""
    sections = {
        name: oniro.config_model(name, include_world_model=False)()
        for name in oniro.schemas()
    }
    QLearning = type(sections.pop("q_learning"))
    Run = type(sections["run"])

    # Preserve Rust's default fields, nested table, and absent Option values byte-for-byte.
    sections["run"] = Run(root=root, slug="round-trip")
    result = oniro.train(oniro.config(**sections))
    archived = pathlib.Path(result["config_path"]).read_text()
    expected = (
        oniro.default_config_toml()
        .replace('slug = "smoke"', 'slug = "round-trip"', 1)
        .replace('root = "runs"', f"root = {json.dumps(root)}", 1)
    )
    assert archived == expected, "".join(
        f"\n  {key}: {value!r} != {_flat(expected).get(key)!r}"
        for key, value in _flat(archived).items()
        if _flat(expected).get(key) != value
    )

    # Exercise enum, optional, numeric, and nested values across unrelated sections.
    sections["run"] = Run(root=root, slug="round-trip-2", tier="cpu")
    sections["sac"] = type(sections["sac"])(hidden=256, tau=0.01, replay_cap=50000)
    sections["dqn"] = type(sections["dqn"])(replay_cap=4096)
    rssm = type(sections["world_model"]).model_fields["rssm"].annotation
    sections["world_model"] = type(sections["world_model"])(
        window=24, rssm=rssm(groups=4)
    )
    result = oniro.train(oniro.config(**sections))
    archived = _flat(pathlib.Path(result["config_path"]).read_text())
    before = _flat(oniro.default_config_toml())
    changed = {
        key: (before.get(key), value)
        for key in set(archived) | set(before)
        for value in [archived.get(key)]
        if before.get(key) != value
    }
    assert changed == {
        ("run", "slug"): ('"smoke"', '"round-trip-2"'),
        ("run", "root"): ('"runs"', json.dumps(root)),
        ("run", "tier"): ('"auto"', '"cpu"'),
        ("sac", "hidden"): ("128", "256"),
        ("sac", "tau"): ("0.005", "0.01"),
        ("sac", "replay_cap"): ("100000", "50000"),
        ("dqn", "replay_cap"): (None, "4096"),
        ("world_model", "window"): ("20", "24"),
        ("world_model.rssm", "groups"): ("8", "4"),
    }, changed

    # Explicit schedules must survive the loader, including values equal to defaults.
    Train = type(sections["train"])
    for slug, q_config, expected_q in (
        (
            "q-round-trip-default",
            QLearning(),
            {
                ("q_learning", "epsilon_start"): "1.0",
                ("q_learning", "epsilon_floor"): "0.05",
                ("q_learning", "epsilon_decay_transitions"): "1600000",
            },
        ),
        (
            "q-round-trip-custom",
            QLearning(
                epsilon_start=0.8, epsilon_floor=0.1, epsilon_decay_transitions=100
            ),
            {
                ("q_learning", "epsilon_start"): "0.8",
                ("q_learning", "epsilon_floor"): "0.1",
                ("q_learning", "epsilon_decay_transitions"): "100",
            },
        ),
    ):
        q_result = oniro.train(
            oniro.config(
                run=Run(root=root, slug=slug, steps=1),
                train=Train(algo="q_learning", env="taxi"),
                q_learning=q_config,
            )
        )
        q_archived = _flat(pathlib.Path(q_result["config_path"]).read_text())
        assert {key: q_archived.get(key) for key in expected_q} == expected_q

    # The family model folds world_model in; the sections must hoist it back out.
    folded = oniro.config_model("dreamer")(imag_horizon=7)
    folded_rssm = type(folded).model_fields["world_model"].annotation
    folded = type(folded)(imag_horizon=7, world_model=folded_rssm(warmup=6))
    result = oniro.train(
        oniro.config(
            run=Run(root=root, slug="round-trip-3"),
            train=sections["train"],
            dreamer=folded,
        )
    )
    archived = _flat(pathlib.Path(result["config_path"]).read_text())
    assert archived[("dreamer", "imag_horizon")] == "7", archived[
        ("dreamer", "imag_horizon")
    ]
    assert archived[("world_model", "warmup")] == "6", archived[
        ("world_model", "warmup")
    ]


def check_config_refuses_what_rust_would_reject(root: str) -> None:
    """Python refuses the two mistakes it can see; Rust refuses raw values before a run starts."""
    Run = oniro.config_model("run")
    try:
        oniro.config(run=Run(root=root), nonesuch={"hidden": 8})
    except KeyError as err:
        assert "nonesuch" in str(err), err
    else:
        raise SystemExit("config must refuse an unknown [section] name")

    # A folded and explicit world_model would make the selected values ambiguous.
    dreamer = oniro.config_model("dreamer")()
    try:
        oniro.config(
            run=Run(root=root),
            dreamer=dreamer,
            world_model=oniro.config_model("world_model")(),
        )
    except ValueError as err:
        assert "world_model" in str(err), err
    else:
        raise SystemExit(
            "config must refuse a folded [world_model] alongside an explicit one"
        )

    run = {"root": root, "slug": "refused", "steps": 1}
    for label, sections, needle in (
        ("string boolean", {"train": {"normalize_obs": "false"}}, '"false"'),
        ("fractional integer", {"dqn": {"batch_size": 1.9}}, "1.9"),
        ("unknown key", {"train": {"normalize_obs = true #": False}}, "unknown field"),
        (
            "unknown nested key",
            {"world_model": {"rssm x": {"deter": 8}}},
            "unknown field",
        ),
    ):
        try:
            oniro.train(oniro.config(run=run, **sections))
        except oniro.OniroError as err:
            assert (err.kind, err.phase) == ("json", None), (label, err.kind, str(err))
            assert needle in str(err), (label, str(err))
        else:
            raise SystemExit(f"{label}: Rust must refuse the raw value")
    # JSON has no NaN, so the dict is refused before it reaches Rust.
    _reject(
        ValueError,
        lambda: oniro.train({"run": run, "sac": {"tau": float("nan")}}),
        "NaN config value",
    )
    assert not any("refused" in name for name in os.listdir(root)), os.listdir(root)


def check_train_resume_evaluate(root: str) -> None:
    """The three success paths, driven exactly as a Python caller drives them."""
    Run = oniro.config_model("run")
    Train = oniro.config_model("train")
    base = oniro.train(
        oniro.config(
            run=Run(root=root, slug="train", steps=3, seed=0),
            train=Train(algo="reinforce", env="cartpole"),
        )
    )
    print("trained:", base["run_dir"], "steps", base["steps"])
    assert set(base) == {
        "run_dir",
        "config_path",
        "metrics_path",
        "run_metadata_path",
        "checkpoint_set_dir",
        "checkpoint_file_paths",
        "steps",
    }, sorted(base)
    assert os.path.isdir(base["run_dir"])
    assert base["steps"] == 3
    assert os.path.isfile(base["metrics_path"])
    assert os.path.isdir(base["checkpoint_set_dir"])
    assert base["checkpoint_file_paths"], base
    assert all(os.path.isfile(path) for path in base["checkpoint_file_paths"]), base

    # Resume writes to a new directory and records its source. TOML text works like a dict,
    # and paths may be `pathlib.Path` objects.
    resumed_toml = (
        f'[run]\nroot = {json.dumps(root)}\nslug = "resumed"\nsteps = 2\nseed = 0\n\n'
        '[train]\nalgo = "reinforce"\nenv = "cartpole"\n'
    )
    resumed = oniro.train(resumed_toml, resume_from=pathlib.Path(base["run_dir"]))
    print("resumed:", resumed["run_dir"], "steps", resumed["steps"])
    assert resumed["run_dir"] != base["run_dir"]
    assert resumed["steps"] == 2
    assert (
        len(pathlib.Path(resumed["metrics_path"]).read_text().splitlines()) == 2
    ), "one metric line per resumed iteration"
    meta = json.loads(pathlib.Path(resumed["run_metadata_path"]).read_text())
    assert meta["resumed_from"] == base["run_dir"], meta["resumed_from"]

    rep = oniro.evaluate(pathlib.Path(resumed["run_dir"]), 2)
    print("eval:", rep["algo"], rep["env"], "returns", rep["returns"])
    assert rep["algo"] == "reinforce"
    assert rep["env"] == "cartpole"
    assert len(rep["returns"]) == 2
    assert rep["episodes"] == 2
    assert rep["evaluation_seed"] == 0
    assert rep["max_episode_steps"] == 500
    assert rep["evaluation_config_sha256"].startswith("sha256:")
    # Unmeasured reports omit both additive fields.
    assert "action_smoothness" not in rep, sorted(rep)
    assert "action_smoothness_episodes" not in rep, sorted(rep)

    # `seed` replaces the recorded evaluation seed; ten episodes are the default.
    seeded = oniro.evaluate(resumed["run_dir"], seed=7)
    assert seeded["evaluation_seed"] == 7, seeded["evaluation_seed"]
    assert seeded["episodes"] == len(seeded["returns"]) == 10, seeded

    # Opted-in smoothing adds an aggregate and per-episode report.
    measured = oniro.train(
        oniro.config(
            run=Run(root=root, slug="measured", steps=2, seed=0),
            train=Train(algo="reinforce", env="cartpole"),
            smoothing=oniro.config_model("smoothing")(measure=True),
        )
    )
    measured_rep = oniro.evaluate(measured["run_dir"], 2)
    summary = measured_rep["action_smoothness"]
    print("eval smoothness:", summary)
    assert summary["version"] == 1.0, summary
    assert summary["windows"] >= 2, summary
    assert summary["decisions"] > 0, summary
    assert "spectral_sm" in summary, summary
    # Episode summaries align with returns; CPU evaluation uses lane zero.
    episodes = measured_rep["action_smoothness_episodes"]
    assert len(episodes) == len(measured_rep["returns"]) == 2, episodes
    assert [(e["lane"], e["episode"]) for e in episodes] == [(0, 0), (0, 1)], episodes
    assert all(e["values"]["version"] == 1.0 for e in episodes), episodes
    assert (
        sum(e["values"]["decisions"] for e in episodes) == summary["decisions"]
    ), episodes


def check_error_paths(root: str) -> None:
    """Check that core errors keep their type, kind, phase, and message."""
    Run = oniro.config_model("run")
    valid = oniro.config(run=Run(root=root, slug="errors"))

    assert issubclass(oniro.OniroError, RuntimeError), oniro.OniroError.__mro__
    assert oniro.OniroError is oniro._oniro.OniroError
    assert "OniroError" in oniro.__all__

    for label, call, kind in (
        (
            "unknown key",
            lambda: oniro.train("[run]\nnot_a_real_key = 1\n"),
            "toml_decode",
        ),
        (
            "out-of-range steps",
            lambda: oniro.train("[run]\nsteps = 0\n"),
            "invalid_config",
        ),
        ("malformed toml", lambda: oniro.train("[run\n"), "toml_decode"),
        (
            "mistyped dict value",
            lambda: oniro.train({"run": {"steps": "two"}}),
            "json",
        ),
        (
            "missing resume source",
            lambda: oniro.train(valid, resume_from=os.path.join(root, "nonesuch")),
            "artifact_compatibility",
        ),
        (
            "missing run dir",
            lambda: oniro.evaluate(os.path.join(root, "nonesuch"), 1),
            "artifact_compatibility",
        ),
    ):
        try:
            call()
        except RuntimeError as err:
            assert isinstance(err, oniro.OniroError), (label, type(err))
            assert str(err), f"{label}: the exception must carry the core's message"
            assert (err.kind, err.phase) == (kind, None), (
                label,
                err.kind,
                err.phase,
                str(err),
            )
        else:
            raise SystemExit(f"{label}: expected OniroError from the extension")

    # Refused calls must not leave a plausible run directory.
    assert not os.path.isdir(os.path.join(root, "nonesuch"))


def main() -> int:
    print("version:", oniro.__version__)
    check_introspection()
    check_schemas_and_models()
    check_exclusive_schema_bounds()
    check_strict_python_config_contracts()
    check_typed_surface_matches_the_live_module()
    with tempfile.TemporaryDirectory(prefix="oniro_py_smoke_") as tmp:
        root = os.path.join(tmp, "runs")
        check_model_round_trip(root)
        check_config_refuses_what_rust_would_reject(root)
        check_train_resume_evaluate(root)
        check_error_paths(root)
    print("test_oniro OK")
    return 0


if __name__ == "__main__":
    if not __debug__:
        print("test_oniro requires assertions: re-run without -O/-OO", file=sys.stderr)
        sys.exit(2)
    sys.exit(main())
