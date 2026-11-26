"""Check that the Python project packages the Rust extension, its typed surface and metadata."""

import ast
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from email.parser import BytesParser

try:
    import tomllib
except ImportError:  # Python 3.10.
    import tomli as tomllib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
CRATE = ROOT / "crates" / "oniro_py"
PACKAGE = CRATE / "python" / "oniro"
STUB = PACKAGE / "_oniro.pyi"
LICENSE_FILES = ("LICENSE-APACHE", "LICENSE-MIT")


def _assert_distribution_licenses(metadata, read_license):
    headers = BytesParser().parsebytes(metadata, headersonly=True)
    assert headers["License-Expression"] == "Apache-2.0 OR MIT"
    assert set(headers.get_all("License-File", [])) == set(LICENSE_FILES)
    for name in LICENSE_FILES:
        assert read_license(name) == (ROOT / name).read_bytes(), name


def _archive_workspace_prefix(tar, sdist_root):
    for member in tar.getmembers():
        path = pathlib.PurePosixPath(member.name)
        if not member.isfile() or path.name != "Cargo.toml":
            continue
        try:
            manifest = tomllib.loads(tar.extractfile(member).read().decode())
        except (UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
        if "workspace" in manifest:
            relative = path.relative_to(sdist_root).parent.as_posix()
            return "" if relative == "." else relative
    raise AssertionError("sdist has no Cargo workspace manifest")


def _assert_sdist_world_model_sources(tar, sdist_root, workspace_prefix):
    """Require the sdist's `world_model` tree to match Oniro's own sources."""
    module = ROOT / "crates/oniro/src/world_model"
    workspace = f"{workspace_prefix}/" if workspace_prefix else ""
    expected = {
        f"{sdist_root}/{workspace}{path.relative_to(ROOT).as_posix()}": path
        for path in module.rglob("*.rs")
    }
    members = sorted(
        member.name
        for member in tar.getmembers()
        if "/world_model/" in member.name and not member.isdir()
    )
    assert expected
    assert members == sorted(expected)
    for name in members:
        assert tar.extractfile(name).read() == expected[name].read_bytes(), name


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo is not installed")
@pytest.mark.parametrize("crate", ["oniro", "oniro_cli", "oniro_derive", "oniro_py"])
def test_cargo_packages_ship_workspace_licenses(crate):
    listed = subprocess.run(
        ["cargo", "package", "--list", "--locked", "--allow-dirty", "-p", crate],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    for name in LICENSE_FILES:
        assert name in listed.stdout.splitlines(), (crate, name)
        assert (ROOT / "crates" / crate / name).read_bytes() == (
            ROOT / name
        ).read_bytes()


def test_maturin_is_available_when_the_gate_requires_archive_proof():
    """CI archive checks must fail instead of silently skipping build checks."""
    if os.environ.get("ONIRO_REQUIRE_MATURIN") == "1":
        assert (
            shutil.which("maturin") is not None
        ), "ONIRO_REQUIRE_MATURIN=1 but maturin is not installed on PATH"


def test_installed_extension_smoke_reports_missing_package_as_prerequisite():
    """The package check distinguishes an absent install from a broken package."""
    result = _run_installed_smoke()
    assert result.returncode == 2, result.stderr
    assert "requires an installed oniro package" in result.stderr, result.stderr


def test_installed_extension_smoke_does_not_hide_package_import_errors(tmp_path):
    """A failure inside an installed package remains a product failure."""
    package = tmp_path / "oniro"
    package.mkdir()
    (package / "__init__.py").write_text("import oniro._missing_extension\n")
    result = _run_installed_smoke(PYTHONPATH=str(tmp_path))
    assert result.returncode == 1, result.stderr
    assert "No module named 'oniro._missing_extension'" in result.stderr, result.stderr


def _run_installed_smoke(**environment):
    env = os.environ.copy()
    env.pop("LD_PRELOAD", None)
    env.update(environment)
    return subprocess.run(
        [sys.executable, "-S", str(CRATE / "tests" / "test_oniro.py")],
        cwd=CRATE,
        env=env,
        capture_output=True,
        text=True,
    )


def _maturin_value(pyproject: pathlib.Path, key: str) -> str:
    text = pyproject.read_text()
    match = re.search(rf'^{re.escape(key)} = "([^"]+)"$', text, re.MULTILINE)
    assert match, f"no [tool.maturin] {key} in {pyproject}"
    return match.group(1)


def test_pyproject_points_at_rust_extension():
    pyproject = (ROOT / "pyproject.toml").read_text()

    assert 'name = "oniro"' in pyproject
    assert 'manifest-path = "crates/oniro_py/Cargo.toml"' in pyproject


def test_module_name_matches_the_pymodule_init_symbol():
    module_name = _maturin_value(ROOT / "pyproject.toml", "module-name")
    package, submodule = module_name.split(".")
    assert package == "oniro"

    # PyO3 derives the init symbol from `[lib] name` and `#[pymodule]` must match.
    cargo = (CRATE / "Cargo.toml").read_text()
    lib_name = re.search(r"^\[lib\]\nname = \"([^\"]+)\"", cargo, re.MULTILINE)
    assert lib_name and lib_name.group(1) == submodule, cargo
    pymodule = re.search(
        r"#\[pymodule\]\npub fn (\w+)\(", (CRATE / "src" / "lib.rs").read_text()
    )
    assert pymodule and pymodule.group(1) == submodule


def test_the_python_package_imports_that_submodule():
    source = (ROOT / _maturin_value(ROOT / "pyproject.toml", "python-source")).resolve()
    assert source == PACKAGE.parent, source
    submodule = _maturin_value(ROOT / "pyproject.toml", "module-name").split(".")[1]
    init = (source / "oniro" / "__init__.py").read_text()
    assert f"from .{submodule} import" in init


def test_the_only_python_project_is_the_root_one():
    projects = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "crates").glob("*/pyproject.toml")
    )
    assert not projects, projects
    assert (
        ROOT / tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["readme"]
    ).is_file()


def test_the_pyproject_excludes_generated_trees():
    # Check the declaration even in environments that cannot run the archive test below.
    maturin = re.search(
        r"^\[tool\.maturin\]\n(.*?)(?=^\[|\Z)",
        (ROOT / "pyproject.toml").read_text(),
        re.MULTILINE | re.DOTALL,
    )
    assert maturin
    for pattern in [
        '"**/oniro-*.tar.gz"',
        '"**/__pycache__/**"',
        '"**/.pytest_cache/**"',
        '"**/*.pyc"',
        '"**/*.pyo"',
    ]:
        assert pattern in maturin.group(1), pattern


def test_model_dependencies_use_registry_manifests():
    workspace = tomllib.loads((ROOT / "Cargo.toml").read_text())
    core = tomllib.loads((ROOT / "crates/oniro/Cargo.toml").read_text())

    assert "patch" not in workspace
    for name in ("gymnasium", "world_model"):
        dependency = core["dependencies"][name]
        assert dependency["version"] == "0.1.0", dependency
        assert "path" not in dependency, dependency


@pytest.mark.skipif(shutil.which("maturin") is None, reason="maturin is not installed")
def test_the_release_sdist_is_portable_and_builds_the_typed_wheel(tmp_path):
    """Build the Maturin sdist, inspect its portable Cargo workspace and build a wheel from it."""
    out = tmp_path / "artifacts" / "sdist"
    out.mkdir(parents=True)
    built = subprocess.run(
        ["maturin", "sdist", "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    tarballs = sorted(out.glob("*.tar.gz"))
    assert len(tarballs) == 1, tarballs
    with tarfile.open(tarballs[0]) as tar:
        workspace_prefix = _assert_release_sdist(tar, tarballs[0])
    _assert_archived_workspace_resolves(
        tarballs[0], tmp_path / "unpacked", workspace_prefix
    )


def _assert_release_sdist(tar, archive):
    names = tar.getnames()
    root = archive.name.removesuffix(".tar.gz")
    workspace_prefix = _archive_workspace_prefix(tar, root)
    workspace = f"{workspace_prefix}/" if workspace_prefix else ""

    def read_member(name):
        return tar.extractfile(f"{root}/{workspace}{name}").read()

    _assert_distribution_licenses(read_member("PKG-INFO"), read_member)
    _assert_sdist_world_model_sources(tar, root, workspace_prefix)
    root_manifest = tomllib.loads(read_member("Cargo.toml").decode())
    core = tomllib.loads(read_member("crates/oniro/Cargo.toml").decode())
    assert "patch" not in root_manifest
    for dependency in ("gymnasium", "world_model"):
        value = core["dependencies"][dependency]
        assert value["version"] == "0.1.0", value
        assert "path" not in value, value
    for source in (
        "crates/oniro/src/lib.rs",
        "crates/oniro_derive/src/lib.rs",
        "crates/oniro_py/src/lib.rs",
    ):
        member = f"{root}/{workspace}{source}"
        assert member in names, source
        assert tar.extractfile(member).read() == (ROOT / source).read_bytes(), source

    for filename in ("__init__.py", "_oniro.pyi", "py.typed"):
        source = f"crates/oniro_py/python/oniro/{filename}"
        member = f"{root}/{workspace}{source}"
        assert member in names, member
        assert tar.extractfile(member).read() == (ROOT / source).read_bytes(), member

    package_roots = {
        path.parent.relative_to(ROOT).as_posix()
        for path in (ROOT / "crates").glob("*/Cargo.toml")
        if "package" in tomllib.loads(path.read_text())
    }
    unexpected_rust = [
        name
        for name in names
        if name.endswith(".rs")
        and not any(
            name.removeprefix(f"{root}/{workspace}").startswith(f"{package}/")
            for package in package_roots
        )
    ]
    assert not unexpected_rust, unexpected_rust[:10]
    _assert_no_generated_files(names)
    return workspace_prefix


def _assert_archived_workspace_resolves(sdist, destination, workspace_prefix):
    with tarfile.open(sdist) as archive:
        for member in archive.getmembers():
            path = pathlib.PurePosixPath(member.name)
            assert not path.is_absolute() and ".." not in path.parts
            assert member.isfile() or member.isdir()
        archive.extractall(destination)

    source_root = destination / sdist.name.removesuffix(".tar.gz")
    workspace = source_root / workspace_prefix
    metadata = subprocess.run(
        ["cargo", "metadata", "--format-version", "1"],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert metadata.returncode == 0, metadata.stderr
    graph = json.loads(metadata.stdout)
    assert any(
        pathlib.Path(package["manifest_path"])
        == workspace / "crates/oniro_py/Cargo.toml"
        and package["id"] in graph["workspace_members"]
        for package in graph["packages"]
    )
    for name in ("gymnasium", "world_model"):
        package = next(item for item in graph["packages"] if item["name"] == name)
        assert package.get("source", "").startswith("registry+"), package
    locked_metadata = subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1"],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert locked_metadata.returncode == 0, locked_metadata.stderr
    _assert_archived_wheel_imports(workspace, destination)
    _assert_rebuild_omits_previous_sdist(
        source_root, workspace, sdist.name, destination / "retry"
    )


def _assert_no_generated_files(names, limit=10):
    generated = [
        name
        for name in names
        if "__pycache__" in name
        or "/.pytest_cache/" in name
        or name.endswith((".pyc", ".pyo"))
    ]
    assert not generated, generated[:limit]


def _assert_archived_wheel_imports(workspace, destination):
    out = destination / "wheel"
    out.mkdir()
    built = subprocess.run(
        ["maturin", "build", "--out", str(out)],
        cwd=workspace,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    (wheel_path,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel_path) as wheel:
        names = set(wheel.namelist())
        metadata = next(name for name in names if name.endswith(".dist-info/METADATA"))
        info_dir = metadata.rsplit("/", 1)[0]
        _assert_distribution_licenses(
            wheel.read(metadata), lambda name: wheel.read(f"{info_dir}/licenses/{name}")
        )
        assert "oniro/__init__.py" in names
        assert "oniro/_oniro.pyi" in names
        assert "oniro/py.typed" in names
        # A stub without the compiled module would describe a nonexistent surface.
        assert any(
            name.startswith("oniro/_oniro.") and name.endswith(".so") for name in names
        ), sorted(names)
        _assert_no_generated_files(names, limit=None)

    target = destination / "installed"
    installed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--target",
            str(target),
            str(wheel_path),
        ],
        capture_output=True,
        text=True,
    )
    assert installed.returncode == 0, installed.stderr
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import oniro; assert oniro.can_run('q_learning', 'taxi', False); "
            "assert oniro.config_model('sac')().hidden == 128",
        ],
        cwd=destination,
        env={**os.environ, "PYTHONPATH": str(target)},
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _assert_rebuild_omits_previous_sdist(package, workspace, name, output):
    manifest = workspace / "crates/oniro_py/Cargo.toml"
    previous = manifest.parent / "dist" / name
    previous.parent.mkdir(exist_ok=True)
    previous.write_bytes(b"previous sdist")
    subprocess.run(
        ["maturin", "sdist", "--manifest-path", str(manifest), "--out", str(output)],
        cwd=package,
        check=True,
        capture_output=True,
    )
    with tarfile.open(output / name) as archive:
        assert not any(member.name.endswith(f"/dist/{name}") for member in archive)


# Type-checkers need both the PEP 561 marker and stub inside the installed package. The source-only
# drift check compares the stub with Rust exports. test_oniro.py checks the live module signature.

#: Exhaustive mappings: new Rust types must be explicitly represented in the stub.
RUST_PARAM_TO_PY = {
    "&str": "str",
    "usize": "int",
    "bool": "bool",
    "Option<u64>": "int | None",
    "PathBuf": "str | os.PathLike[str]",
    "Option<PathBuf>": "str | os.PathLike[str] | None",
    "ConfigInput<'py>": "str | dict[str, Any]",
}
RUST_RETURN_TO_PY = {
    "PyResult<String>": "str",
    "bool": "bool",
    "PyResult<Bound<'_, PyList>>": "list[dict[str, Any]]",
    "PyResult<Bound<'_, PyDict>>": "dict[str, Any]",
    "PyResult<Bound<'py, PyDict>>": "dict[str, Any]",
}
#: The GIL token pyo3 passes in; it is not a Python argument.
RUST_GIL_TOKENS = {"Python<'_>", "Python<'py>"}


def _rust_module() -> tuple[dict, set]:
    """Return registered function signatures and non-callable `m.add` exports.

    Each parameter is `(name, Python type, keyword-only, default)`, read from the Rust parameters
    and an optional `#[pyo3(signature = ...)]` attribute.
    """
    source = (CRATE / "src" / "lib.rs").read_text()
    registered = set(re.findall(r"wrap_pyfunction!\((\w+), m\)", source))
    added = set(re.findall(r'm\.add\("(\w+)"', source))
    assert registered, source[:200]

    signatures = {}
    for declared, name, params, ret in re.findall(
        r"#\[pyfunction\]\n(?:#\[pyo3\(signature = \((.*)\)\)\]\n)?"
        r"fn (\w+)(?:<'py>)?\(([^)]*)\) -> ([^{]+?)\s*\{",
        source,
    ):
        if name not in registered:
            continue
        typed = []
        for param in (p.strip() for p in params.split(",") if p.strip()):
            arg, _, rust_type = param.partition(": ")
            if rust_type in RUST_GIL_TOKENS:
                continue
            assert rust_type in RUST_PARAM_TO_PY, (
                f"{name}({param}): unmapped Rust parameter type {rust_type!r} — add it to "
                f"RUST_PARAM_TO_PY and spell it in {STUB.name}"
            )
            typed.append((arg, RUST_PARAM_TO_PY[rust_type]))
        assert ret in RUST_RETURN_TO_PY, (
            f"{name} -> {ret!r}: unmapped Rust return type — add it to RUST_RETURN_TO_PY and "
            f"spell it in {STUB.name}"
        )
        signatures[name] = (
            _with_signature(name, typed, declared),
            RUST_RETURN_TO_PY[ret],
        )
    assert set(signatures) == registered, sorted(registered ^ set(signatures))
    return signatures, added


def _with_signature(name: str, typed: list, declared: str) -> list:
    """Add the keyword-only marker and defaults of a `#[pyo3(signature = ...)]` attribute."""
    if not declared:
        return [(arg, py_type, False, None) for arg, py_type in typed]
    keyword_only = False
    entries = []
    for entry in (part.strip() for part in declared.split(",")):
        if entry == "*":
            keyword_only = True
            continue
        arg, _, default = entry.partition("=")
        entries.append((arg, keyword_only, default or None))
    assert [entry[0] for entry in entries] == [arg for arg, _ in typed], (
        name,
        declared,
    )
    return [
        (arg, py_type, keyword_only, default)
        for (arg, py_type), (_, keyword_only, default) in zip(typed, entries)
    ]


def _stub_surface() -> tuple[dict, dict]:
    """Parse supported functions and annotated attributes from `_oniro.pyi`."""
    tree = ast.parse(STUB.read_text(), filename=str(STUB))
    functions, attributes = {}, {}
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # the module docstring
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue  # names the annotations use
        if isinstance(node, ast.FunctionDef):
            args = node.args
            assert not (
                args.posonlyargs or args.vararg or args.kwarg
            ), f"{node.name}: the extension takes only named arguments"
            assert (
                node.returns is not None
            ), f"{node.name}: stub must annotate its return"
            defaults = [None] * (len(args.args) - len(args.defaults)) + args.defaults
            params = []
            for arg, default, keyword_only in [
                *((arg, default, False) for arg, default in zip(args.args, defaults)),
                *(
                    (arg, default, True)
                    for arg, default in zip(args.kwonlyargs, args.kw_defaults)
                ),
            ]:
                assert (
                    arg.annotation is not None
                ), f"{node.name}({arg.arg}): unannotated"
                params.append(
                    (
                        arg.arg,
                        ast.unparse(arg.annotation),
                        keyword_only,
                        None if default is None else ast.unparse(default),
                    )
                )
            functions[node.name] = (params, ast.unparse(node.returns))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            attributes[node.target.id] = ast.unparse(node.annotation)
        elif isinstance(node, ast.ClassDef):
            assert [ast.unparse(base) for base in node.bases] == [
                "RuntimeError"
            ], f"{node.name}: a stub class must be an exception deriving from RuntimeError"
            for member in node.body:
                if isinstance(member, ast.Expr) and isinstance(
                    member.value, ast.Constant
                ):
                    continue  # the class docstring
                assert (
                    isinstance(member, ast.AnnAssign) and member.value is None
                ), f"{node.name}: an exception stub holds only annotated attributes"
            attributes[node.name] = "type[RuntimeError]"
        else:
            raise AssertionError(f"unexpected node in {STUB}: {ast.dump(node)[:120]}")
    return functions, attributes


def test_the_package_ships_the_pep_561_marker_and_the_extension_stub():
    # A stub is ignored unless the package opts in with `py.typed`.
    marker = PACKAGE / "py.typed"
    assert marker.is_file(), marker
    # Allow a trailing newline, but no marker data.
    assert marker.read_text().strip() == "", "the py.typed marker carries no content"
    assert STUB.is_file(), STUB


def test_the_extension_stub_matches_the_rust_module_exports():
    rust_functions, rust_attributes = _rust_module()
    stub_functions, stub_attributes = _stub_surface()

    assert set(stub_functions) == set(rust_functions), sorted(
        set(stub_functions) ^ set(rust_functions)
    )
    assert set(stub_attributes) == rust_attributes, sorted(
        set(stub_attributes) ^ rust_attributes
    )
    for name, (params, returns) in sorted(rust_functions.items()):
        # pyo3 accepts keyword arguments, so names, keyword-only markers and defaults are API.
        assert stub_functions[name] == (params, returns), (
            name,
            stub_functions[name],
            (params, returns),
        )


def test_the_pure_python_package_reexports_exactly_the_extension_surface():
    """Require `__all__` and imports to expose every Rust extension export."""
    rust_functions, rust_attributes = _rust_module()
    init = (PACKAGE / "__init__.py").read_text()
    all_names = re.search(r"^__all__ = (\[.*?\])$", init, re.MULTILINE | re.DOTALL)
    assert all_names, "the package must declare __all__"
    exported = ast.literal_eval(all_names.group(1))
    assert len(exported) == len(set(exported)), exported
    missing = (set(rust_functions) | rust_attributes) - set(exported)
    assert not missing, sorted(missing)
    # Require actual imports, using the configured submodule name.
    submodule = _maturin_value(ROOT / "pyproject.toml", "module-name").split(".")[1]
    block = re.search(rf"from \.{submodule} import \(\n(.*?)\n\)", init, re.DOTALL)
    assert block, f"__init__.py must import from .{submodule}"
    imported = {line.strip().rstrip(",") for line in block.group(1).splitlines()}
    assert imported == set(rust_functions) | rust_attributes, sorted(
        imported ^ (set(rust_functions) | rust_attributes)
    )
