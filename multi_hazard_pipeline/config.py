from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# This is the authoritative taxonomy. Schemas and prompts are generated from it.
TAXONOMY: dict[str, dict[str, Any]] = {
    "generalized_category": {
        "values": (
            "Unstable pre-event conditions",
            "Triggering Event",
            "Material Mobilization",
            "Favourable Topography",
            "Natural dam failure",
            "Sediment Surge",
            "Post-event redistribution",
            "Impact on permanent or temporary infrastructure",
            "Positive Impact on permanent or temporary infrastructure",
            "Changes in geomorphology",
            "Negative Impact on permanent or temporary infrastructure",
            "Alteration of channel dynamics",
            "unknown",
            "not applicable",
        ),
        "aliases": {
            "triggering event.": "Triggering Event",
            "material mobilization.": "Material Mobilization",
            "changes in geomorphology.": "Changes in geomorphology",
            "geomorphic changes": "Changes in geomorphology",
            "role of permanent or temporary infrastructure": "Impact on permanent or temporary infrastructure",
        },
    },
    "interaction_type": {
        "values": ("Process-process", "Process-topography", "Process-structure", "Feedback", "unknown", "not applicable"),
        "aliases": {},
    },
    "sediment_transport_phase": {
        "values": ("Erosion", "Transportation", "Deposition", "Dysconnectivity", "unknown", "not applicable"),
        "aliases": {"disconnectivity": "Dysconnectivity", "transport": "Transportation"},
    },
}


# Shared by classification and independent semantic review; IDs anchor disagreements.
TAXONOMY_DECISION_RULES = """
Taxonomy decision rules:
- T1 Evidence: classify the evidenced step, preserving uncertainty. For each field, use "unknown" when it applies but
  evidence cannot select a label; use "not applicable" when it does not apply. Choose a specific label when supported.
  Explain the choice briefly with evidence.
- T2 Infrastructure: classify the effect on sediment connectivity, not social benefit, harm, or physical damage alone.
  Use "Positive Impact on permanent or temporary infrastructure" for evidenced increased sediment passage, release,
  propagation, or dispersion; "Negative Impact on permanent or temporary infrastructure" for evidenced decreased
  sediment passage through retention, trapping, or obstruction; "Impact on permanent or temporary infrastructure"
  when a structure is affected or involved but connectivity direction is unclear. Failure/overtopping is positive only
  with evidence of increased passage; damage alone proves neither direction. Road closure blocks traffic, not necessarily sediment.
- T3 Causal role: "Unstable pre-event conditions" describes antecedent instability or stored material;
  "Triggering Event" the active initiator; "Material Mobilization" active sediment recruitment;
  "Favourable Topography" terrain/channel form amplifying movement; "Natural dam failure" failure of a natural blockage;
  "Sediment Surge" a sediment-heavy downstream surge; "Post-event redistribution" delayed or secondary redistribution;
  "Changes in geomorphology" explicit channel/landform reshaping; "Alteration of channel dynamics" changed flow behavior.
- T4 Interaction precedence: Feedback for reverse/backwater/upstream response; otherwise Process-structure when a
  structure controls or is affected by the process; otherwise Process-process when a natural process supplies, triggers,
  or alters another; otherwise Process-topography when terrain controls the process. Apply T1 if none is evidenced.
- T5 Transport phase: Dysconnectivity for evidenced sediment retention/blockage/interruption; otherwise Erosion for
  removal/recruitment; otherwise Deposition for settling/accumulation; otherwise Transportation for evidenced sediment
  movement. Traffic interruption or infrastructure damage alone is not Dysconnectivity. Pre-event conditions or triggers
  without sediment movement or retention/blockage use "not applicable"; an applicable but undetermined phase uses "unknown".
  Determine phase separately from infrastructure direction; do not infer one field solely from another label.
""".strip()


def setting_from_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if value:
        return value
    # Windows launchers can inherit an environment older than the saved user setting.
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            value, _ = winreg.QueryValueEx(key, name)
        return value.strip() if isinstance(value, str) else ""
    except (ImportError, OSError):
        return ""


def api_base_url_from_env() -> str:
    return setting_from_env("TW_LLM_API_BASE_URL")


EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
# Payload keys that stay identical across the calls of one task (e.g. every segment placement or classification
# batch of a run). Putting them first in deterministic order maximizes prefix/KV caching across providers.
SHARED_PAYLOAD_KEYS = (
    "candidates",
    "methods",
    "point_tokens",
    "spatial_preflight",
    "acquisition_providers",
    "frame",
    "segments",
    "unresolved_quoted_names",
    "unresolved_names",
    "providers",
    "terminology_mappings",
    "controlled_labels",
)

# ---------------------------------------------------------------------------------------------- model providers
# Every model service is one profile in llm_providers.toml (project folder); llm_providers.local.toml, which git
# ignores, adds or overrides profiles on this computer, and TW_LLM_PROVIDERS_FILE points to another main file.
# A profile names the environment variable holding its API key; keys are never written to these files.
# `api` is the wire protocol: "openai" (any OpenAI-compatible HTTP API: self-hosted vLLM routers, the OpenAI API,
# OpenRouter, Azure, ...) or "anthropic" (the Claude Messages API).
PROJECT_DIR = Path(__file__).resolve().parents[1]
PROVIDERS_FILE = PROJECT_DIR / "llm_providers.toml"
LOCAL_PROVIDERS_FILE = PROJECT_DIR / "llm_providers.local.toml"
# "claude_code": the Claude Code CLI with the sign-in in `config_dir` (a Claude subscription; no API key is used).
# "antigravity": the Antigravity CLI (`agy`) with its Google sign-in (or its own Gemini API key setting).
PROVIDER_APIS = ("openai", "anthropic", "claude_code", "codex", "antigravity")
CLI_APIS = ("claude_code", "codex", "antigravity")
CODEX_EFFORTS = ("low", "medium", "high", "xhigh")
PROFILE_DEFAULTS: dict[str, Any] = {
    "label": "", "api": "openai", "model": "", "models": [], "api_key_env": "", "base_url": "", "base_url_env": "",
    "endpoint": "/chat/completions", "vision_base_url": "", "vision_endpoint": "/responses", "send_temperature": True,
    "strict_schema": True, "efforts": list(EFFORT_LEVELS), "notes": "", "config_dir": "",
}
# Used when no llm_providers.toml exists (e.g. an installed copy of the package).
BUILTIN_PROVIDERS: dict[str, Any] = {
    "default": "self_hosted",
    "aliases": {"openai": "self_hosted", "anthropic": "claude"},
    "providers": {
        "self_hosted": {"label": "Self-hosted (OpenAI-compatible)", "api": "openai", "model": "nvidia/Qwen3.8-27B-NVFP4",
                        "api_key_env": "TW_LLM_API_KEY", "base_url_env": "TW_LLM_API_BASE_URL"},
        "claude": {"label": "Claude (Anthropic API)", "api": "anthropic", "model": "claude-opus-5-5",
                   "api_key_env": "ANTHROPIC_API_KEY"},
        "claude_code": {"label": "Claude Code subscription", "api": "claude_code", "model": "claude-opus-5-5"},
        "codex": {"label": "Codex subscription", "api": "codex", "model": "gpt-6.2-sol", "efforts": CODEX_EFFORTS},
        "antigravity": {"label": "Antigravity CLI (Google)", "api": "antigravity", "model": "default"},
    },
}


def _read_toml(path: Path) -> dict[str, Any]:
    import tomllib

    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: invalid TOML: {exc}") from exc


def load_providers(main: Path | None = None, local: Path | None = LOCAL_PROVIDERS_FILE) -> dict[str, Any]:
    """Read the provider profiles: {"default": id, "aliases": {...}, "providers": {id: profile}}."""
    main = main or Path(setting_from_env("TW_LLM_PROVIDERS_FILE") or PROVIDERS_FILE)
    data = _read_toml(main) if main.is_file() else BUILTIN_PROVIDERS
    result = {"default": data.get("default", ""), "aliases": dict(data.get("aliases", {})),
              "providers": {key: dict(value) for key, value in data.get("providers", {}).items()}}
    if local is not None and local.is_file():
        extra = _read_toml(local)
        result["default"] = extra.get("default", result["default"])
        result["aliases"].update(extra.get("aliases", {}))
        for key, value in extra.get("providers", {}).items():
            result["providers"][key] = {**result["providers"].get(key, {}), **value}
    if not result["providers"]:
        raise ValueError(f"{main}: no [providers.<id>] profile is defined")
    for key, profile in result["providers"].items():
        unknown = set(profile) - set(PROFILE_DEFAULTS)
        if unknown:
            raise ValueError(f"provider {key!r}: unknown setting(s) {', '.join(sorted(unknown))}")
        profile = result["providers"][key] = {**PROFILE_DEFAULTS, **profile, "id": key}
        profile["label"] = profile["label"] or key
        if profile["api"] not in PROVIDER_APIS:
            raise ValueError(f"provider {key!r}: api must be one of {', '.join(PROVIDER_APIS)}")
        if not profile["model"]:
            raise ValueError(f"provider {key!r}: a default model is required")
        if not set(profile["efforts"]) <= set(EFFORT_LEVELS) or not profile["efforts"]:
            raise ValueError(f"provider {key!r}: efforts must be a non-empty subset of {', '.join(EFFORT_LEVELS)}")
        profile["api_key_env_var"] = profile["api_key_env"]  # the name the rest of the code reads
    for alias, target in result["aliases"].items():
        if target not in result["providers"]:
            raise ValueError(f"provider alias {alias!r} points to unknown provider {target!r}")
    if result["default"] not in result["providers"]:
        result["default"] = next(iter(result["providers"]))
    return result


_REGISTRY = load_providers()
PROVIDERS: dict[str, dict[str, Any]] = _REGISTRY["providers"]
PROVIDER_ALIASES: dict[str, str] = _REGISTRY["aliases"]


def reload_providers(main: Path | None = None, local: Path | None = LOCAL_PROVIDERS_FILE) -> None:
    """Re-read the provider files in place (PROVIDERS keeps its identity for modules that imported it)."""
    global _REGISTRY
    _REGISTRY = load_providers(main, local)
    PROVIDERS.clear()
    PROVIDERS.update(_REGISTRY["providers"])
    PROVIDER_ALIASES.clear()
    PROVIDER_ALIASES.update(_REGISTRY["aliases"])


# ------------------------------------------------------------------ editing llm_providers.local.toml (settings page)
LOCAL_FILE_HEADER = (
    "# Provider profiles for this computer only (git ignores this file). Same layout as llm_providers.toml.\n"
    "# A profile with the id of a shared one changes only the settings written here. API keys are never stored.\n"
    "# Written by the interface (Settings > Model providers); comments added by hand are not kept.\n"
)


def main_providers_file() -> Path:
    return Path(setting_from_env("TW_LLM_PROVIDERS_FILE") or PROVIDERS_FILE)


def _shared_profiles(main: Path | None = None) -> dict[str, Any]:
    main = main or main_providers_file()
    data = _read_toml(main) if main.is_file() else BUILTIN_PROVIDERS
    return {"default": data.get("default", ""), "providers": data.get("providers", {})}


def provider_sources(local: Path | None = None) -> dict[str, str]:
    """Where each profile comes from: "shared", "local" (this computer only) or "both" (shared, changed here)."""
    local = local or LOCAL_PROVIDERS_FILE
    shared = set(_shared_profiles()["providers"])
    mine = set(_read_toml(local).get("providers", {})) if local.is_file() else set()
    return {key: "both" if key in shared and key in mine else "shared" if key in shared else "local"
            for key in PROVIDERS}


def _toml_value(value: Any) -> str:
    import json

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    return json.dumps(str(value), ensure_ascii=False)  # a JSON string is a valid TOML basic string


def _dump_local(data: dict[str, Any]) -> str:
    lines = [LOCAL_FILE_HEADER]
    if data.get("default"):
        lines.append(f"default = {_toml_value(data['default'])}\n")
    if data.get("aliases"):
        lines.append("[aliases]\n" + "".join(f"{key} = {_toml_value(value)}\n" for key, value in data["aliases"].items()))
    for key, profile in data.get("providers", {}).items():
        lines.append(f"[providers.{key}]\n" + "".join(f"{name} = {_toml_value(value)}\n" for name, value in profile.items()))
    return "\n".join(lines)


def _write_local(data: dict[str, Any], local: Path | None = None) -> None:
    """Validate the new local settings together with the shared file, then replace the local file and reload."""
    local = local or LOCAL_PROVIDERS_FILE
    import tempfile

    text = _dump_local(data)
    with tempfile.TemporaryDirectory() as folder:
        candidate = Path(folder) / "llm_providers.local.toml"
        candidate.write_text(text, encoding="utf-8")
        load_providers(main_providers_file(), candidate)  # raises ValueError with the reason
    if local.is_file() and not local.with_name(local.name + ".bak").exists():
        local.with_name(local.name + ".bak").write_bytes(local.read_bytes())  # keep the hand-written original once
    local.write_text(text, encoding="utf-8")
    reload_providers(local=local)


def save_provider_profile(key: str, values: dict[str, Any], local: Path | None = None) -> None:
    """Store a profile edited in the interface. For a shared profile only the settings that differ are written."""
    local = local or LOCAL_PROVIDERS_FILE
    import re

    if not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", key):
        raise ValueError("The id must start with a letter and use only lowercase letters, digits and _.")
    if key in PROVIDER_ALIASES:
        raise ValueError(f"{key!r} is an alias of {PROVIDER_ALIASES[key]!r}; choose another id.")
    unknown = set(values) - set(PROFILE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown setting(s) {', '.join(sorted(unknown))}")
    data = _read_toml(local) if local.is_file() else {}
    shared = _shared_profiles()["providers"].get(key)
    if shared is None:
        stored = {name: value for name, value in values.items() if value != PROFILE_DEFAULTS[name]}
        stored.setdefault("model", values.get("model", ""))
    else:
        base = {**PROFILE_DEFAULTS, **shared}
        stored = {name: value for name, value in values.items() if value != base[name]}
    providers = data.setdefault("providers", {})
    if stored:
        providers[key] = stored
    else:
        providers.pop(key, None)
    _write_local(data, local)


def remove_local_profile(key: str, local: Path | None = None) -> None:
    """Delete a profile defined on this computer, or undo this computer's changes to a shared one."""
    local = local or LOCAL_PROVIDERS_FILE
    data = _read_toml(local) if local.is_file() else {}
    data.get("providers", {}).pop(key, None)
    if data.get("default") == key and key not in _shared_profiles()["providers"]:
        data.pop("default")
    _write_local(data, local)


def set_default_provider(key: str, local: Path | None = None) -> None:
    local = local or LOCAL_PROVIDERS_FILE
    key = resolve_provider(key)
    data = _read_toml(local) if local.is_file() else {}
    if key == _shared_profiles()["default"]:
        data.pop("default", None)
    else:
        data["default"] = key
    _write_local(data, local)


def default_provider() -> str:
    """The provider preselected for new runs: TW_LLM_PROVIDER, else the files' `default`."""
    try:
        return resolve_provider(provider_from_env())
    except ValueError:
        return _REGISTRY["default"]


def resolve_provider(name: str | None) -> str:
    """Profile id for a provider name or alias (case-insensitive); ValueError for unknown names."""
    key = (name or "").strip()
    for candidate in (key, key.lower()):
        candidate = PROVIDER_ALIASES.get(candidate, candidate)
        if candidate in PROVIDERS:
            return candidate
    choices = ", ".join([*PROVIDERS, *PROVIDER_ALIASES])
    raise ValueError(f"unknown LLM provider {name!r}; choose one of {choices} (profiles: llm_providers.toml)")


def provider_choices() -> list[str]:
    return [*PROVIDERS, *PROVIDER_ALIASES]


def provider_from_env() -> str:
    return setting_from_env("TW_LLM_PROVIDER") or _REGISTRY["default"]


def provider_base_url(profile: dict[str, Any]) -> str:
    """The profile's service URL: its base_url_env setting when set, else base_url."""
    if profile["api"] != "openai":
        return ""
    return (setting_from_env(profile["base_url_env"]) if profile["base_url_env"] else "") or profile["base_url"]


def provider_status(provider: str) -> dict[str, Any]:
    """Whether a provider can be called from this computer, and what is missing otherwise."""
    profile = PROVIDERS[resolve_provider(provider)]
    problems, notes = [], []
    key_env = profile["api_key_env"]
    if profile["api"] in CLI_APIS:
        from .llm import cli_transport

        transport, label = cli_transport(profile["api"])
        problems = transport.status_problems(profile)
        if profile["api"] == "antigravity":
            notes.append("Antigravity CLI sign-in (Google account in the system keyring, or its own Gemini API key setting)")
        else:
            notes.append(f"{label} sign-in in {transport.config_dir(profile) or 'the default folder'}; no API key is used")
        return {"id": profile["id"], "label": profile["label"], "api": profile["api"], "model": profile["model"],
                "base_url": "", "key_env": "", "key_set": False, "ready": not problems, "problems": problems,
                "notes": notes}
    if key_env and not setting_from_env(key_env):
        if profile["api"] == "anthropic":
            notes.append(f"{key_env} is not set (ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile also works)")
        else:
            problems.append(f"{key_env} is not set")
    if profile["api"] == "openai" and not provider_base_url(profile):
        where = f"set {profile['base_url_env']} or base_url" if profile["base_url_env"] else "set base_url"
        problems.append(f"no service URL ({where} in llm_providers.toml)")
    return {"id": profile["id"], "label": profile["label"], "api": profile["api"], "model": profile["model"],
            "base_url": provider_base_url(profile), "key_env": key_env, "key_set": bool(key_env and setting_from_env(key_env)),
            "ready": not problems, "problems": problems, "notes": notes}


def effective_effort(effort: str | None, profile: dict[str, Any]) -> str | None:
    """The requested effort, or the closest lower level the provider accepts."""
    if effort is None or effort in profile["efforts"]:
        return effort
    if effort not in EFFORT_LEVELS:
        return effort
    allowed = [level for level in EFFORT_LEVELS[:EFFORT_LEVELS.index(effort) + 1] if level in profile["efforts"]]
    return allowed[-1] if allowed else profile["efforts"][0]


@dataclass(frozen=True)
class LLMConfig:
    # A profile id or alias from llm_providers.toml; default: TW_LLM_PROVIDER, else the file's `default`.
    provider: str = field(default_factory=provider_from_env)
    # OpenAI-compatible APIs only. None: the profile's service URL / endpoint. The Anthropic client uses its own
    # endpoint (or ANTHROPIC_BASE_URL).
    api_base_url: str | None = None
    text_endpoint: str | None = None
    # Empty model / key variable: the provider's default from its profile.
    api_key_env_var: str = ""
    model: str = ""
    retries: int = 3
    # Ignored by the Anthropic provider: current Claude models reject sampling parameters.
    temperature: float = 0.0
    # Anthropic: sent as output_config.effort (low, medium, high, xhigh, max).
    reasoning_effort: str | None = "medium"
    # The GPU router no longer stops requests at 600 s (nginx fixed 2026-11-04). Placement calls under parallel load
    # reached 575 s, so wait up to 20 minutes before retrying.
    timeout_seconds: int = 1200
    max_request_chars: int = 200000
    # Optional cap on generated tokens (reasoning included). None keeps the server default (Anthropic requires a
    # value, so that provider uses 64000). A cap ends runaway generations that a server keeps running after the
    # client has disconnected.
    max_output_tokens: int | None = None
    # Stream OpenAI-compatible HTTP responses so stalled/runaway generations can be aborted early and timeouts close
    # the connection cleanly instead of leaving requests running on the server.
    stream: bool = True
    # Optional per-task reasoning-effort overrides, e.g. (("localization_evidence", "low"), ("localization_review", "low")).
    task_reasoning_efforts: tuple[tuple[str, str], ...] = ()
    # Optional reasoning-effort override used on repair retries (None keeps the task/default effort).
    repair_reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        provider = resolve_provider(self.provider)
        object.__setattr__(self, "provider", provider)
        profile = PROVIDERS[provider]
        defaults = {"model": profile["model"], "api_key_env_var": profile["api_key_env"]}
        for name, value in defaults.items():
            if not getattr(self, name):
                object.__setattr__(self, name, value)
        if self.api_base_url is None:
            object.__setattr__(self, "api_base_url", provider_base_url(profile))
        if self.text_endpoint is None:
            object.__setattr__(self, "text_endpoint", profile["endpoint"])
        raw_efforts = self.task_reasoning_efforts
        if isinstance(raw_efforts, dict):
            normalized_efforts = tuple((str(task), None if effort is None else str(effort))
                                       for task, effort in raw_efforts.items())
        else:
            normalized_efforts = tuple((str(task), None if effort is None else str(effort))
                                       for task, effort in raw_efforts)
        object.__setattr__(self, "task_reasoning_efforts", normalized_efforts)

    @property
    def profile(self) -> dict[str, Any]:
        return PROVIDERS[self.provider]

    @property
    def api(self) -> str:
        """Wire protocol or CLI transport for this profile."""
        return self.profile["api"]

    def effort_for(self, task: str | None = None, *, is_repair: bool = False, override: str | None = None) -> str | None:
        """Resolve the effective reasoning effort for one attempt."""
        if override:
            chosen: str | None = override
        elif is_repair and self.repair_reasoning_effort:
            chosen = self.repair_reasoning_effort
        elif task:
            efforts = dict(self.task_reasoning_efforts)
            chosen = efforts[task] if task in efforts else self.reasoning_effort
        else:
            chosen = self.reasoning_effort
        return effective_effort(chosen, self.profile)

    def with_provider(self, provider: str | None, model: str | None = None) -> "LLMConfig":
        """Switch provider; model, key variable, service URL and endpoint reset to that provider's profile unless a
        model is given."""
        from dataclasses import replace

        provider = resolve_provider(provider) if provider else self.provider
        if provider == self.provider:
            return replace(self, model=model or self.model)
        return replace(self, provider=provider, model=model or "", api_key_env_var="", api_base_url=None, text_endpoint=None)

    def for_images(self, api_base_url: str | None = None) -> "LLMConfig":
        """Settings for requests with images. OpenAI-compatible providers send them to the Responses API, on the
        profile's vision service when it has one. Other providers attach images in their own transport."""
        from dataclasses import replace

        if self.api != "openai":
            return self
        return replace(self, api_base_url=api_base_url or self.profile["vision_base_url"] or self.api_base_url,
                       text_endpoint=self.profile["vision_endpoint"])

    def api_key_from_env(self) -> str:
        if not self.api_key_env_var or self.api in CLI_APIS:
            return ""  # a local service that needs no key, or a CLI sign-in
        api_key = setting_from_env(self.api_key_env_var)
        if not api_key and self.api != "anthropic":
            from .errors import PipelineError

            raise PipelineError(f"missing required environment variable {self.api_key_env_var} "
                                f"(API key of provider {self.provider!r})")
        # The Anthropic transport can also use a bearer token or an `ant auth login` profile.
        return api_key


def llm_from_choices(base: LLMConfig, provider: str | None = None, model: str | None = None,
                     effort: str | None = None) -> LLMConfig:
    """Apply interface or command-line choices; empty values keep the base settings."""
    from dataclasses import replace

    from .errors import PipelineError

    provider = (provider or "").strip() or None
    try:
        provider = resolve_provider(provider) if provider else None
    except ValueError as exc:
        raise PipelineError(f"Unknown model provider {provider!r}; choose one of {', '.join(PROVIDERS)}.") from exc
    model = (model or "").strip() or None
    if provider and provider == base.provider:
        # A provider chosen explicitly takes model, URL and endpoint from its profile as it is now, so changes made
        # on the settings page apply without restarting the interface.
        llm = replace(base, model=model or "", api_key_env_var="", api_base_url=None, text_endpoint=None)
    else:
        llm = base.with_provider(provider, model)
    effort = (effort or "").strip().lower()
    if effort:
        if effort not in EFFORT_LEVELS:
            raise PipelineError(f"Unknown reasoning effort {effort!r}; choose one of {', '.join(EFFORT_LEVELS)}.")
        llm = replace(llm, reasoning_effort=effort)
    return llm


@dataclass(frozen=True)
class PipelineConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    generalized_categories: tuple[str, ...] = TAXONOMY["generalized_category"]["values"]
    interaction_types: tuple[str, ...] = TAXONOMY["interaction_type"]["values"]
    sediment_transport_phases: tuple[str, ...] = TAXONOMY["sediment_transport_phase"]["values"]
    export_columns: tuple[str, ...] = (
        "segment",
        "event",
        "process",
        "generalized_category",
        "interaction_type",
        "sediment_transport_phase",
    )
    batch_max_chars: int = 12000
    min_segment_count_before_pdf_retry: int = 10  # retained for config compatibility
    max_correction_rounds: int = 2
    max_concurrency: int = 3
    pre_translate: bool = False
    glossary_in_prompts: bool = True
    mainly_english_threshold: float = 0.75
    language_min_confidence: float = 0.80
    language_min_margin: float = 0.20
    schema_path: Path = field(default_factory=lambda: Path(__file__).resolve().parent / "schema" / "fai_row.schema.json")

    def __post_init__(self) -> None:
        for name in ("mainly_english_threshold", "language_min_confidence", "language_min_margin"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if not isinstance(self.max_concurrency, int) or isinstance(self.max_concurrency, bool) or self.max_concurrency < 1:
            raise ValueError("max_concurrency must be an integer >= 1")

    def controlled_labels(self) -> dict[str, list[str]]:
        return {
            "generalized_category": list(self.generalized_categories),
            "interaction_type": list(self.interaction_types),
            "sediment_transport_phase": list(self.sediment_transport_phases),
        }


def effective_concurrency(config: PipelineConfig, client: Any) -> int:
    """Concurrent HTTP request limit for a run: 1 for CLI/mock clients, else config.max_concurrency."""
    from .llm import ChatClient

    if config.max_concurrency <= 1 or not isinstance(client, ChatClient):
        return 1
    if client.config.api in CLI_APIS:
        return 1
    if type(client)._post is not ChatClient._post or type(client).complete_json is not ChatClient.complete_json:
        return 1
    if "_post" in vars(client) or "complete_json" in vars(client):
        return 1
    return config.max_concurrency


DEFAULT_CONFIG = PipelineConfig()
