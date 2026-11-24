"""Double-click launcher for the existing local review application."""
import getpass
import os
from pathlib import Path
import webbrowser

from werkzeug.serving import make_server

from multi_hazard_pipeline.config import DEFAULT_CONFIG, PROVIDERS, provider_status
from multi_hazard_pipeline.web import create_app


def main():
    # Ask only for the default provider's key; the others are chosen per run in the interface (llm_providers.toml).
    default = DEFAULT_CONFIG.llm.provider
    key_name = PROVIDERS[default]["api_key_env_var"]
    if key_name and not provider_status(default)["key_set"]:
        print(f"\n{PROVIDERS[default]['label']} (default provider): enter its API key ({key_name}), or press Enter to skip.")
        key = getpass.getpass("API key (hidden; used only for this session): ").strip()
        if key:
            os.environ[key_name] = key
    print("\nModel providers (choose one per run in the interface; settings: llm_providers.toml):")
    for provider in PROVIDERS:
        state = provider_status(provider)
        mark = "ready" if state["ready"] else "not set up: " + "; ".join(state["problems"])
        print(f"  {'*' if provider == default else ' '} {state['label']}: {mark}")
    app = create_app(Path(__file__).resolve().parent / "results")
    # Let Windows select a free port, so another app cannot block startup.
    server = make_server("127.0.0.1", 0, app, threaded=True)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"\nMulti-hazard review: {address}\nKeep this window open. Press Ctrl+C to stop.")
    webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
