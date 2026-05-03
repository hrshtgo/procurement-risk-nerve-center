"""
Interactive CLI menu for the Procurement Risk Nerve Center.
"""

import getpass
from typing import Dict, Optional, Tuple

from .llm import create_client, LLMClient


AGENT_NAMES = ["geopolitical", "logistics", "inventory", "synthesis"]

DEFAULT_STATIC_REGION = "South China Sea"


def _print_banner() -> None:
    print("\n╔══════════════════════════════════════════════════════════════╗")
    print("║       PROCUREMENT RISK NERVE CENTER — MAIN MENU              ║")
    print("╚══════════════════════════════════════════════════════════════╝\n")


def _prompt_region() -> str:
    """Let the user type any region for AI-powered analysis."""
    print("\n  ─── ENTER REGION ─────────────────────────────────────────")
    print("  With Gemini AI, you can analyse any region in the world.\n")
    print("  Examples: 'South China Sea', 'Middle East Corridor',")
    print("            'Baltic Sea Region', 'Taiwan Strait',")
    print("            'Horn of Africa', 'Black Sea', 'Panama Canal'\n")
    region = input("  Region: ").strip()
    if not region:
        region = DEFAULT_STATIC_REGION
        print(f"  ↳ Using default: {region}")
    print(f"\n  ✓ Region selected: {region}\n")
    return region


def _get_api_key() -> str:
    """Prompt for the Gemini API key."""
    print("  ─── GEMINI API KEY ───────────────────────────────────────")
    print("  Get a free API key at: https://aistudio.google.com/apikey\n")
    key = getpass.getpass("  Enter Gemini API key: ").strip()
    if not key:
        raise ValueError("API key cannot be empty.")
    return key


def run_menu() -> Tuple[str, Dict[str, Optional[LLMClient]]]:
    """
    Interactive main menu. Handles data source selection, region input,
    and Gemini API key entry.

    Returns
    -------
    tuple of (region, llm_clients)
        region : str
        llm_clients : dict mapping agent name → LLMClient or None
    """
    _print_banner()

    # ── Step 1: Data source ─────────────────────────────────────────
    print("  ─── DATA SOURCE ──────────────────────────────────────────")
    print("  How should the agents generate risk data?\n")
    print("    [1] Use Google Gemini AI (free — requires API key)")
    print("    [2] Use static/simulated data (no API key needed)")
    print()

    while True:
        mode = input("    Select data source [1-2]: ").strip()
        if mode in ("1", "2"):
            break
        print("    ⚠  Invalid choice. Please enter 1 or 2.")

    agent_clients: Dict[str, Optional[LLMClient]] = {}

    # ── Static mode ─────────────────────────────────────────────────
    if mode == "2":
        region = DEFAULT_STATIC_REGION
        for name in AGENT_NAMES:
            agent_clients[name] = None
        print(f"\n  ✓ Running with static data for region: {region}\n")
        return region, agent_clients

    # ── Gemini AI mode ──────────────────────────────────────────────
    region = _prompt_region()
    api_key = _get_api_key()
    client = create_client(api_key)

    for name in AGENT_NAMES:
        agent_clients[name] = client

    # ── Summary ─────────────────────────────────────────────────────
    print("\n  ─── CONFIGURATION SUMMARY ────────────────────────────────")
    print(f"    Region : {region}")
    print(f"    Model  : {client.provider_name} ({client.model})")
    print(f"    Agents : All 4 powered by Gemini AI")
    print()

    return region, agent_clients
