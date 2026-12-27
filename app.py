import argparse

from core.banner import show_banner
from core.orchestrator import Mehek


def main() -> None:
    parser = argparse.ArgumentParser(description="Mehek Personal AI Assistant")
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run in terminal text mode without microphone/voice initialization.",
    )
    args = parser.parse_args()

    show_banner()
    assistant = Mehek(voice_enabled=False if args.text else None)
    assistant.run_forever()


if __name__ == "__main__":
    main()
