from core.banner import show_banner
from core.orchestrator import Mehek


def main() -> None:
    show_banner()
    assistant = Mehek()
    assistant.run_forever()


if __name__ == "__main__":
    main()
