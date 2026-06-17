from core.orchestrator import Mehek


def main() -> None:
    assistant = Mehek()
    assistant.run_forever()


if __name__ == "__main__":
    main()