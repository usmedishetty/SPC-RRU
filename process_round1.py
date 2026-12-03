"""Root CLI entrypoint forwarding directly to src.submission.process_round1."""

from src.submission.process_round1 import main, run_round1_pipeline

__all__ = ["main", "run_round1_pipeline"]

if __name__ == "__main__":
    main()
