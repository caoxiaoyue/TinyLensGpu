"""Fit the source-only example with the shared position constraint."""

if __package__:
    from .run_model import main
else:
    from run_model import main


if __name__ == "__main__":
    main(with_positions=True)
