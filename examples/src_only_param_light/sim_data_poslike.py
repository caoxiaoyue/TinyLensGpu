"""Generate the shared mock data and show the constrained image positions."""

if __package__:
    from .sim_data import main
else:
    from sim_data import main


if __name__ == "__main__":
    main(show_positions=True)
