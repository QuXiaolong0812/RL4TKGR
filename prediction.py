"""Evaluate an RL4TKGR checkpoint on a temporal knowledge graph dataset."""

from main import main, parse_args


if __name__ == "__main__":
    arguments = parse_args()
    arguments.do_test = True
    main(arguments)
