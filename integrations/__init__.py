"""Game adapters and built-in lesson integrations."""


def add_commands(subparsers):
    from .slime.cli import add_commands as add_slime_commands

    add_slime_commands(subparsers)


def live_integrations():
    from .slime import SCHEMA
    from .slime.cli import live_available

    return [SCHEMA.id] if live_available() else []
