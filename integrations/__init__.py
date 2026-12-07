"""Game adapters and built-in lesson integrations."""


def add_commands(subparsers):
    from .slime.cli import add_commands as add_slime_commands

    add_slime_commands(subparsers)


def live_integrations():
    from .slime import SCHEMA
    from .slime.cli import live_available
    from .slime_cheater import ID as CHEATER_ID

    return [SCHEMA.id, CHEATER_ID] if live_available() else []


def action_labels():
    from .slime.cli import action_labels as slime_action_labels

    return slime_action_labels()
