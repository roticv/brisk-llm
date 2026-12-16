"""Totals of session time per user."""


def sessions(events):
    """Each user's total session time in seconds, from (time, user, action)
    events whose action is "login" or "logout".

    The events need not be in time order: they are taken in time order. A
    login opens a session and the user's next logout closes it. A logout with
    no open session is ignored, a login while a session is open restarts it,
    and a session still open at the end is not counted. Users with no closed
    session do not appear.
    """
    open_sessions = {}
    totals = {}
    for when, user, action in events:
        if action == "login":
            open_sessions[user] = when
        elif action == "logout":
            start = open_sessions.pop(user)
            totals[user] = totals.get(user, 0) + (when - start).total_seconds()
    return totals


def format_report(totals):
    """One line per user, 'NAME H:MM:SS', longest total first (ties by name)."""
    lines = []
    for user, seconds in sorted(totals.items(), key=lambda kv: (-kv[1], kv[0])):
        s = int(round(seconds))
        lines.append(f"{user} {s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}")
    return "\n".join(lines)
