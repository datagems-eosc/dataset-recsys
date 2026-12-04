"""Token claims for the DataGEMS roles, so tests do not build them by hand."""

ADMIN_ROLE = "dg_admin"
SYSTEM_ROLE = "dg_system"
CURATOR_ROLE = "dg_dataset-curator"
USER_ROLE = "dg_user"
BROWSE = "dg_ds-browse"

# The callers every endpoint is checked with: roles in the token, and whether
# the caller holds per-dataset grants on the datasets the request touches.
CALLERS = {
    "admin": ([ADMIN_ROLE], True),
    "system": ([SYSTEM_ROLE], True),
    "curator": ([CURATOR_ROLE], False),
    "user_with_grant": ([USER_ROLE], True),
    "user_without_grant": ([USER_ROLE], False),
}


def claims(*roles, sub="test-user"):
    """Decoded token claims carrying the given realm roles."""
    return {"sub": sub, "realm_access": {"roles": list(roles)}}


ADMIN = claims(ADMIN_ROLE, sub="admin")
SYSTEM = claims(SYSTEM_ROLE, sub="system")
CURATOR = claims(CURATOR_ROLE, sub="curator")
USER = claims(USER_ROLE, sub="user")
