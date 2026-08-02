from auth.session import SessionManager


session_manager = SessionManager(store=None)


def auth_required(request):
    """Middleware that rejects requests without a valid session token."""
    token = request.headers.get("Authorization")
    if not token or not session_manager.validate_session_token(token):
        raise PermissionError("Unauthorized")
    return True
