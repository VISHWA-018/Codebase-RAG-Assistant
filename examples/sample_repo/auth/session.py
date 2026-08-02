import jwt
import datetime


SECRET_KEY = "change-me"


class SessionManager:
    """Handles creation and validation of user session tokens."""

    def __init__(self, store):
        self.store = store

    def create_session(self, user_id: str) -> str:
        """Create a new signed session token for a user."""
        payload = {
            "user_id": user_id,
            "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=1),
        }
        return jwt.encode(payload, SECRET_KEY, algorithm="HS256")

    def validate_session_token(self, token: str) -> bool:
        """Validate a session token against the active store."""
        try:
            payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        except jwt.InvalidTokenError:
            return False
        return self.store.get(payload["user_id"]) is not None


def hash_password(password: str) -> str:
    """Hash a plaintext password before storage."""
    import hashlib
    return hashlib.sha256(password.encode()).hexdigest()
